"""Compare the verified single-GPU DRIVE plan with two Keras batch policies."""

import argparse
import json
import os
import shutil
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from itertools import repeat
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import keras
import numpy as np

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_loader_stages import LoaderStageProbe
from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import probe_jax_steps
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_boundaries import save_json
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_full_fit import FitProgress
from benchmarks.trainer_benchmark.nnunet.training.nnunet_drive_memory_stages import open_drive
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _profile_fit,
    _with_training_grain_options,
)
from medicai.trainers.nnunet import CrossValidationConfig, PerFoldFactory
from medicai.trainers.nnunet import pipeline as pipeline_module


def durations(values: list[float]) -> dict:
    """Summarize observed seconds, leaving unobserved stages empty."""
    if not values:
        return {"samples": 0}
    return {
        "samples": len(values),
        "total_seconds": sum(values),
        "median_seconds": median(values),
        "p95_seconds": float(np.percentile(values, 95)),
        "max_seconds": max(values),
    }


def summarize_warm_input(records: list[dict]) -> dict:
    """Keep adapter stalls, transfer submission, and overlapping producer work separate."""
    reads = [read for row in records for read in row["loader_reads"]]
    adapter = [item for read in reads for item in read["adapter_reads"]]
    staging = [item for read in reads for item in read["device_staging_calls"]]
    producers = [item["producer"] for item in adapter if "producer" in item]
    return {
        "input_wait": durations([row["input_wait_seconds"] for row in records]),
        "grain_adapter_wait": durations([item["adapter_next_seconds"] for item in adapter]),
        "transfer_submission": durations([item["submission_seconds"] for item in staging]),
        "batch_producer": durations([item["producer_seconds"] for item in producers]),
        "native_2d_augmentation": durations(
            [
                item["native_2d_augmentation_seconds"]
                for item in producers
                if "native_2d_augmentation_seconds" in item
            ]
        ),
    }


def summarize_utilization(samples: list[tuple[float, int, int]], phases: list[dict]) -> dict:
    """Group device-wide NVML samples by the phase containing the poll timestamp."""
    result = {}
    for phase in phases:
        selected = result.setdefault(phase["name"], [])
        selected.extend(
            (gpu, memory) for time, gpu, memory in samples if phase["start"] <= time < phase["end"]
        )

    def summarize(values):
        return dict(mean_pct=float(np.mean(values)), median_pct=median(values), max_pct=max(values))

    return {
        name: {
            "samples": len(values),
            **(
                {
                    "gpu": summarize([gpu for gpu, _ in values]),
                    "memory_activity": summarize([memory for _, memory in values]),
                }
                if values
                else {}
            ),
        }
        for name, values in result.items()
    }


def profile_resident_steps(model: keras.Model, batch, steps: int, *, trace=nullcontext) -> dict:
    """Replay the fit's compiled Keras step on an already staged batch, after fit."""
    # Fit's JAX train function donates state. Copy the buffers so model weights
    # and optimizer state saved by the real fit remain intact.
    state = keras.tree.map_structure(
        keras.ops.copy,
        model._get_jax_state(
            trainable_variables=True,
            non_trainable_variables=True,
            optimizer_variables=True,
            metrics_variables=True,
        ),
    )
    iteration_index = next(
        i
        for i, variable in enumerate(model.optimizer.variables)
        if variable is model.optimizer.iterations
    )

    def completed_updates() -> int:
        return int(keras.ops.convert_to_numpy(state[2][iteration_index]))

    batches = repeat(batch)
    for _ in range(2):
        _, state = model.train_function(state, batches)
    trials = []
    for trial in range(2):
        before = completed_updates()
        with trace() if trial == 0 else nullcontext():
            started = perf_counter()
            for _ in range(steps):
                _, state = model.train_function(state, batches)
            updates = completed_updates() - before
            stopped = perf_counter()
        if updates < 1:
            raise RuntimeError("No updates applied in the resident control.")
        trials.append(
            {"start": started, "end": stopped, "seconds": stopped - started, "updates": updates}
        )
    return {
        "steps_per_trial": steps,
        "trials": trials,
        "median_seconds_per_step": median(t["seconds"] / steps for t in trials),
    }


@contextmanager
def profile_recovery_callback(epochs: dict[int, float]):
    """Time the real epoch recovery callback, including metadata writes."""
    backup = keras.callbacks.BackupAndRestore
    original = backup.on_epoch_end

    def timed(self, epoch, logs=None):
        started = perf_counter()
        try:
            return original(self, epoch, logs)
        finally:
            epochs[epoch] = perf_counter() - started

    with patch.object(backup, "on_epoch_end", timed):
        yield


def checkpoint_kind(path: Path) -> str:
    """Distinguish selection, periodic weights, and epoch recovery artifacts."""
    if path.parent.name == "training_backup":
        return "recovery"
    if path.name == "best_model.pending.weights.h5":
        return "best"
    if path.name == "checkpoint_latest.weights.h5":
        return "periodic"
    return "other"


class ObserveDistributedFit(FitProgress):
    """Record Dice and epoch phases, optionally observing live Keras input reads."""

    def __init__(self, report: dict, args: argparse.Namespace, probe: LoaderStageProbe | None):
        super().__init__(report["epochs"])
        self.args = args
        self.probe = probe
        self.epoch = 0
        self.training_seconds = 0.0
        self.validation_seconds = 0.0
        self.validation_started = 0.0
        self.validation_ended = 0.0
        self.resident_batch = None
        self.checkpoint_saves = []
        self.recovery_seconds = {}
        self.snapshots = {}
        self.fit_started = 0.0
        self.records = report.setdefault("warm_steps", []) if probe is not None else None

    def on_train_begin(self, logs=None) -> None:
        self.fit_started = perf_counter()
        self.original_save_weights = self.model.save_weights

        def save_weights(filepath, *args, **kwargs):
            started = perf_counter()
            result = self.original_save_weights(filepath, *args, **kwargs)
            seconds = perf_counter() - started
            path = Path(filepath)
            self.checkpoint_saves.append(
                {
                    "kind": checkpoint_kind(path),
                    "path": str(path),
                    "seconds": seconds,
                    "bytes": path.stat().st_size,
                }
            )
            return result

        self.model.save_weights = save_weights
        if self.probe is None:
            return
        self.original_train_function = self.model.train_function

        def capture(batch):
            self.resident_batch = batch

        timed = probe_jax_steps(
            self.original_train_function,
            self.records,
            limit=(self.args.epochs - self.args.warmup_epochs) * self.args.steps,
            ready=None,
            input_context=self.probe.input_read,
            observe_first_input=capture if self.args.resident_steps else None,
        )

        def train_step(state, iterator):
            if self.epoch < self.args.warmup_epochs:
                return self.original_train_function(state, iterator)
            result = timed(state, iterator)
            self.records[-1].update(epoch=self.epoch, batch=self.batches)
            return result

        self.model.train_function = train_step

    def on_epoch_begin(self, epoch, logs=None) -> None:
        self.epoch = epoch
        self.checkpoint_saves.clear()
        super().on_epoch_begin(epoch, logs)

    def on_test_begin(self, logs=None) -> None:
        self.validation_started = perf_counter()
        self.training_seconds = self.validation_started - self.started

    def on_test_end(self, logs=None) -> None:
        self.validation_ended = perf_counter()
        self.validation_seconds = self.validation_ended - self.validation_started

    def on_epoch_end(self, epoch, logs=None) -> None:
        super().on_epoch_end(epoch, logs)
        end = self.started + self.rows[-1]["elapsed_s"]
        self.rows[-1].update(
            training_seconds=self.training_seconds,
            validation_seconds=self.validation_seconds,
            epoch_end_seconds=end - self.validation_ended,
            checkpoint_save_seconds=sum(row["seconds"] for row in self.checkpoint_saves),
            checkpoint_saves=len(self.checkpoint_saves),
            checkpoint_writes=list(self.checkpoint_saves),
            recovery_callback_seconds=self.recovery_seconds.get(epoch, 0.0),
            phase_timestamps=[
                {"name": name, "start": start, "end": stop}
                for name, start, stop in (
                    ("training", self.started, self.validation_started),
                    ("validation", self.validation_started, self.validation_ended),
                    ("epoch_end", self.validation_ended, end),
                )
            ],
        )
        for name in ("final_foreground_dice", "val_final_foreground_dice"):
            value = float(logs.get(name, float("nan")))
            self.rows[-1][name] = value if np.isfinite(value) else None
        if epoch + 1 in getattr(self.args, "score_epochs", ()):
            self.capture_snapshot(epoch + 1, end)

    def capture_snapshot(self, completed_epoch: int, epoch_end: float) -> None:
        """Copy an existing recovery file without issuing another model save."""
        (source,) = (
            Path(row["path"]) for row in self.checkpoint_saves if row["kind"] == "recovery"
        )
        destination = source.parent.parent / f"benchmark_epoch_{completed_epoch}.weights.h5"
        started = perf_counter()
        shutil.copyfile(source, destination)
        self.snapshots[completed_epoch] = destination
        row = self.rows[-1]
        row["elapsed_to_snapshot_seconds"] = (
            epoch_end
            - self.fit_started
            - sum(item.get("snapshot_copy_seconds", 0.0) for item in self.rows[:-1])
        )
        row["snapshot_copy_seconds"] = perf_counter() - started

    def on_train_end(self, logs=None) -> None:
        self.model.save_weights = self.original_save_weights
        if self.probe is not None:
            self.model.train_function = self.original_train_function


def score_snapshots(pipeline, observer: ObserveDistributedFit, device: str, report: dict) -> None:
    """Score source-space held-out images after fit, on one device and without TTA."""
    report["held_out_curve"] = []
    with keras.device(device):
        for epoch, path in observer.snapshots.items():
            row = report["epochs"][epoch - 1]
            started = perf_counter()
            scores = pipeline.evaluate(
                fold=observer.args.fold,
                checkpoint=path.resolve(),
                output_path=path.parent / f"benchmark_epoch_{epoch}_evaluation",
                tta=[],
            )
            report["held_out_curve"].append(
                {
                    "epoch": epoch,
                    "fit_seconds": row["elapsed_to_snapshot_seconds"],
                    "updates": sum(item["optimizer_updates"] for item in report["epochs"][:epoch]),
                    "evaluation_seconds": perf_counter() - started,
                    "foreground_mean": scores["foreground_mean"],
                    "case_ids": sorted(item["case_id"] for item in scores["metric_per_case"]),
                    "case_metrics": {
                        item["case_id"]: item["metrics"] for item in scores["metric_per_case"]
                    },
                }
            )


def run(args: argparse.Namespace) -> None:
    """Report warm batches and patches per second and peak usage on each GPU."""
    devices = keras.distribution.list_devices("gpu")
    required_devices = 1 if args.arm == "single" else 2
    report = {
        "arm": args.arm,
        "fold": args.fold,
        "keras": keras.__version__,
        "devices": devices,
        "visible_logical_cpus": os.cpu_count(),
        "warmup_epochs": args.warmup_epochs,
        "resume": args.resume,
        "epochs": [],
        "memory": {},
    }
    try:
        if keras.config.backend() != "jax" or len(devices) != required_devices:
            raise RuntimeError(
                f"This arm requires JAX with exactly {required_devices} visible GPUs."
            )
        keras.utils.set_random_seed(57)
        keras.mixed_precision.set_global_policy("mixed_float16")
        pipeline, fixture = open_drive(args.work, batch=12)
        pipeline.output_path = output_path(args)
        report["cache_sha256"] = fixture["cache_sha256"]
        scope = (
            keras.device(devices[0])
            if args.arm == "single"
            else keras.distribution.DataParallel(devices=devices).scope()
        )
        builder = _with_training_grain_options(
            pipeline_module.build_pygrain_dataset, num_threads=args.threads, report=report
        )
        probe = LoaderStageProbe() if args.profile_loader else None
        observer = ObserveDistributedFit(report, args, probe)
        live_samples = {device: [] for device in devices} if args.profile_gpu else {}
        resident_samples = {device: [] for device in devices} if args.profile_gpu else {}
        with (
            scope,
            patch.multiple(
                pipeline_module,
                _DEFAULT_STEPS_PER_EPOCH=args.steps,
                _DEFAULT_NUM_THREADS=4,
                build_pygrain_dataset=builder,
            ),
            ExitStack() as stack,
        ):
            if probe is not None:
                stack.enter_context(probe.install())
            for index, device in enumerate(devices):
                memory = report["memory"].setdefault(str(device), {})
                stack.enter_context(
                    _profile_fit(
                        memory,
                        gpu_index=index,
                        monitor_host=index == 0,
                        utilization_samples=live_samples.get(device),
                    )
                )
            pipeline.compile(jit_compile=True)
            if args.resume:
                stack.enter_context(profile_recovery_callback(observer.recovery_seconds))
            pipeline.fit(
                fold=args.fold,
                epochs=args.epochs,
                resume=args.resume,
                validation_steps=args.validation_steps,
                cross_validation=CrossValidationConfig(**fixture["split"]),
                batch_policy="per_device" if args.arm == "per_device" else "global",
                callbacks=[PerFoldFactory(lambda: observer)],
                verbose=2,
            )
            stack.close()
            if args.resident_steps:
                if observer.resident_batch is None:
                    raise RuntimeError("No device-staged fit batch was captured.")
                trace = nullcontext
                if args.resident_nvtx:
                    import nvtx

                    trace = partial(nvtx.annotate, "resident_trial", domain="medicai")
                with ExitStack() as control:
                    report["resident_memory"] = {}
                    for index, device in enumerate(devices):
                        memory = report["resident_memory"].setdefault(device, {})
                        control.enter_context(
                            _profile_fit(
                                memory,
                                gpu_index=index,
                                utilization_samples=resident_samples.get(device),
                            )
                        )
                    report["resident"] = profile_resident_steps(
                        observer.model, observer.resident_batch, args.resident_steps, trace=trace
                    )
        (path,) = pipeline.output_path.rglob("training_run.json")
        report["fit_configuration"] = json.loads(path.read_text(encoding="utf-8"))["run_metadata"]
        observed_batch = report["fit_configuration"]["batch_size"]
        if observed_batch != (24 if args.arm == "per_device" else 12):
            raise RuntimeError(f"Unexpected effective global batch size: {observed_batch}.")
        rows = report["epochs"]
        if len(rows) != args.epochs or any(
            row["batches"] != args.steps or row["loss"] is None or row["val_loss"] is None
            for row in rows
        ):
            raise RuntimeError("Training did not complete the requested finite epochs.")
        warm = rows[args.warmup_epochs :]
        if not any(row["optimizer_updates"] > 0 for row in warm):
            raise RuntimeError("No warm optimizer update completed.")
        report["median_warm_epoch_seconds"] = median(row["elapsed_s"] for row in warm)
        report["median_warm_phase_seconds"] = {
            phase: median(row[f"{phase}_seconds"] for row in warm)
            for phase in (
                "training",
                "validation",
                "epoch_end",
                "checkpoint_save",
                "recovery_callback",
            )
        }
        report["warm_checkpoint_writes"] = {
            kind: durations(
                [
                    write["seconds"]
                    for row in warm
                    for write in row["checkpoint_writes"]
                    if write["kind"] == kind
                ]
            )
            for kind in ("best", "periodic", "recovery")
        }
        if any(
            sum(write["kind"] == "recovery" for write in row["checkpoint_writes"])
            != int(args.resume)
            for row in rows
        ):
            raise RuntimeError("Recovery weight writes do not match the requested policy.")
        report["training_patches_per_epoch"] = args.steps * observed_batch
        report["validation_patches_per_epoch"] = args.validation_steps * observed_batch
        report["warm_training_patches_per_epoch_second"] = median(
            row["batches"] * observed_batch / row["elapsed_s"] for row in warm
        )
        if probe is not None:
            records = report["warm_steps"]
            if len(records) != len(warm) * args.steps or any(
                row["batches_read"] != 1 for row in records
            ):
                raise RuntimeError("The loader trace did not match the warm training schedule.")
            report["loader"] = summarize_warm_input(records)
        if args.profile_gpu:
            phases = [phase for row in warm for phase in row["phase_timestamps"]]
            control_phases = [
                {"name": "resident_training", "start": trial["start"], "end": trial["end"]}
                for trial in report.get("resident", {}).get("trials", ())
            ]
            report["gpu_utilization"] = {
                device: {
                    **summarize_utilization(live_samples[device], phases),
                    **summarize_utilization(resident_samples[device], control_phases),
                }
                for device in devices
            }
            report["gpu_warm_utilization_trace"] = {
                device: [
                    {"time": time, "gpu_pct": gpu, "memory_activity_pct": memory}
                    for time, gpu, memory in (*live_samples[device], *resident_samples[device])
                    if any(
                        phase["start"] <= time < phase["end"] for phase in phases + control_phases
                    )
                ]
                for device in devices
            }
            if any(
                not device["training"]["samples"] for device in report["gpu_utilization"].values()
            ):
                raise RuntimeError("No warm training utilization samples were collected.")
        if args.score_epochs:
            if set(observer.snapshots) != set(args.score_epochs):
                raise RuntimeError("One or more requested evaluation snapshots are missing.")
            score_snapshots(pipeline, observer, devices[0], report)
        report["result"] = "complete"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_json(args.output, report)


def output_path(args: argparse.Namespace) -> Path:
    """Keep each fold and benchmark arm in an isolated output directory."""
    recovery = "recovery" if args.resume else "no_recovery"
    return (
        args.work
        / "distributed"
        / f"{args.arm}_{args.threads}_{args.steps}_{args.validation_steps}_{recovery}"
        / f"fold_{args.fold}"
    )


def main() -> None:
    """Run one arm per fresh process, excluding the cold epoch from throughput."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("single", "global", "per_device"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--validation-steps", type=int, default=2)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4, help="Training Grain reader threads.")
    parser.add_argument(
        "--resume", action="store_true", help="Enable the stock epoch recovery callback."
    )
    parser.add_argument(
        "--score-epochs",
        nargs="*",
        type=int,
        default=(),
        help="Completed epochs to score on the held-out fold; requires --resume.",
    )
    parser.add_argument("--profile-loader", action="store_true")
    parser.add_argument(
        "--profile-gpu", action="store_true", help="Sample per-device NVML utilization."
    )
    parser.add_argument(
        "--resident-steps", type=int, default=0, help="Steps in each device-resident replay trial."
    )
    parser.add_argument(
        "--resident-nvtx",
        action="store_true",
        help="Mark only the first warm resident trial for external CUDA tracing.",
    )
    args = parser.parse_args()
    if (
        not 1 <= args.warmup_epochs < args.epochs
        or min(args.steps, args.validation_steps, args.threads) < 1
        or args.fold < 0
    ):
        parser.error("Use positive step and reader counts, a nonnegative fold, and a warm epoch.")
    if args.resident_steps < 0 or (args.resident_steps and not args.profile_loader):
        parser.error("Use a nonnegative replay step count; replay requires --profile-loader.")
    if args.resident_nvtx and not args.resident_steps:
        parser.error("The NVTX marker requires positive --resident-steps.")
    if args.score_epochs and (
        not args.resume or min(args.score_epochs) < 1 or max(args.score_epochs) > args.epochs
    ):
        parser.error("Snapshot scoring requires --resume and completed epochs within the run.")
    run(args)


if __name__ == "__main__":
    main()
