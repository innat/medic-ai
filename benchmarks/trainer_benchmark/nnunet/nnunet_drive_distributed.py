"""Compare the verified single-GPU DRIVE plan with two Keras batch policies."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import keras
import numpy as np

from benchmarks.trainer_benchmark.nnunet.nnunet_drive_memory_stages import open_drive
from benchmarks.trainer_benchmark.nnunet.nnunet_fit_batches import probe_jax_steps
from benchmarks.trainer_benchmark.nnunet.nnunet_loader_stages import LoaderStageProbe
from benchmarks.trainer_benchmark.nnunet.nnunet_paired_brats import (
    _profile_fit,
    _with_training_grain_options,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_planner_boundaries import save_json
from benchmarks.trainer_benchmark.nnunet.nnunet_planner_full_fit import FitProgress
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
        self.records = report.setdefault("warm_steps", []) if probe is not None else None

    def on_train_begin(self, logs=None) -> None:
        if self.probe is None:
            return
        self.original_train_function = self.model.train_function
        timed = probe_jax_steps(
            self.original_train_function,
            self.records,
            limit=(self.args.epochs - self.args.warmup_epochs) * self.args.steps,
            ready=None,
            input_context=self.probe.input_read,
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
        super().on_epoch_begin(epoch, logs)

    def on_test_begin(self, logs=None) -> None:
        self.validation_started = perf_counter()
        self.training_seconds = self.validation_started - self.started

    def on_test_end(self, logs=None) -> None:
        self.validation_seconds = perf_counter() - self.validation_started

    def on_epoch_end(self, epoch, logs=None) -> None:
        super().on_epoch_end(epoch, logs)
        self.rows[-1].update(
            training_seconds=self.training_seconds,
            validation_seconds=self.validation_seconds,
        )
        for name in ("final_foreground_dice", "val_final_foreground_dice"):
            value = float(logs.get(name, float("nan")))
            self.rows[-1][name] = value if np.isfinite(value) else None

    def on_train_end(self, logs=None) -> None:
        if self.probe is not None:
            self.model.train_function = self.original_train_function


def run(args: argparse.Namespace) -> None:
    """Report warm batches and patches per second and peak usage on each GPU."""
    devices = keras.distribution.list_devices("gpu")
    required_devices = 1 if args.arm == "single" else 2
    report = {
        "arm": args.arm,
        "keras": keras.__version__,
        "devices": devices,
        "visible_logical_cpus": os.cpu_count(),
        "warmup_epochs": args.warmup_epochs,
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
        pipeline.output_path = args.work / "distributed" / f"{args.arm}_{args.threads}"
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
                stack.enter_context(_profile_fit(memory, gpu_index=index, monitor_host=index == 0))
            pipeline.compile(jit_compile=True)
            pipeline.fit(
                epochs=args.epochs,
                validation_steps=2,
                cross_validation=CrossValidationConfig(**fixture["split"]),
                batch_policy="per_device" if args.arm == "per_device" else "global",
                callbacks=[PerFoldFactory(lambda: ObserveDistributedFit(report, args, probe))],
                verbose=2,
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
        report["result"] = "complete"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_json(args.output, report)


def main() -> None:
    """Run one arm per fresh process, excluding the cold epoch from throughput."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("single", "global", "per_device"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4, help="Training Grain reader threads.")
    parser.add_argument("--profile-loader", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.warmup_epochs < args.epochs or min(args.steps, args.threads) < 1:
        parser.error("Use positive step and reader counts and at least one warm epoch.")
    run(args)


if __name__ == "__main__":
    main()
