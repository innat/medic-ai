"""Compare full DRIVE fit on live Grain and a frozen replay of its batches."""

import argparse
import json
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import keras
from keras import ops

from benchmarks.trainer_benchmark.nnunet.nnunet_drive_memory_stages import (
    load_batch,
    open_drive,
    save_batch,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_paired_brats import _profile_fit
from benchmarks.trainer_benchmark.nnunet.nnunet_planner_boundaries import save_json
from benchmarks.trainer_benchmark.nnunet.nnunet_planner_full_fit import FitProgress
from medicai.trainers.nnunet import CrossValidationConfig, PerFoldFactory
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.preprocessing import hash_source_file
from medicai.trainers.nnunet.splits import normalize_case_id
from medicai.trainers.nnunet.utils.config import TrainingConfig, nnUNetPlan

SEED = 57
THREADS = 4
STAGES = ("freeze", "live", "frozen", "live_sync", "frozen_sync")


def freeze_batches(pipeline, fixture: dict, directory: Path, args: argparse.Namespace) -> dict:
    """Capture the batches from the production indexed and shuffled fold streams."""
    directory.mkdir(parents=True)
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    cfg = TrainingConfig(n_epochs=args.epochs, iters_per_epoch=args.steps)
    files, splits, create_dataset, _ = pipeline._build_datasets(
        plan,
        cfg,
        cross_validation=CrossValidationConfig(**fixture["split"]),
        num_threads=THREADS,
        seed=pipeline_module._DEFAULT_SEED,
        validation_batches=args.validation_steps,
    )
    counts = {"train": args.epochs * args.steps, "val": args.validation_steps}
    artifacts = {}
    for mode, count in counts.items():
        wanted = set(splits[0][mode])
        selected = [path for path in files if normalize_case_id(path.stem) in wanted]
        training = mode == "train"
        stream = create_dataset(
            selected, augment=training, num_epochs=args.epochs if training else 1
        )
        artifacts[mode] = []
        for index, (image, targets) in enumerate(stream):
            if index >= count or image.shape[0] != args.batch:
                raise ValueError(f"The {mode} stream does not match the frozen-fit protocol.")
            path = directory / f"{mode}_{index:03}.npz"
            save_batch(path, image, targets)
            artifacts[mode].append({"file": path.name, "sha256": hash_source_file(path)})
        if len(artifacts[mode]) != count:
            raise ValueError(f"Expected {count} batches in the {mode} stream.")
    meta = {
        "fold": splits[0],
        "epochs": args.epochs,
        "steps": args.steps,
        "validation_steps": args.validation_steps,
        "cache_sha256": fixture["cache_sha256"],
        "batches": artifacts,
    }
    save_json(directory / "manifest.json", meta)
    return meta


def replay_dataset(paths: list[Path], *, num_threads: int = THREADS):
    """Read frozen host batches through the same Grain IterDataset adapter."""
    import grain.python as pygrain

    return (
        pygrain.MapDataset.range(len(paths))
        .map(lambda index: load_batch(paths[index]))
        .to_iter_dataset(read_options=pygrain.ReadOptions(num_threads=num_threads))
    )


def replay_builder(build, directory: Path, args: argparse.Namespace, cache_sha256: dict):
    """Replace only the dataset factories, preserving split and trainer wiring."""
    meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected = {
        "epochs": args.epochs,
        "steps": args.steps,
        "validation_steps": args.validation_steps,
        "cache_sha256": cache_sha256,
    }
    if any(meta[key] != value for key, value in expected.items()):
        raise ValueError("Frozen batches do not match the requested fit protocol.")
    paths = {}
    for mode, records in meta["batches"].items():
        paths[mode] = [directory / row["file"] for row in records]
        for path, row in zip(paths[mode], records, strict=True):
            if hash_source_file(path) != row["sha256"]:
                raise ValueError(f"Frozen batch changed: {path}.")

    def build_with_replay(*values, **kwargs):
        cases, splits, _, augmentor = build(*values, **kwargs)
        # Cached splits are sorted on load. The sampler selects from the
        # ordered case-file list by membership, not by split-list order.
        if any(sorted(splits[0][mode]) != sorted(meta["fold"][mode]) for mode in ("train", "val")):
            raise ValueError("The live and frozen splits differ.")

        def create_dataset(file_list, augment=True, *, num_epochs=1, start_epoch=0):
            mode = "train" if augment else "val"
            requested = {normalize_case_id(path.stem) for path in file_list}
            if requested != set(meta["fold"][mode]):
                raise ValueError(f"Unexpected {mode} cases in frozen replay.")
            if augment and num_epochs != args.epochs:
                raise ValueError("Frozen training requires the captured epoch horizon.")
            first = start_epoch * args.steps if augment else 0
            return replay_dataset(paths[mode][first:])

        return cases, splits, create_dataset, augmentor

    return build_with_replay, meta


class FitMemoryTimeline(FitProgress):
    """Locate a failure without synchronizing steps in the baseline arms."""

    def __init__(self, report: dict, sync: bool) -> None:
        super().__init__(report["epochs"])
        self.report = report
        self.sync = sync
        self.seen_validation = 0

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        """Record the epoch before the first training batch."""
        self.report["last_event"] = {"epoch": epoch, "stage": "epoch_begin"}
        self.seen_validation = 0
        super().on_epoch_begin(epoch, logs)

    def on_train_batch_begin(self, batch: int, logs: dict | None = None) -> None:
        """Identify the active training batch."""
        self.report["last_event"].update(stage="train_step", train_batch=batch)

    def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
        """Optionally block on the training loss before the next batch."""
        super().on_train_batch_end(batch, logs)
        if self.sync:
            self.report["last_event"]["stage"] = "train_loss_readback"
            ops.convert_to_numpy(logs["loss"])

    def on_test_begin(self, logs: dict | None = None) -> None:
        """Mark entry into Keras validation."""
        self.report["last_event"]["stage"] = "validation_begin"

    def on_test_batch_begin(self, batch: int, logs: dict | None = None) -> None:
        """Identify the active validation batch."""
        self.report["last_event"].update(stage="validation_step", validation_batch=batch)

    def on_test_batch_end(self, batch: int, logs: dict | None = None) -> None:
        """Optionally block on the validation loss before the next batch."""
        self.seen_validation += 1
        if self.sync:
            self.report["last_event"]["stage"] = "validation_loss_readback"
            ops.convert_to_numpy(logs["loss"])

    def on_test_end(self, logs: dict | None = None) -> None:
        """Mark the boundary before epoch-end callbacks and checkpointing."""
        self.report["last_event"]["stage"] = "epoch_end_callbacks"

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        """Record finished batch counts and optimizer updates."""
        super().on_epoch_end(epoch, logs)
        self.rows[-1]["validation_batches"] = self.seen_validation
        self.report["last_event"]["stage"] = "epoch_complete"


def run(args: argparse.Namespace) -> None:
    """Run one full-fit arm with the same checkpoints, schedule, and epoch lengths."""
    gpu = args.device == "gpu"
    model_jit = gpu and not args.no_model_jit
    reader_threads = 1 if args.serial_reader else THREADS
    report = {
        "stage": args.stage,
        "batch": args.batch,
        "model_jit": model_jit,
        "reader_threads": reader_threads,
        "prefetch_buffer_size": 1 if args.serial_reader else None,
        "epochs": [],
        "memory": {},
    }
    report["last_event"] = {"stage": "setup"}
    try:
        if keras.config.backend() != "jax" or (gpu and not keras.distribution.list_devices("gpu")):
            raise RuntimeError("The probe requires the Keras JAX backend and requested device.")
        keras.utils.set_random_seed(SEED)
        keras.mixed_precision.set_global_policy("mixed_float16" if gpu else "float32")
        pipeline, fixture = open_drive(args.work, args.batch)
        directory = args.work / f"fit_frozen_{args.batch}"
        report["cache_sha256"] = fixture["cache_sha256"]
        if args.stage == "freeze":
            with keras.device("cpu"):
                report["protocol"] = freeze_batches(pipeline, fixture, directory, args)
        else:
            run_name = f"{args.batch}_{args.stage}"
            if args.no_model_jit:
                run_name += "_no_model_jit"
            if args.serial_reader:
                run_name += "_serial_reader"
            pipeline.output_path = args.work / "fit_runs" / run_name
            override = nullcontext()
            if args.stage.startswith("frozen"):
                builder, meta = replay_builder(
                    pipeline._build_datasets, directory, args, fixture["cache_sha256"]
                )
                report["protocol"] = meta
                override = patch.object(pipeline, "_build_datasets", builder)
            monitor = _profile_fit(report["memory"], monitor_host=True) if gpu else nullcontext()
            reader_override = nullcontext()
            if args.serial_reader:
                reader_override = patch.object(
                    pipeline_module,
                    "build_pygrain_dataset",
                    partial(pipeline_module.build_pygrain_dataset, prefetch_buffer_size=1),
                )
            with (
                keras.device("gpu:0" if gpu else "cpu"),
                patch.multiple(
                    pipeline_module,
                    _DEFAULT_STEPS_PER_EPOCH=args.steps,
                    _DEFAULT_NUM_THREADS=reader_threads,
                ),
                override,
                reader_override,
                monitor,
            ):
                pipeline.compile(jit_compile=model_jit)
                pipeline.fit(
                    cross_validation=CrossValidationConfig(**fixture["split"]),
                    epochs=args.epochs,
                    validation_steps=args.validation_steps,
                    callbacks=[
                        PerFoldFactory(
                            lambda: FitMemoryTimeline(report, args.stage.endswith("_sync"))
                        )
                    ],
                    verbose=2,
                )
            if len(report["epochs"]) != args.epochs or any(
                row["loss"] is None
                or row["val_loss"] is None
                or row["batches"] != args.steps
                or row["validation_batches"] != args.validation_steps
                for row in report["epochs"]
            ):
                raise RuntimeError("The fit did not finish the requested finite epochs.")
            if not any(row["optimizer_updates"] for row in report["epochs"]):
                raise RuntimeError("No optimizer update completed.")
        report["result"] = "complete"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_json(args.output, report)


def main() -> None:
    """Capture the real batch sequence or run one isolated full-fit workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--batch", type=int, choices=(12, 13), default=13)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--validation-steps", type=int, default=2)
    parser.add_argument("--no-model-jit", action="store_true", help="Disable only model-step JIT.")
    parser.add_argument(
        "--serial-reader", action="store_true", help="Use one Grain reader and prefetch one batch."
    )
    args = parser.parse_args()
    if min(args.epochs, args.steps, args.validation_steps) < 1:
        parser.error("Set positive epoch and batch counts.")
    if args.serial_reader and args.stage not in {"live", "live_sync"}:
        parser.error("--serial-reader is only supported for live fit.")
    run(args)


if __name__ == "__main__":
    main()
