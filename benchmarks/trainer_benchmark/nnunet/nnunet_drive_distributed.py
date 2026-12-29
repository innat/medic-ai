"""Compare the verified single-GPU DRIVE plan with two Keras batch policies."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import keras

from benchmarks.trainer_benchmark.nnunet.nnunet_drive_memory_stages import open_drive
from benchmarks.trainer_benchmark.nnunet.nnunet_paired_brats import _profile_fit
from benchmarks.trainer_benchmark.nnunet.nnunet_planner_boundaries import save_json
from benchmarks.trainer_benchmark.nnunet.nnunet_planner_full_fit import FitProgress
from medicai.trainers.nnunet import CrossValidationConfig, PerFoldFactory
from medicai.trainers.nnunet import pipeline as pipeline_module


def run(args: argparse.Namespace) -> None:
    """Report warm batches and patches per second and peak usage on each GPU."""
    devices = keras.distribution.list_devices("gpu")
    required_devices = 1 if args.arm == "single" else 2
    report = {
        "arm": args.arm,
        "keras": keras.__version__,
        "devices": devices,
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
        pipeline.output_path = args.work / "distributed" / args.arm
        report["cache_sha256"] = fixture["cache_sha256"]
        scope = (
            keras.device(devices[0])
            if args.arm == "single"
            else keras.distribution.DataParallel(devices=devices).scope()
        )
        with (
            scope,
            patch.multiple(
                pipeline_module,
                _DEFAULT_STEPS_PER_EPOCH=args.steps,
                _DEFAULT_NUM_THREADS=4,
            ),
            ExitStack() as stack,
        ):
            for index, device in enumerate(devices):
                memory = report["memory"].setdefault(str(device), {})
                stack.enter_context(_profile_fit(memory, gpu_index=index, monitor_host=index == 0))
            pipeline.compile(jit_compile=True)
            pipeline.fit(
                epochs=args.epochs,
                validation_steps=2,
                cross_validation=CrossValidationConfig(**fixture["split"]),
                batch_policy="per_device" if args.arm == "per_device" else "global",
                callbacks=[PerFoldFactory(lambda: FitProgress(report["epochs"]))],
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
        if not any(row["optimizer_updates"] > 0 for row in rows[1:]):
            raise RuntimeError("No warm optimizer update completed.")
        report["median_warm_epoch_seconds"] = median(row["elapsed_s"] for row in rows[1:])
        report["warm_training_patches_per_epoch_second"] = median(
            row["batches"] * observed_batch / row["elapsed_s"] for row in rows[1:]
        )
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
    args = parser.parse_args()
    if args.epochs < 2 or args.steps < 1:
        parser.error("Use at least two epochs and positive step counts.")
    run(args)


if __name__ == "__main__":
    main()
