"""Measure whether smaller local batches or distribution limit DRIVE step scaling."""

import argparse
import os
from pathlib import Path

import keras
import numpy as np

from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_boundaries import save_json
from benchmarks.trainer_benchmark.nnunet.training.nnunet_drive_distributed import (
    profile_resident_steps,
)
from benchmarks.trainer_benchmark.nnunet.training.nnunet_drive_memory_stages import (
    load_batch,
    open_drive,
    save_batch,
)
from medicai.trainers.nnunet import CrossValidationConfig
from medicai.trainers.nnunet.preprocessing import hash_source_file

PARTS = {"full": slice(12), "first": slice(6), "second": slice(6, 12)}


def select_batch(batch: tuple, part: str) -> tuple:
    """Slice the same six patches from the image and every supervision target."""
    image, targets = batch
    if len(image) != 12 or any(len(target) != 12 for target in targets.values()):
        raise ValueError("Expected 12 frozen patches for the image and every target.")
    selection = PARTS[part]
    return image[selection], {name: target[selection] for name, target in targets.items()}


def measure_batch(
    model: keras.Model, batch: tuple, mesh: keras.distribution.DataParallel | None, steps: int
) -> dict:
    """Use Keras placement and time its existing resident train-step replay."""
    for _ in range(3):
        logs = model.train_on_batch(*batch, return_dict=True)
        if not np.isfinite(logs["loss"]):
            raise RuntimeError("The warm-up step produced a nonfinite loss.")

    def place(value):
        if mesh is None:
            return keras.ops.convert_to_tensor(value)
        return keras.distribution.distribute_tensor(value, mesh.get_data_layout(value.shape))

    staged = keras.tree.map_structure(place, batch)
    # Match train_on_batch's (inputs, targets, sample_weight) structure.
    return profile_resident_steps(model, (*staged, None), steps)


def run(args: argparse.Namespace) -> None:
    """Freeze the shared batch or run one isolated solo/pair measurement."""
    report = {
        "arm": args.arm,
        "part": args.part,
        "keras": keras.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        if keras.config.backend() != "jax":
            raise RuntimeError("This probe uses the Keras JAX resident-step benchmark.")
        keras.utils.set_random_seed(57)
        pipeline, fixture = open_drive(args.work, batch=12)
        batch_path = args.work / "resident_batch12.npz"
        report["cache_sha256"] = fixture["cache_sha256"]
        if args.arm == "freeze":
            keras.mixed_precision.set_global_policy("float32")
            with keras.device("cpu"):
                dataset = pipeline.dataset(
                    split="train",
                    num_threads=4,
                    cross_validation=CrossValidationConfig(**fixture["split"]),
                )
                image, targets = select_batch(next(iter(dataset)), "full")
                save_batch(batch_path, image, targets)
        else:
            devices = keras.distribution.list_devices("gpu")
            pair = args.arm == "pair"
            if len(devices) != (2 if pair else 1):
                raise RuntimeError(f"Unexpected visible GPU devices for {args.arm}: {devices}.")
            keras.mixed_precision.set_global_policy("mixed_float16")
            batch = select_batch(load_batch(batch_path), args.part)
            mesh = keras.distribution.DataParallel(devices=devices) if pair else None
            scope = mesh.scope() if mesh is not None else keras.device(devices[0])
            with scope:
                pipeline.compile(jit_compile=True)
                model = pipeline._compiled_trainer.model
                report.update(
                    parameters=model.count_params(),
                    batch_size=len(batch[0]),
                    samples_per_device=len(batch[0]) // len(devices),
                    devices=devices,
                    timing=measure_batch(model, batch, mesh, args.steps),
                )
        report["batch_sha256"] = hash_source_file(batch_path)
        report["result"] = "complete"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_json(args.output, report)


def main() -> None:
    """Select the shared DRIVE batch, a solo half, or the sharded full batch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("freeze", "solo", "pair"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--part", choices=tuple(PARTS), default="full")
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if args.steps < 1 or (args.arm != "solo" and args.part != "full"):
        parser.error("Use positive steps; only solo runs may select a half-batch.")
    run(args)


if __name__ == "__main__":
    main()
