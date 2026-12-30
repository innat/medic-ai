"""Measure DRIVE weight-file save paths without training or changing checkpoint policy."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import keras
import numpy as np

from benchmarks.trainer_benchmark.nnunet.nnunet_atomic_recovery import (
    read_atomic_epoch,
    write_atomic_epoch,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_drive_memory_stages import open_drive
from benchmarks.trainer_benchmark.nnunet.nnunet_planner_boundaries import save_json


def hdf_inventory(path: Path) -> dict:
    """Count stored datasets and their allocated bytes per top-level HDF5 group."""
    import h5py

    report: dict[str, dict] = {}
    with h5py.File(path, "r") as stream:

        def visit(name, value):
            if isinstance(value, h5py.Dataset):
                group = report.setdefault(
                    name.split("/", 1)[0], {"datasets": 0, "storage_bytes": 0}
                )
                group["datasets"] += 1
                group["storage_bytes"] += int(value.id.get_storage_size())

        stream.visititems(visit)
    return report


def measure_saves(
    model: keras.Model, directory: Path, repeats: int, *, atomic_recovery: bool = False
) -> dict:
    """Rotate save order using the same model and populated recovery destinations."""
    directory.mkdir(parents=True)
    recovery = directory / "training_backup" / "latest.weights.h5"
    recovery.parent.mkdir()
    best = directory / "best_model.weights.h5"
    model.save_weights(best)
    model.save_weights(recovery)
    results: dict[str, list[dict]] = {"fresh": [], "overwrite": []}
    atomic_dir = directory / "atomic_backup"
    if atomic_recovery:
        write_atomic_epoch(model, atomic_dir, 1)
        results["atomic"] = []
    kinds = tuple(results)
    order = []
    for trial in range(repeats):
        offset = trial % len(kinds)
        trial_order = kinds[offset:] + kinds[:offset]
        order.extend(trial_order)
        for kind in trial_order:
            if kind == "atomic":
                started = perf_counter()
                path = write_atomic_epoch(model, atomic_dir, trial + 2)
                seconds = perf_counter() - started
                epoch = read_atomic_epoch(atomic_dir, repeats + 1)
                if epoch != trial + 2:
                    raise RuntimeError(f"Atomic save committed the wrong epoch: {epoch}.")
                results[kind].append({"seconds": seconds, "bytes": path.stat().st_size})
                continue
            path = directory / f"best_{trial}.pending.weights.h5" if kind == "fresh" else recovery
            if path.exists() != (kind == "overwrite"):
                raise RuntimeError(f"Unexpected initial file state for {kind} write.")
            started = perf_counter()
            model.save_weights(path, overwrite=True)
            seconds = perf_counter() - started
            results[kind].append({"seconds": seconds, "bytes": path.stat().st_size})
            if kind == "fresh":
                # Retain the latest file as in the best-model callback, rather than dropping dirty pages.
                path.replace(best)
    return {
        "writes": results,
        "write_order": order,
        "median_seconds": {
            kind: median(row["seconds"] for row in rows) for kind, rows in results.items()
        },
        "file_contents": hdf_inventory(recovery),
        **(
            {"atomic_file_contents": hdf_inventory(path=atomic_dir / recovery.name)}
            if atomic_recovery
            else {}
        ),
    }


def logical_bytes(variables) -> int:
    """Calculate the logical tensor footprint without copying device buffers."""
    return sum(int(np.prod(value.shape)) * np.dtype(value.dtype).itemsize for value in variables)


def run(args: argparse.Namespace) -> None:
    """Build the planned model and optimizer and benchmark Keras serialization only."""
    devices = keras.distribution.list_devices(args.device)
    report = {"keras": keras.__version__, "devices": devices, "arm": args.arm}
    try:
        want = 1 if args.arm == "single" else 2
        if keras.config.backend() != "jax" or len(devices) != want:
            raise RuntimeError(f"Expected JAX with {want} visible {args.device} device(s).")
        keras.utils.set_random_seed(57)
        keras.mixed_precision.set_global_policy("mixed_float16")
        pipeline, _ = open_drive(args.work, batch=12)
        scope = (
            keras.device(devices[0])
            if want == 1
            else keras.distribution.DataParallel(devices=devices).scope()
        )
        with scope:
            pipeline.compile(jit_compile=True)
            model = pipeline._compiled_trainer.model
            if not model.optimizer.built:
                model.optimizer.build(model.trainable_variables)
            model.optimizer.iterations.assign(16)
            report.update(
                parameters=model.count_params(),
                model_logical_bytes=logical_bytes(model.weights),
                optimizer_logical_bytes=logical_bytes(model.optimizer.variables),
                optimizer_slots=len(model.optimizer.variables),
            )
            report.update(
                measure_saves(
                    model,
                    args.work / "checkpoint_io" / args.arm,
                    args.repeats,
                    atomic_recovery=args.atomic_recovery,
                )
            )
        report["complete"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_json(args.output, report)


def main() -> None:
    """Run one one- or two-device save-only arm in an isolated process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("single", "global"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--atomic-recovery", action="store_true")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Use at least two write pairs to alternate save order.")
    run(args)


if __name__ == "__main__":
    main()
