"""Compare matched 3D BraTS epoch profiles downloaded from Kaggle."""

import argparse
import json
import math
from pathlib import Path
from typing import Any


def tensorflow_allocator_peak() -> int:
    """Return peak bytes in TensorFlow's allocator for the single visible GPU."""
    import tensorflow as tf

    return tf.config.experimental.get_memory_info("GPU:0")["peak"]


def _read_report(directory: Path, name: str) -> dict[str, Any]:
    matches = list(directory.rglob(name))
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} under {directory}; found {len(matches)}.")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def compare_profiles(tensorflow_dir: Path, jax_dir: Path) -> dict[str, Any]:
    """Compare two standard 250/50, two-epoch runs after validating provenance.

    Backend-specific JIT settings are reported but are not required to match.
    Allocator peaks are framework-specific, not total device memory usage.
    """
    paths = (tensorflow_dir, jax_dir)
    first, second = (_read_report(path, "epoch_profile.json") for path in paths)
    for key in ("revision", "keras_version", "gpu_name", "configuration", "fold", "precision"):
        if first.get(key) is None or first[key] != second.get(key):
            raise ValueError(f"Profiles differ in or are missing {key}.")
    if any((p.get("configuration"), p.get("fold")) != ("3d_fullres", 0) for p in (first, second)):
        raise ValueError("Expected 3d_fullres fold 0 in both profiles.")

    runs = [_read_report(path, "training_run.json") for path in paths]
    for key in (
        "architecture",
        "dataset",
        "network_config",
        "output_spec",
        "trainer",
        "training_config",
    ):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"Checkpoint provenance differs in {key}.")
    for key in ("batch_size", "fold_train_cases", "fold_validation_cases", "steps_per_epoch"):
        if runs[0]["run_metadata"][key] != runs[1]["run_metadata"][key]:
            raise ValueError(f"Run metadata differs in {key}.")
    if (
        runs[0]["network_config"]["patch_size"] != [128, 128, 128]
        or runs[0]["run_metadata"]["batch_size"] != 2
    ):
        raise ValueError("Expected planned 128 x 128 x 128 patches and batch size 2.")

    def compile_signature(run):
        config = dict(run["compile_config"])
        options = dict(config["compile_kwargs"])
        options.pop("jit_compile", None)
        config["compile_kwargs"] = options
        return config

    if compile_signature(runs[0]) != compile_signature(runs[1]):
        raise ValueError("Non-JIT compile settings differ.")

    def summarize(profile, expected_backend):
        if profile["backend"] != expected_backend:
            raise ValueError(f"Expected a {expected_backend} profile.")
        epochs = profile["epochs"]
        if [epoch["epoch"] for epoch in epochs] != [1, 2]:
            raise ValueError("Both profiles must finish the first and warm epochs.")
        for epoch in epochs:
            if epoch["batch_counts"] != {"train": 250, "validation": 50}:
                raise ValueError("Each epoch must finish 250 training and 50 validation batches.")
            if not all(math.isfinite(epoch[key]) for key in ("train_loss", "val_loss")):
                raise ValueError("Losses must be finite in both epochs.")
        if not profile.get("checkpoint_reload", {}).get("verified"):
            raise ValueError("Both final checkpoints must pass reload verification.")
        if not profile.get("allocator_peak_bytes"):
            raise ValueError(f"Missing {expected_backend} GPU allocator peak.")

        augmentation = profile["loader_worker_times"]["train"]["augmentation"]
        return {
            "runtime_version": profile["runtime_version"],
            "model_jit": profile["jit_compile"],
            "augmentation_jit": profile["augmentation_jit_compile"],
            "first_epoch_seconds": epochs[0]["epoch_wall_seconds"],
            "warm_epoch_seconds": epochs[1]["epoch_wall_seconds"],
            "fit_wall_seconds": profile["fit_wall_seconds"],
            "optimizer_updates": (
                profile["optimizer_iterations"]["final"]
                - profile["optimizer_iterations"]["initial"]
            ),
            "augmentation_worker_seconds_per_patch": augmentation["seconds"]
            / augmentation["calls"],
            "training_archive_reads": profile["loader_worker_times"]["train"]["npz_miss"]["calls"],
            "allocator_peak_gib": profile["allocator_peak_bytes"] / 2**30,
            "checkpoint_max_abs_error": profile["checkpoint_reload"]["max_abs_error"],
        }

    return {
        "revision": first["revision"],
        "gpu_name": first["gpu_name"],
        "precision": first["precision"],
        "tensorflow": summarize(first, "tensorflow"),
        "jax": summarize(second, "jax"),
        "notes": "Worker times overlap; allocator peaks are not total GPU memory usage.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tensorflow_dir", type=Path)
    parser.add_argument("jax_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_profiles(args.tensorflow_dir, args.jax_dir), indent=2))
