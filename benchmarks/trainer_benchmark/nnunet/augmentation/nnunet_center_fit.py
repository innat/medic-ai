"""Validate the experimental center-output path on actual nnU-Net loader batches."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np


def full_grid_augmentor(*args, **kwargs):
    """Keep the original grid for the reference benchmark arm."""
    from medicai.trainers.nnunet.transforms.augmentation import AugmentationPipeline

    return AugmentationPipeline(*args, **{**kwargs, "center_output": False})


def _compare_batches(reference, candidate) -> dict:
    left_image, left_targets = reference
    right_image, right_targets = candidate
    np.testing.assert_allclose(right_image, left_image, rtol=2e-5, atol=2e-5)
    assert left_targets.keys() == right_targets.keys()
    for name in left_targets:
        np.testing.assert_array_equal(right_targets[name], left_targets[name])
    return {
        "image_max_absolute_error": float(np.max(np.abs(right_image - left_image))),
        "exact_target_heads": list(left_targets),
    }


def main() -> None:
    """Compare real patch batches from both paths outside the timed fits."""
    import jax
    import keras

    from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
        _folds,
        _write_json,
    )
    from medicai.trainers.nnunet import CrossValidationConfig, DatasetManifest, nnUNetPipeline
    from medicai.trainers.nnunet import pipeline as pipeline_module

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--indices", nargs="+", type=int, default=[0, 1, 6, 11, 30, 32, 46, 63])
    args = parser.parse_args()
    if jax.default_backend() != "cpu" or min(args.indices) < 0:
        parser.error("Run on JAX CPU with nonnegative sampler indices.")

    keras.mixed_precision.set_global_policy("mixed_float16")
    pipeline = nnUNetPipeline(args.work_dir)
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    folds = CrossValidationConfig(splits=_folds([case.id for case in manifest.cases]))
    datasets = []
    with patch.object(pipeline_module, "build_pygrain_dataset", lambda dataset, **_: dataset):
        with patch.object(pipeline_module, "AugmentationPipeline", full_grid_augmentor):
            datasets.append(pipeline.dataset(fold=1, cross_validation=folds, seed=19))
        datasets.append(pipeline.dataset(fold=1, cross_validation=folds, seed=19))
    if datasets[0].augmentor._uses_center_output or not datasets[1].augmentor._uses_center_output:
        raise RuntimeError("Expected a full-grid reference and integrated center-output loader.")

    report = {"fold": 1, "seed": 19, "batches": []}
    for index in args.indices:
        row = _compare_batches(*(ds._sample_batch(index, seed=19) for ds in datasets))
        report["batches"].append({"index": index, **row})
        _write_json(args.report, report)
        print(f"Compared sampler batch {index}: {row}", flush=True)


if __name__ == "__main__":
    main()
