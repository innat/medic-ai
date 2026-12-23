"""Validate the experimental center-output path on actual nnU-Net loader batches."""

import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np


def _center_window(source: tuple[int, ...], target: tuple[int, ...]) -> tuple[slice, ...]:
    if len(source) != len(target) or any(not 0 < out <= size for size, out in zip(source, target)):
        raise ValueError("The output patch must fit the source grid and have the same rank.")
    starts = [(size - out) // 2 for size, out in zip(source, target)]
    return tuple(slice(start, start + size) for start, size in zip(starts, target))


def _sample_center(affine, value, key, matrix, *, window):
    from keras import ops

    from medicai.trainers.nnunet.data.augmentation.spatial import _warp_categorical_patch
    from medicai.transforms.random.affine import _sample_batched_coordinates

    if key in affine._categorical_ids:
        return _warp_categorical_patch(
            value[..., 0],
            matrix[0],
            affine._categorical_ids[key],
            int(affine.fill_value[key]),
            output_window=window,
        )[..., None]
    # Use full-grid indices and the existing sampler's homogeneous coordinate math.
    axes = [ops.cast(ops.arange(axis.start, axis.stop), matrix.dtype) for axis in window]
    grid = ops.stack(ops.meshgrid(*axes, indexing="ij"), axis=-1)[None]
    homogeneous = ops.concatenate((grid, ops.ones_like(grid[..., :1])), axis=-1)
    coordinates = ops.einsum("bij,bdhwj->bdhwi", matrix, homogeneous)[..., :3]
    return ops.cast(
        _sample_batched_coordinates(
            ops.cast(value[None], "float32"),
            coordinates,
            affine.interpolation[key],
            affine.fill_mode[key],
            affine.fill_value[key],
        )[0],
        value.dtype,
    )


def _window_choice(choice, bundle, *, should_apply, window):
    from keras import ops

    from medicai.transforms.base import _collect_seed_variables

    keys = tuple(bundle.data)
    permutation = choice._sample_permutation_graph()
    count = choice._sample_num_choices()
    variables = _collect_seed_variables(choice.transforms)
    values = tuple(variable.value for variable in variables)
    inputs = tuple(bundle.data[key] for key in keys)

    def apply():
        return choice._apply_graph_step(
            inputs, 0, permutation, keys, bundle.meta, variables, values
        )

    def skip():
        return tuple(value[window] for value in inputs), values

    outputs, seeds = ops.cond(ops.logical_and(should_apply, count > 0), apply, skip)
    for variable, seed in zip(variables, seeds, strict=True):
        variable.assign(seed)
    bundle.data = dict(zip(keys, outputs, strict=True))
    return bundle


def _configure_center_output(augmentor):
    """Modify only a fresh full-3D JAX benchmark augmentor, not shared transforms."""
    from keras import config

    from medicai.trainers.nnunet.data.augmentation.spatial import _LabelAwareAffine
    from medicai.transforms import RandomChoice

    transforms = augmentor.transform.transforms
    if (
        config.backend() != "jax"
        or not augmentor.transform.jit_compile
        or len(augmentor.patch_size) != 3
        or augmentor.patch_transform is None
        or len(transforms) != 1
        or not isinstance(transforms[0], RandomChoice)
    ):
        raise ValueError("Center-output timing requires a fresh JAX full-3D spatial choice.")
    (choice,) = transforms
    if (
        choice.min_choices != 1
        or choice.max_choices != 1
        or any(
            not isinstance(affine, _LabelAwareAffine)
            or affine._is_hw_separable()
            or set(affine.keys) - {"image", "label", "normalization_mask"}
            for affine in choice.transforms
        )
    ):
        raise ValueError("Expected one nonseparable affine per patch, with no cascade inputs.")
    window = _center_window(augmentor.initial_patch_size, augmentor.patch_size)
    for affine in choice.transforms:
        affine._apply_tensor = partial(_sample_center, affine, window=window)
    choice._apply_graph_choice = partial(_window_choice, choice, window=window)
    return augmentor


def center_output_augmentor(*args, **kwargs):
    """Create the opt-in augmentor used only by the matched benchmark."""
    from medicai.trainers.nnunet.data.augmentation.transforms import AugmentationPipeline

    return _configure_center_output(AugmentationPipeline(*args, **kwargs))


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

    from benchmarks.nnunet_paired_brats import _folds, _write_json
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
    pipeline = nnUNetPipeline(args.work_dir, intensity_augmentation=True)
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    folds = CrossValidationConfig(splits=_folds([case.id for case in manifest.cases]))
    datasets = []
    with patch.object(pipeline_module, "build_pygrain_dataset", lambda dataset, **_: dataset):
        datasets.append(pipeline.dataset(fold=1, cross_validation=folds, seed=19))
        with patch.object(pipeline_module, "AugmentationPipeline", center_output_augmentor):
            datasets.append(pipeline.dataset(fold=1, cross_validation=folds, seed=19))

    report = {"fold": 1, "seed": 19, "batches": []}
    for index in args.indices:
        row = _compare_batches(*(ds._sample_batch(index, seed=19) for ds in datasets))
        report["batches"].append({"index": index, **row})
        _write_json(args.report, report)
        print(f"Compared sampler batch {index}: {row}", flush=True)


if __name__ == "__main__":
    main()
