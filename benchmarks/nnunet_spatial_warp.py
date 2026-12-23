"""Separate image interpolation and categorical voting on matched nnU-Net patches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmarks.nnunet_paired_brats import _find_cases, _folds, _prepare_medicai, _write_json


def _capture_patch(dataset, batch_index: int, seed: int, slot: int) -> dict:
    """Tap the production sampler just before augmentation, retaining one slot."""
    captured = {}
    current_slot = 0

    def capture(image, label, *, patch_size, normalization_mask=None, **kwargs):
        nonlocal current_slot
        if current_slot == slot:
            captured.update(image=image, label=label)
            if normalization_mask is not None:
                captured["normalization_mask"] = normalization_mask
        current_slot += 1
        crop = _center_window(label.shape, patch_size)
        return image[crop], label[crop]

    with patch.object(dataset, "augmentor", capture):
        dataset._sample_batch(batch_index, seed=seed)
    if not captured:
        raise RuntimeError(f"The sampler did not provide slot {slot}.")
    return captured


def _kernels(affine, keys: tuple[str, ...]) -> dict:
    import jax

    from medicai.transforms import RandomAffine

    def per_key(key):
        def kernel(inputs, matrix):
            return affine._apply_tensor(inputs[key], key, matrix)

        return jax.jit(kernel)

    def joint(inputs, matrix):
        return {key: affine._apply_tensor(inputs[key], key, matrix) for key in keys}

    def nearest_control(inputs, matrix):
        return RandomAffine._apply_tensor(affine, inputs["label"], "label", matrix)

    kernels = {
        "image_trilinear": per_key("image"),
        "categorical_vote": per_key("label"),
        "categorical_nearest_control": jax.jit(nearest_control),
        "joint": jax.jit(joint),
    }
    if "normalization_mask" in keys:
        kernels["normalization_mask_nearest"] = per_key("normalization_mask")
    return kernels


def _center_window(source: tuple[int, ...], target: tuple[int, ...]) -> tuple[slice, ...]:
    if len(source) != len(target) or any(not 0 < out <= size for size, out in zip(source, target)):
        raise ValueError("The output patch must fit the source grid and have the same rank.")
    starts = [(size - out) // 2 for size, out in zip(source, target)]
    return tuple(slice(start, start + size) for start, size in zip(starts, target))


def _center_kernels(
    affine, keys: tuple[str, ...], source: tuple[int, ...], target: tuple[int, ...]
) -> tuple[dict, dict]:
    """Build matched full-grid and output-window kernels for the nonseparable 3D path."""
    import jax
    from keras import ops

    from medicai.trainers.nnunet.data.augmentation.spatial import _warp_categorical_patch
    from medicai.transforms.random.affine import _sample_batched_coordinates

    if len(source) != 3 or affine._is_hw_separable():
        raise ValueError("The center-output benchmark only covers the full 3D affine path.")
    if set(keys) - {"image", "label", "normalization_mask"}:
        raise ValueError("The center-output benchmark does not profile cascade inputs.")
    window = _center_window(source, target)
    spatial_keys = {"image": "image_trilinear", "label": "categorical_vote"}
    if "normalization_mask" in keys:
        spatial_keys["normalization_mask"] = "normalization_mask_nearest"

    def sample(value, key, matrix):
        if key in affine._categorical_ids:
            return _warp_categorical_patch(
                value[..., 0],
                matrix[0],
                affine._categorical_ids[key],
                int(affine.fill_value[key]),
                output_window=window,
            )[..., None]
        # Coordinates are the original full-grid indices, not a recentered affine.
        axes = [ops.cast(ops.arange(axis.start, axis.stop), matrix.dtype) for axis in window]
        grid = ops.stack(ops.meshgrid(*axes, indexing="ij"), axis=-1)
        grid = ops.broadcast_to(grid, (1, *target, 3))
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

    def one(key):
        return jax.jit(lambda inputs, matrix: sample(inputs[key], key, matrix))

    def joint(inputs, matrix):
        return {key: sample(inputs[key], key, matrix) for key in keys}

    @jax.jit
    def crop(result):
        return jax.tree_util.tree_map(lambda value: value[window], result)

    def warp_then_crop(kernel):
        # Separate dispatch preserves the full output, as in the current loader.
        return lambda inputs, matrix: crop(kernel(inputs, matrix))

    full = _kernels(affine, keys)
    cropped = {name: warp_then_crop(full[name]) for name in (*spatial_keys.values(), "joint")}
    direct = {name: one(key) for key, name in spatial_keys.items()}
    direct["joint"] = jax.jit(joint)
    return cropped, direct


def _verify_center(cropped: dict, direct: dict, inputs: dict, matrix) -> dict:
    expected, actual = cropped["joint"](inputs, matrix), direct["joint"](inputs, matrix)
    errors = {}
    for key in expected:
        reference, output = np.asarray(expected[key]), np.asarray(actual[key])
        if key == "image":
            np.testing.assert_allclose(output, reference, rtol=2e-5, atol=2e-5)
        else:
            np.testing.assert_array_equal(output, reference)
        errors[key] = float(np.max(np.abs(output - reference)))
    for name, kernel in direct.items():
        if name == "joint":
            continue
        reference, output = np.asarray(cropped[name](inputs, matrix)), np.asarray(
            kernel(inputs, matrix)
        )
        if name == "image_trilinear":
            np.testing.assert_allclose(output, reference, rtol=2e-5, atol=2e-5)
        else:
            np.testing.assert_array_equal(output, reference)
    return {"matches_warp_then_crop": True, "max_absolute_errors": errors}


def _verify(kernels: dict, inputs: dict, matrix, label_ids: tuple[int, ...]) -> dict:
    joint = kernels["joint"](inputs, matrix)
    label = np.asarray(joint["label"])
    nearest = np.asarray(kernels["categorical_nearest_control"](inputs, matrix))
    if not np.isin(label, label_ids).all() or not np.isin(nearest, label_ids).all():
        raise RuntimeError("An affine warp produced an undeclared label ID.")
    np.testing.assert_array_equal(label, kernels["categorical_vote"](inputs, matrix))
    image = np.asarray(joint["image"])
    np.testing.assert_allclose(
        image, kernels["image_trilinear"](inputs, matrix), rtol=2e-5, atol=2e-5
    )
    if "normalization_mask" in joint:
        np.testing.assert_array_equal(
            joint["normalization_mask"], kernels["normalization_mask_nearest"](inputs, matrix)
        )
    return {
        "joint_matches_isolated": True,
        "declared_label_ids": list(label_ids),
        "observed_patch_label_ids": np.unique(np.asarray(inputs["label"])).astype(int).tolist(),
        "nearest_disagreement_voxels": int(np.count_nonzero(label != nearest)),
        "warped_voxels": label.size,
    }


def _profile(kernels: dict, inputs: dict, matrix, workers: list[int], repeats: int) -> dict:
    import jax

    report = {}
    for name, kernel in kernels.items():
        start = perf_counter()
        jax.block_until_ready(kernel(inputs, matrix))
        result = {"first_call_seconds": perf_counter() - start, "warm": {}}

        # Each worker runs one isolated kernel on the same ready arrays.
        def call(_):
            jax.block_until_ready(kernel(inputs, matrix))

        for count in workers:
            samples = []
            with ThreadPoolExecutor(max_workers=count) as pool:
                for _ in range(repeats):
                    start = perf_counter()
                    if count == 1:
                        call(None)
                    else:
                        for _ in pool.map(call, range(count)):
                            pass
                    samples.append(perf_counter() - start)
            result["warm"][str(count)] = {
                "group_seconds": samples,
                "median_group_seconds": median(samples),
                "warps_per_second": count / median(samples),
            }
        report[name] = result
    return report


def main() -> None:
    """Profile a forced rotation-plus-scale warp without changing training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--indices", nargs="+", type=int, default=[0, 6, 20])
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--patch-size", nargs=3, type=int, default=[128, 128, 128])
    parser.add_argument("--center-output", action="store_true")
    args = parser.parse_args()
    if (
        args.cases < 4
        or args.repeats < 1
        or min(args.indices) < 0
        or min(args.workers) < 1
        or min(args.patch_size) < 1
        or len(args.indices) != len(set(args.indices))
        or len(args.workers) != len(set(args.workers))
    ):
        parser.error("Use at least four cases, unique nonnegative indices and positive counts.")

    import jax
    import keras

    from medicai.trainers.nnunet import CrossValidationConfig
    from medicai.trainers.nnunet import pipeline as pipeline_module

    if keras.config.backend() != "jax" or jax.default_backend() != "cpu":
        parser.error("Run with KERAS_BACKEND=jax and JAX_PLATFORMS=cpu.")
    args.seed, args.batch_size = 19, 2
    keras.utils.set_random_seed(args.seed)
    keras.mixed_precision.set_global_policy("mixed_float16")
    cases = _find_cases(args.dataset_root.resolve(), args.cases)
    splits = _folds(list(cases))
    args.work_dir.mkdir(parents=True)
    report = {"backend": f"jax-cpu {jax.__version__}", "fold": 1, "seed": args.seed, "patches": []}
    pipeline, config = _prepare_medicai(args, args.work_dir, cases, report)
    with patch.object(pipeline_module, "build_pygrain_dataset", lambda dataset, **_: dataset):
        dataset = pipeline.dataset(
            fold=1, cross_validation=CrossValidationConfig(splits=splits), seed=args.seed
        )
    augmentor = dataset.augmentor
    # The default isotropic chain mixes skip, rotate, scale, and combined choices.
    # Force only the combined branch, using the production matrix generator.
    (choice,) = augmentor.transform.transforms
    affine = choice.transforms[-1]
    if len(choice.transforms) != 3 or not any(
        low != high for low, high in affine.rotation_ranges.values()
    ):
        raise RuntimeError("Expected the production rotation-plus-scale branch.")
    keys = tuple(affine.keys)
    label_ids = affine._categorical_ids["label"]
    if args.center_output:
        cropped, direct = _center_kernels(
            affine, keys, tuple(augmentor.initial_patch_size), tuple(config.patch_size)
        )
        report.update(
            output_window_prototype=True,
            full_grid_voxels=int(np.prod(augmentor.initial_patch_size)),
            center_grid_voxels=int(np.prod(config.patch_size)),
        )
    else:
        kernels = _kernels(affine, keys)
    report.update(
        initial_patch_size=list(augmentor.initial_patch_size),
        keys=keys,
        branch="rotation_plus_scale",
        batch_slot=1,
        repeats=args.repeats,
        training_cases=splits[1]["train"],
    )
    for index in args.indices:
        captured = _capture_patch(dataset, index, args.seed, slot=1)
        if set(captured) != set(keys):
            raise RuntimeError("The capture and production affine have different keys.")
        with keras.device("cpu"), augmentor._patch_random_state((args.seed, index, 1)):
            inputs = {
                key: jax.device_put(
                    value.astype(np.float32, copy=False)[..., None] if key != "image" else value
                )
                for key, value in captured.items()
            }
            _, matrix, _ = affine._matrices(tuple(captured["label"].shape), 1)
        jax.block_until_ready((inputs, matrix))
        if tuple(config.patch_size) != tuple(args.patch_size):
            raise RuntimeError("The planner did not use the requested final patch size.")
        if args.center_output:
            timings = {
                "warp_then_crop": _profile(cropped, inputs, matrix, args.workers, args.repeats),
                "center_only": _profile(direct, inputs, matrix, args.workers, args.repeats),
            }
            correctness = _verify_center(cropped, direct, inputs, matrix)
        else:
            timings = _profile(kernels, inputs, matrix, args.workers, args.repeats)
            correctness = _verify(kernels, inputs, matrix, label_ids)
        row = {
            "batch_index": index,
            "matrix": np.asarray(matrix)[0].tolist(),
            "timings": timings,
            "correctness": correctness,
        }
        report["patches"].append(row)
        _write_json(args.report, report)
        print(f"Profiled sampler batch {index}: {correctness}", flush=True)
        del captured, inputs


if __name__ == "__main__":
    main()
