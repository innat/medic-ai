"""Profile the current nnU-Net augmentation kernels on keyed BraTS crops."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_spatial_warp import (
    _capture_patch,
    _kernels,
    _profile,
    center_window,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _find_cases,
    _folds,
    _prepare_medicai,
    _write_json,
)

# Span the v118 asynchronous slow fetches rather than choosing a convenient image.
_SLOW_INDICES = (36, 50, 64, 70, 81, 89, 104, 127)


def _keyed(augmentor, compose):
    import keras

    def run(inputs, key):
        with keras.device("cpu"), augmentor._patch_random_state(key):
            return compose(inputs).data

    return run


def _combined_affine(augmentor):
    if not augmentor._uses_center_output or augmentor.patch_transform is None:
        raise ValueError("Expected the live center-output and intensity recipe.")
    (choice,) = augmentor.transform.transforms
    affine = choice.transforms[-1]
    if len(choice.transforms) != 3 or affine._output_size != augmentor.patch_size:
        raise ValueError("Expected the combined rotation and scale center-output affine.")
    return affine


def _build_probes(augmentor) -> tuple:
    from medicai.transforms import Compose

    affine = _combined_affine(augmentor)
    warps = _kernels(affine, tuple(affine.keys))
    del warps["categorical_nearest_control"]
    names = [stage["transform"] for stage in augmentor.intensity_recipe["stages"]]
    names.extend(f"flip_axis_{axis}" for axis in augmentor.mirror_axes)
    stages = {
        name: _keyed(augmentor, Compose([transform], jit_compile=True))
        for name, transform in zip(names, augmentor.patch_transform.transforms, strict=True)
    }
    return affine, warps, stages


def _check_outputs(reference: dict, observed: dict) -> float:
    if reference.keys() != observed.keys():
        raise ValueError("The isolated replay changed augmentation keys.")
    for name in reference:
        value, expected = np.asarray(observed[name]), np.asarray(reference[name])
        if name == "image":
            np.testing.assert_allclose(value, expected, rtol=5e-5, atol=5e-5)
            if not np.isfinite(value).all():
                raise ValueError("The augmentation produced non-finite intensities.")
        else:
            np.testing.assert_array_equal(value, expected)
    return float(np.max(np.abs(np.asarray(observed["image"]) - np.asarray(reference["image"]))))


def _same_values(before: dict, after: dict) -> bool:
    return all(np.array_equal(before[key], after[key]) for key in before)


def _affine_inputs(augmentor, affine, captured: dict, key: tuple) -> tuple:
    import jax
    import keras

    if set(captured) != set(affine.keys):
        raise ValueError("The raw crop did not capture the live affine inputs.")
    inputs = {
        name: jax.device_put(
            (value if name == "image" else value[..., None]).astype(np.float32, copy=False)
        )
        for name, value in captured.items()
    }
    with keras.device("cpu"), augmentor._patch_random_state(key):
        _, matrix, _ = affine._matrices(captured["label"].shape, 1)
    return jax.block_until_ready((inputs, matrix))


def _profile_patch(augmentor, probes: tuple, captured: dict, key: tuple, workers, repeats) -> dict:
    import jax

    affine, warps, stages = probes
    inputs, matrix = _affine_inputs(augmentor, affine, captured, key)

    def measure(kernels, values, argument):
        return _profile(kernels, values, argument, workers, repeats, rate_key="calls_per_second")

    affine_times = measure(warps, inputs, matrix)
    joint = warps["joint"](inputs, matrix)
    isolated = {
        name: warps[kernel](inputs, matrix)
        for name, kernel in {
            "image": "image_trilinear",
            "label": "categorical_vote",
            "normalization_mask": "normalization_mask_nearest",
        }.items()
        if name in joint
    }
    warp_error = _check_outputs(joint, isolated)
    del joint, isolated

    spatial = _keyed(augmentor, augmentor.transform)
    patch_chain = _keyed(augmentor, augmentor.patch_transform)
    spatial_times = measure({"spatial_chain": spatial}, inputs, key)
    spatial_output = jax.block_until_ready(spatial(inputs, key))
    window = center_window(captured["label"].shape, augmentor.patch_size)
    spatial_changed = not _same_values(
        {name: value[window] for name, value in inputs.items()}, spatial_output
    )
    chain_times = measure({"intensity_and_flips": patch_chain}, spatial_output, key)
    reference = jax.block_until_ready(patch_chain(spatial_output, key))

    stage_timings = {}
    current = spatial_output
    for name, kernel in stages.items():
        timing = measure({name: kernel}, current, key)[name]
        result = jax.block_until_ready(kernel(current, key))
        stage_timings[name] = {"changed_values": not _same_values(current, result), **timing}
        current = result
    chain_error = _check_outputs(reference, current)
    return {
        "sampler_key": list(key),
        "spatial_changed_values": spatial_changed,
        "forced_combined_affine": affine_times,
        "live_chains": {**spatial_times, **chain_times},
        "isolated_intensity_and_flips": stage_timings,
        "max_image_errors": {"isolated_affine": warp_error, "split_patch_chain": chain_error},
    }


def main() -> None:
    """Profile real fold-one crops without model training or inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", default=_SLOW_INDICES)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--patch-size", type=int, nargs=3, default=[128, 128, 128])
    parser.add_argument(
        "--compare-vote",
        action="store_true",
        help="Compare the reference vote and a shared-neighbor prototype on the same crops.",
    )
    args = parser.parse_args()
    if (
        min(args.indices) < 0
        or min(*args.workers, *args.patch_size, args.repeats) < 1
        or len(set(args.indices)) != len(args.indices)
        or len(set(args.workers)) != len(args.workers)
    ):
        parser.error("Use distinct nonnegative batch indices and positive worker and shape counts.")

    import jax
    import keras

    from medicai.trainers.nnunet import CrossValidationConfig
    from medicai.trainers.nnunet import pipeline as pipeline_module

    if keras.config.backend() != "jax" or jax.default_backend() != "cpu":
        parser.error("Run with KERAS_BACKEND=jax and JAX_PLATFORMS=cpu.")
    args.seed, args.batch_size = 19, 2
    keras.utils.set_random_seed(args.seed)
    keras.mixed_precision.set_global_policy("mixed_float16")
    cases = _find_cases(args.dataset_root.resolve(), 12)
    splits = _folds(list(cases))
    args.work_dir.mkdir(parents=True)
    report = {
        "backend": f"jax-cpu {jax.__version__}",
        "fold": 1,
        "training_cases": splits[1]["train"],
        "workers": args.workers,
        "repeats": args.repeats,
        "patches": [],
    }
    pipeline, config = _prepare_medicai(args, args.work_dir, cases, report)
    if tuple(config.patch_size) != tuple(args.patch_size):
        raise ValueError("The planner did not use the requested output patch size.")
    with patch.object(pipeline_module, "build_pygrain_dataset", lambda dataset, **_: dataset):
        dataset = pipeline.dataset(
            fold=1, cross_validation=CrossValidationConfig(splits=splits), seed=args.seed
        )
    augmentor = dataset.augmentor
    report["initial_patch_size"] = augmentor.initial_patch_size
    report["normalization_mask_channels"] = augmentor.normalization_mask_channels
    if args.compare_vote:
        from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_categorical_vote import (
            profile_vote_kernels,
            vote_kernels,
        )

        affine = _combined_affine(augmentor)
        window = center_window(augmentor.initial_patch_size, augmentor.patch_size)
        votes = vote_kernels(affine, window)
        report["comparison"] = "shared_neighbor_vote"
        report["class_ids"] = affine._categorical_ids["label"]
        report["fill_id"] = affine.fill_value["label"]
    else:
        probes = _build_probes(augmentor)
    for offset, index in enumerate(args.indices):
        slot = offset % args.batch_size
        captured = _capture_patch(dataset, index, args.seed, slot)
        key = (args.seed, index, slot)
        if args.compare_vote:
            inputs, matrix = _affine_inputs(augmentor, affine, captured, key)
            result = profile_vote_kernels(
                votes, inputs, matrix, args.workers, args.repeats, reverse=bool(slot)
            )
            row = {"sampler_key": list(key), **result}
            del inputs, matrix
        else:
            row = _profile_patch(augmentor, probes, captured, key, args.workers, args.repeats)
        report["patches"].append(row)
        _write_json(args.report, report)
        print(f"Profiled augmentation for sampler key {key}", flush=True)
        del captured


if __name__ == "__main__":
    main()
