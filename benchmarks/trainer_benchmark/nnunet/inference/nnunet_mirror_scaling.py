"""Compare native mirror scaling on one frozen BraTS window grid."""

import argparse
import json
from collections.abc import Callable
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import keras
import numpy as np
from keras import ops

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_keras_stitching import prepare_windows
from benchmarks.trainer_benchmark.nnunet.inference.nnunet_sliding_window_parity import (
    load_frozen_case,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _CONFIG,
    _MODALITIES,
    _profile_fit,
    _write_json,
)
from medicai.trainers.nnunet import DatasetManifest, nnUNetPipeline
from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor
from medicai.trainers.nnunet.inference.tta import TTAConfig
from medicai.trainers.nnunet.preprocessing import hash_source_file
from medicai.trainers.nnunet.utils.config import nnUNetPlan
from medicai.utils.inference import merge_patches

PATCH = (128, 128, 128)
MIRROR_AXES = (0, 1, 2)
MODES = ("no_tta", "mirror")
CASE = "BraTS20_Training_009"


def report_grid(image: np.ndarray, patch_size: tuple[int, ...]) -> tuple:
    """Return the production padded volume, tiles, and a portable geometry record."""
    padded, info = prepare_windows(
        image, patch_size, overlap=0.5, mode="gaussian", padding_mode="constant", cval=0.0
    )
    grid = {
        "padded_shape": list(info["padded_image_size"]),
        "patch_size": list(patch_size),
        "starts": [[axis.start for axis in window] for window in info["slices"]],
    }
    return padded, info, grid


def paired_windows(
    run: Callable[[str], tuple[np.ndarray, dict]],
    repeats: int,
    device: str,
    *,
    track_device_memory: bool = False,
) -> dict:
    """Warm each policy, alternate timing order, and check repeat score parity."""
    reference = {}
    first = {}
    max_error = dict.fromkeys(MODES, 0.0)
    rows = {mode: [] for mode in MODES}

    def measure(mode):
        started = perf_counter()
        values, metrics = run(mode)
        return values, {"wall_s": perf_counter() - started, **metrics}

    for mode in MODES:
        reference[mode], first[mode] = measure(mode)
        if not np.isfinite(reference[mode]).all():
            raise ValueError(f"Nonfinite warmup scores for {mode}.")

    memory = {}
    post_volume = []
    monitor = _profile_fit(memory, monitor_host=True) if device == "cuda" else nullcontext()
    with monitor:
        if track_device_memory and device == "cuda":
            import pynvml

            # The surrounding monitor owns NVML initialization and shutdown.
            device_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        for index in range(repeats):
            for mode in MODES if index % 2 == 0 else reversed(MODES):
                scores, metrics = measure(mode)
                rows[mode].append(metrics)
                if track_device_memory and device == "cuda":
                    post_volume.append(
                        {
                            "pair": index,
                            "mode": mode,
                            "device_used_bytes": pynvml.nvmlDeviceGetMemoryInfo(device_handle).used,
                        }
                    )
                expected = reference[mode]
                if scores.shape != expected.shape or not np.isfinite(scores).all():
                    raise ValueError(f"Unexpected warm scores for {mode}.")
                if not np.array_equal(scores, expected):
                    error = np.max(np.abs(scores.astype(np.float32) - expected.astype(np.float32)))
                    max_error[mode] = max(max_error[mode], float(error))
    return {
        "first": first,
        "warm": rows,
        "median_warm": {
            mode: {key: median(row[key] for row in samples) for key in samples[0]}
            for mode, samples in rows.items()
        },
        "paired_mirror_over_no_tta": median(
            mirror["wall_s"] / plain["wall_s"]
            for plain, mirror in zip(rows["no_tta"], rows["mirror"], strict=True)
        ),
        "max_warm_score_error": max_error,
        "volume_score_dtype": {mode: str(values.dtype) for mode, values in reference.items()},
        "warm_session_memory": memory,
        "post_volume_device_memory": post_volume,
    }


def prepare_upstream_volume(args: argparse.Namespace) -> tuple:
    """Check the frozen case and stage the exact image shared by both engines."""
    predictor, image, provenance = load_frozen_case(args.artifacts, args.dataset_root, args.device)
    if provenance["case_id"] != CASE or tuple(predictor.configuration_manager.patch_size) != PATCH:
        raise ValueError("Expected the frozen BraTS case and its 128-cubed upstream patch.")
    modality_order = tuple(predictor.dataset_json["channel_names"][str(i)] for i in range(4))
    if modality_order != _MODALITIES or tuple(predictor.allowed_mirroring_axes) != MIRROR_AXES:
        raise ValueError("Unexpected upstream input order or checkpoint mirror axes.")
    architecture = predictor.configuration_manager.configuration["architecture"]
    image = np.ascontiguousarray(np.moveaxis(image, 0, -1), dtype=np.float32)
    _, _, grid = report_grid(image, PATCH)
    starts = [
        [axis.start for axis in slicer[1:]]
        for slicer in predictor._internal_get_sliding_window_slicers(grid["padded_shape"])
    ]
    if grid["starts"] != starts or len(starts) != 8 or predictor.tile_step_size != 0.5:
        raise ValueError("Upstream and MedicAI must use the same eight-tile window grid.")

    # Stage the preprocessed volume once for both engines. The upstream predictor
    # still owns autocast, window movement/accumulation, and view execution.
    args.shared.mkdir(parents=True, exist_ok=True)
    np.save(args.shared / "image.npy", image, allow_pickle=False)
    shared = {
        "case_id": CASE,
        "sha256": sha256(image).hexdigest(),
        "modalities": list(modality_order),
        "grid": grid,
        "mirror_axes": list(MIRROR_AXES),
        "upstream_architecture": architecture,
        "upstream_checkpoint_sha256": provenance["checkpoint_sha256"],
    }
    _write_json(args.shared / "protocol.json", shared)
    with keras.device("cpu"):
        source = ops.convert_to_tensor(np.ascontiguousarray(np.moveaxis(image, -1, 0)))
    return predictor, source, starts, {**shared, **provenance}


def upstream_arm(args: argparse.Namespace) -> dict:
    """Run official CUDA autocast, window assembly, and zero/eight-view prediction."""
    predictor, source, starts, protocol = prepare_upstream_volume(args)

    def predict(mode):
        predictor.use_mirroring = mode == "mirror"
        return ops.convert_to_numpy(predictor.predict_sliding_window_return_logits(source)), {}

    timings = paired_windows(
        predict, args.repeats, args.device, track_device_memory=getattr(args, "track_memory", False)
    )
    if getattr(args, "skip_trace", False):
        return {**protocol, **timings}

    # A separate instrumented pass validates the forward count and measures
    # time through a one-score read. Do not use its wall time as the baseline.
    def trace(mode):
        per_tile, counts, dtypes = [], [], set()
        raw_predict = predictor._internal_maybe_mirror_and_predict

        def count_forward(_module, _input, scores):
            counts[-1] += 1
            dtypes.add(keras.backend.standardize_dtype(scores.dtype))

        def trace_tile(tile):
            counts.append(0)
            started = perf_counter()
            result = raw_predict(tile)
            rank = len(result.shape)
            ops.convert_to_numpy(ops.slice(result, (0,) * rank, (1,) * rank))
            per_tile.append(perf_counter() - started)
            return result

        handle = predictor.network.register_forward_hook(count_forward)
        try:
            with patch.object(predictor, "_internal_maybe_mirror_and_predict", trace_tile):
                traced, _ = predict(mode)
        finally:
            handle.remove()
        views = 8 if mode == "mirror" else 1
        if counts != [views] * len(starts) or not np.isfinite(traced).all():
            raise ValueError(f"Invalid upstream tile/view trace for {mode}: {counts}.")
        if args.device == "cuda" and dtypes != {"float16"}:
            raise ValueError(f"Expected native CUDA float16 tile scores, got {dtypes}.")
        return {
            "seconds": per_tile,
            "total_s": sum(per_tile),
            "forward_counts": counts,
            "forward_dtype": sorted(dtypes),
        }

    traces = {}
    for mode in MODES:
        trace(mode)  # Warm the scalar read and hook.
        samples = [trace(mode) for _ in range(args.repeats)]
        traces[mode] = {"samples": samples, "median_s": median(row["total_s"] for row in samples)}
    return {**protocol, **timings, "tile_ready_trace": traces}


def medicai_arm(args: argparse.Namespace) -> dict:
    """Measure the production predictor using the same volume and window grid."""
    shared = json.loads((args.shared / "protocol.json").read_text(encoding="utf-8"))
    image = np.load(args.shared / "image.npy", allow_pickle=False)
    if sha256(image).hexdigest() != shared["sha256"]:
        raise ValueError("Shared BraTS input changed between arms.")
    fixture = json.loads((args.work / "fixture.json").read_text(encoding="utf-8"))
    if CASE not in fixture["evaluation"] or list(PATCH) != fixture["patch_size"]:
        raise ValueError("Expected the trained MedicAI folds for the shared BraTS case.")
    pipeline = nnUNetPipeline(args.work)
    pipeline.set_configuration(_CONFIG)
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    if list(manifest.task.channel_names) != shared["modalities"]:
        raise ValueError("MedicAI checkpoint modalities differ from the shared input order.")
    network = nnUNetPlan.from_json(pipeline.plan_path).get_configuration(_CONFIG)
    (weights,) = pipeline.output_path.rglob("fold_0/final_model.weights.h5")
    expected = next(item["sha256"] for item in fixture["folds"] if item["fold"] == 0)
    if hash_source_file(weights) != expected or tuple(network.patch_size) != PATCH:
        raise ValueError("MedicAI checkpoint or patch geometry changed.")
    if network.n_modalities != len(_MODALITIES) or network.n_classes != 3:
        raise ValueError("Expected four image modalities and three region outputs.")
    padded, info, grid = report_grid(image, PATCH)
    if grid != shared["grid"]:
        raise ValueError("MedicAI window grid differs from upstream's.")
    model, _, provenance = pipeline._load_fold_model(0, "final")
    tta = TTAConfig.resolve(("mirror",), network, provenance)
    if tta.mirror_axes != MIRROR_AXES or len(tta.views) != 8:
        raise ValueError("Expected all eight checkpoint mirror views for MedicAI.")
    heads = {
        mode: FinalOutputPredictor(
            model, tta=tta if mode == "mirror" else TTAConfig.resolve((), network, provenance)
        )
        for mode in MODES
    }
    tiles = tuple(
        np.ascontiguousarray(padded[(slice(None), *window, slice(None))])
        for window in info["slices"]
    )

    def predict(mode):
        # `predict` uses compiled batch dispatch when supported and the native
        # eager Keras ops path otherwise; both return full tile scores to NumPy.
        calls = []

        def patches():
            for tile, window in zip(tiles, info["slices"], strict=True):
                started = perf_counter()
                scores = heads[mode].predict(tile)
                calls.append(perf_counter() - started)
                yield scores, [window], info["importance_map"]

        values = merge_patches(patches(), info, num_classes=network.n_classes)
        return values, {"tile_calls_including_readback_s": sum(calls)}

    return {
        **shared,
        **paired_windows(
            predict,
            args.repeats,
            args.device,
            track_device_memory=getattr(args, "track_memory", False),
        ),
        "checkpoint_sha256": expected,
        "policy": keras.mixed_precision.global_policy().name,
        "compiled_predictor": heads["mirror"].compiled,
        "network": network.to_dict(),
        "model_parameters": model.count_params(),
        "topology_fields_match": {
            key: shared["upstream_architecture"]["arch_kwargs"][key] == value
            for key, value in {
                "strides": [[1, 1, 1], *map(list, network.pool_op_kernel_sizes)],
                "kernel_sizes": list(map(list, network.conv_kernel_sizes)),
                "features_per_stage": [
                    min(network.base_filters * 2**stage, network.max_filters)
                    for stage in range(network.n_pooling + 1)
                ],
            }.items()
        },
    }


def main() -> None:
    """Run one isolated backend against shared geometry and production TTA policies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("upstream", "medicai"))
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--track-memory", action="store_true")
    parser.add_argument(
        "--skip-trace", action="store_true", help="Time only uninstrumented windows."
    )
    args = parser.parse_args()
    gpu = args.device == "cuda"
    backend = keras.config.backend()
    if args.repeats < 1 or (gpu and not keras.distribution.list_devices("gpu")):
        parser.error("The benchmark needs positive repeats and an active requested device.")
    if args.arm == "upstream":
        if backend != "torch" or not args.artifacts or not args.dataset_root:
            parser.error(
                "The upstream reference needs Keras Torch and the upstream artifacts/data."
            )
        report = upstream_arm(args)
    else:
        if args.work is None:
            parser.error("A prepared MedicAI checkpoint directory is required.")
        keras.mixed_precision.set_global_policy("mixed_float16" if gpu else "float32")
        with keras.device("gpu:0" if gpu else "cpu"):
            report = medicai_arm(args)
    _write_json(
        args.output,
        {
            "arm": args.arm,
            "keras": keras.__version__,
            "backend": backend,
            "runtime_version": version(backend),
            **report,
        },
    )


if __name__ == "__main__":
    main()
