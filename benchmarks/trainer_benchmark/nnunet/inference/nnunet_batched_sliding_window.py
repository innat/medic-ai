"""Time CPU stitching with one or several windows per CUDA model call."""

import argparse
import json
import os
from collections.abc import Callable
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_sliding_window_parity import (
    errors,
    load_frozen_case,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _profile_fit,
    _write_json,
)

if TYPE_CHECKING:
    from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor

ARMS = ("baseline", "batch_1", "batch_2", "batch_4")


def timed_windows(
    predict: Callable[[], np.ndarray],
    repeats: int,
    device: str,
    memory_stats: Callable[[], dict[str, int] | None] | None = None,
) -> tuple[np.ndarray, dict]:
    """Time full-window inference including the transfer of output to NumPy."""

    def measure(count):
        profile = {}
        seconds = []
        monitor = _profile_fit(profile, monitor_host=True) if device == "cuda" else nullcontext()
        with monitor:
            if memory_stats is not None:
                profile["allocator_before"] = memory_stats()
            for _ in range(count):
                started = perf_counter()
                scores = predict()
                seconds.append(perf_counter() - started)
            if memory_stats is not None:
                profile["allocator_after"] = memory_stats()
        profile.pop("fit_seconds", None)
        return scores, seconds, profile

    cold_scores, (first,), cold = measure(1)
    del cold_scores
    scores, seconds, warm = measure(repeats)
    return scores, {
        "first_s": first,
        "warm_s": seconds,
        "median_warm_s": median(seconds),
        "cold_memory": cold,
        "warm_memory": warm,
    }


def trace_windows(predict) -> dict:
    """Verify the logit device and measure stages in an untimed diagnostic pass."""
    from keras import ops

    from medicai.trainers.nnunet.inference import sliding_window
    from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor

    stages = {"forward_and_input_staging_s": 0.0, "to_numpy_s": 0.0, "blend_s": 0.0}
    shapes, devices, parameter_devices = [], set(), set()
    blend = sliding_window.blend_window_batch
    predict_batch = FinalOutputPredictor.predict

    def traced_predict(self, batch, verbose=0):
        shapes.append(len(batch))
        if self.compiled:
            for variable in self.model.weights:
                parameter_devices.update(device.platform for device in variable.value.devices())
            started = perf_counter()
            values = predict_batch(self, batch, verbose=verbose)
            stages["forward_and_input_staging_s"] += perf_counter() - started
            return values
        started = perf_counter()
        scores = self.predict_tensor(batch)
        scores.block_until_ready()
        stages["forward_and_input_staging_s"] += perf_counter() - started
        devices.update(device.platform for device in scores.devices())
        started = perf_counter()
        values = ops.convert_to_numpy(scores)
        stages["to_numpy_s"] += perf_counter() - started
        return values

    def traced_blend(*args):
        started = perf_counter()
        blend(*args)
        stages["blend_s"] += perf_counter() - started

    with (
        patch.object(FinalOutputPredictor, "predict", traced_predict),
        patch.object(sliding_window, "blend_window_batch", traced_blend),
    ):
        started = perf_counter()
        predict()
        elapsed = perf_counter() - started
    other = elapsed - sum(stages.values())
    if stages["blend_s"] == 0:
        stages["blend_s"] = None  # The existing shared utility blends inside merge_patches().
    if parameter_devices:
        stages["predict_and_host_transfer_s"] = stages.pop("forward_and_input_staging_s")
        stages["to_numpy_s"] = None  # Keras returns the compiled prediction on the host.
    return {
        **stages,
        "elapsed_s": elapsed,
        "other_s": other,
        "logit_devices": sorted(devices),
        "parameter_devices": sorted(parameter_devices),
        "tile_batches": shapes,
    }


def save_window_fixture(predictor, image: np.ndarray, provenance: dict, work: Path) -> None:
    """Save the exact upstream preprocessed tensor and its planned network settings."""
    cfg = predictor.configuration_manager
    arch = cfg.network_arch_init_kwargs
    task = predictor.dataset_json
    heads = predictor.label_manager.num_segmentation_heads
    _write_json(
        work / "input.json",
        {
            **provenance,
            "patch_size": cfg.patch_size,
            "spacing": list(cfg.spacing),
            "mirror_axes": list(predictor.allowed_mirroring_axes or ()),
            "architecture": arch,
            "n_classes": heads,
            "regions_class_order": task["regions_class_order"],
        },
    )
    np.save(work / "input.npy", np.ascontiguousarray(np.moveaxis(image, 0, -1)))


def run_upstream(args: argparse.Namespace) -> dict:
    """Preprocess upstream once and save the exact tensor used by all arms."""
    import torch

    predictor, image, provenance = load_frozen_case(args.artifacts, args.dataset_root, args.device)
    predictor.network.to(predictor.device).eval()
    source = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
    save_window_fixture(predictor, image, provenance, args.work)

    def memory_stats():
        return {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_since_process_start_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_since_process_start_bytes": torch.cuda.max_memory_reserved(),
        }

    _, timing = timed_windows(
        lambda: predictor.predict_sliding_window_return_logits(source).cpu().numpy(),
        args.repeats,
        args.device,
        memory_stats if args.device == "cuda" else None,
    )
    return {"arm": "upstream", "torch": torch.__version__, "input": provenance, **timing}


def medicai_model(info: dict) -> tuple:
    """Build the planned width and strides without warming the timed tile shape."""
    import keras

    from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
    from medicai.trainers.nnunet.utils.config import NetworkConfig

    arch = info["architecture"]
    strides = arch["strides"][1:]
    filters = arch["features_per_stage"]
    if filters != [min(filters[0] * 2**i, max(filters)) for i in range(len(filters))]:
        raise ValueError("The frozen plan width schedule does not match MedicAI's plain U-Net.")
    network = NetworkConfig(
        patch_size=info["patch_size"],
        n_pooling=len(strides),
        base_filters=filters[0],
        max_filters=max(filters),
        pool_op_kernel_sizes=strides,
        conv_kernel_sizes=arch["kernel_sizes"],
        n_classes=info["n_classes"],
        n_modalities=info["preprocessed_shape_cdhw"][0],
        output_activation="sigmoid",
        deep_supervision=False,
    )
    keras.utils.set_random_seed(27)
    keras.mixed_precision.set_global_policy("mixed_float16")
    model = build_unet_from_config(network)
    shape = tuple(int(size) for size in np.prod(strides, axis=0))
    model.predict_logits(np.zeros((1, *shape, network.n_modalities), dtype=np.float32))
    return model, network


def region_mask(logits: np.ndarray, labels: list[int]) -> np.ndarray:
    """Decode overlapping region logits in the saved class order."""
    from scipy.special import expit

    mask = np.zeros(logits.shape[:-1], dtype=np.int32)
    for index, label in enumerate(labels):
        mask[expit(logits[..., index]) > 0.5] = label
    return mask


def audit_stitchers(
    predictor: "FinalOutputPredictor",
    baseline: Callable[[], np.ndarray],
    dedicated: Callable[[], np.ndarray],
) -> dict:
    """Replay identical tile logits, then compare live same-process tile outputs."""
    predict_batch = type(predictor).predict
    tiles = []

    def digest(batch):
        return sha256(np.ascontiguousarray(batch)).digest()

    def record(self, batch, verbose=0):
        logits = predict_batch(self, batch, verbose=verbose)
        tiles.append((digest(batch), logits))
        return logits

    with patch.object(type(predictor), "predict", record):
        reference = baseline()

    def compare(*, live):
        remaining = iter(tiles)
        max_tile_difference = 0.0

        def next_tile(self, batch, verbose=0):
            nonlocal max_tile_difference
            signature, logits = next(remaining)
            if digest(batch) != signature:
                raise RuntimeError("Stitchers presented different input tiles or tile order.")
            if not live:
                return logits
            result = predict_batch(self, batch, verbose=verbose)
            max_tile_difference = max(max_tile_difference, float(np.max(np.abs(result - logits))))
            return result

        with patch.object(type(predictor), "predict", next_tile):
            scores = dedicated()
        if next(remaining, None) is not None:
            raise RuntimeError("Dedicated stitcher skipped one or more input tiles.")
        return (
            errors(np.moveaxis(reference, -1, 0), np.moveaxis(scores, -1, 0), 1e-5),
            max_tile_difference,
        )

    replay, _ = compare(live=False)
    same_process, max_tile_difference = compare(live=True)
    return {
        "tiles": len(tiles),
        "same_input_tiles": True,
        "replayed_logits": replay,
        "same_process_logits": same_process,
        "same_process_max_tile_difference": max_tile_difference,
    }


def run_medicai(args: argparse.Namespace) -> dict:
    import jax
    import keras

    from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor, predict_volume
    from medicai.trainers.nnunet.inference.sliding_window import stitch_windows
    from medicai.trainers.nnunet.preprocessing import hash_source_file

    expected_device = "gpu" if args.device == "cuda" else "cpu"
    if keras.config.backend() != "jax" or jax.default_backend() != expected_device:
        raise ValueError(f"Use the JAX Keras backend with an active {expected_device} device.")
    info = json.loads((args.work / "input.json").read_text(encoding="utf-8"))
    model, network = medicai_model(info)
    checkpoint = args.work / "frozen.weights.h5"
    if args.arm == "seed":
        model.save_weights(checkpoint)
        return {"arm": "seed", "checkpoint_sha256": hash_source_file(checkpoint), "trained": False}
    model.load_weights(checkpoint)
    image = np.load(args.work / "input.npy", allow_pickle=False)
    overlap = 0.5
    tiles_per_call = 1 if args.arm == "baseline" else int(args.arm.split("_")[1])
    jit_compile = args.jit_compile
    predictor = FinalOutputPredictor(model, score_space="logits", jit_compile=jit_compile)

    def baseline():
        return predict_volume(
            predictor,
            image,
            network,
            overlap=overlap,
            mode="gaussian",
            padding_mode="constant",
            cval=0,
            window_policy="nnunet",
        ).values

    def dedicated():
        return stitch_windows(
            image,
            predictor,
            tuple(network.patch_size),
            n_classes=network.n_classes,
            overlap=overlap,
            tiles_per_call=tiles_per_call,
        )

    predict = baseline if args.arm == "baseline" else dedicated
    memory_stats = jax.devices()[0].memory_stats if args.device == "cuda" else None
    scores, timing = timed_windows(predict, args.repeats, args.device, memory_stats)
    diagnostic = trace_windows(predict)
    observed = diagnostic["parameter_devices"] if jit_compile else diagnostic["logit_devices"]
    if observed != [expected_device]:
        raise RuntimeError(f"Unexpected model execution devices: {observed}.")
    reference_path = args.work / ("baseline_jit.npy" if jit_compile else "baseline.npy")
    parity = None
    stitching_audit = None
    if args.arm == "baseline":
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite baseline logits.")
        np.save(reference_path, scores)
        reference_path = args.work / "baseline.npy"
    if args.arm != "baseline" or (jit_compile and reference_path.is_file()):
        reference = np.load(reference_path, allow_pickle=False)
        atol = 1e-5 if tiles_per_call == 1 else 1e-2
        parity = errors(np.moveaxis(reference, -1, 0), np.moveaxis(scores, -1, 0), atol)
        parity["absolute_tolerance"] = atol
        ids = info["regions_class_order"]
        parity["different_mask_voxels"] = int(
            np.count_nonzero(region_mask(reference, ids) != region_mask(scores, ids))
        )
        parity["mask_voxels"] = int(np.prod(scores.shape[:-1]))
        if args.arm == "batch_1":
            stitching_audit = audit_stitchers(predictor, baseline, dedicated)
    return {
        "arm": args.arm,
        "jax": jax.__version__,
        "keras": keras.__version__,
        "tiles_per_call": tiles_per_call,
        "input_sha256": info["preprocessed_sha256"],
        "checkpoint_sha256": hash_source_file(checkpoint),
        "trained": False,
        "precision": "mixed_float16",
        "jit_compile": predictor.jit_compile if predictor.compiled else False,
        "allocator": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR", "default"),
        "diagnostic": diagnostic,
        "parity": parity,
        "stitching_audit": stitching_audit,
        **timing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("upstream", "seed", *ARMS))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--jit-compile", action="store_true", help="Compile the Keras tile adapter."
    )
    args = parser.parse_args()
    if args.repeats < 1 or (args.arm == "upstream" and not (args.artifacts and args.dataset_root)):
        parser.error(
            "Use positive repeats and supply both artifact/data paths for the upstream arm."
        )
    args.work.mkdir(parents=True, exist_ok=True)
    report = run_upstream(args) if args.arm == "upstream" else run_medicai(args)
    _write_json(args.output, report)
    print(f"Wrote {args.output}")
    if (
        args.arm == "batch_1"
        and report["stitching_audit"]["replayed_logits"]["scores_outside_tolerance"]
    ):
        raise SystemExit("Dedicated one-tile stitching did not reproduce the replayed baseline.")


if __name__ == "__main__":
    main()
