"""Time CPU stitching with one or several windows per CUDA model call."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmarks.nnunet_paired_brats import _profile_fit, _write_json
from benchmarks.nnunet_sliding_window_parity import errors, load_frozen_case

ARMS = ("baseline", "batch_1", "batch_2", "batch_4")


def timed_windows(predict, repeats: int, device: str) -> tuple[np.ndarray, dict]:
    """Time full-window inference including the transfer of output to NumPy."""
    profile = {}
    seconds = []
    monitor = _profile_fit(profile, monitor_host=True) if device == "cuda" else nullcontext()
    with monitor:
        for _ in range(repeats + 1):
            started = perf_counter()
            scores = predict()
            seconds.append(perf_counter() - started)
    profile.pop("fit_seconds", None)
    return scores, {
        "first_s": seconds[0],
        "warm_s": seconds[1:],
        "median_warm_s": median(seconds[1:]),
        **profile,
    }


def trace_windows(predict) -> dict:
    """Verify the logit device and measure stages in an untimed diagnostic pass."""
    from keras import ops

    from medicai.trainers.nnunet import sliding_window
    from medicai.trainers.nnunet.inference import FinalOutputPredictor

    stages = {"forward_and_input_staging_s": 0.0, "to_numpy_s": 0.0, "blend_s": 0.0}
    shapes, devices = [], set()
    blend = sliding_window.blend_window_batch

    def traced_predict(self, batch, verbose=0):
        started = perf_counter()
        scores = self.predict_tensor(batch)
        scores.block_until_ready()
        stages["forward_and_input_staging_s"] += perf_counter() - started
        devices.update(device.platform for device in scores.devices())
        shapes.append(len(batch))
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
    return {
        **stages,
        "elapsed_s": elapsed,
        "other_s": other,
        "logit_devices": sorted(devices),
        "tile_batches": shapes,
    }


def run_upstream(args: argparse.Namespace) -> dict:
    """Preprocess upstream once and save the exact tensor used by all arms."""
    import torch

    predictor, image, provenance = load_frozen_case(args.artifacts, args.dataset_root, args.device)
    predictor.network.to(predictor.device).eval()
    source = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
    cfg = predictor.configuration_manager
    arch = cfg.network_arch_init_kwargs
    task = predictor.dataset_json
    heads = predictor.label_manager.num_segmentation_heads
    _write_json(
        args.work / "input.json",
        {
            **provenance,
            "patch_size": cfg.patch_size,
            "architecture": arch,
            "n_classes": heads,
            "regions_class_order": task["regions_class_order"],
        },
    )
    np.save(args.work / "input.npy", np.ascontiguousarray(np.moveaxis(image, 0, -1)))
    _, timing = timed_windows(
        lambda: predictor.predict_sliding_window_return_logits(source).cpu().numpy(),
        args.repeats,
        args.device,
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


def run_medicai(args: argparse.Namespace) -> dict:
    import jax
    import keras

    from medicai.trainers.nnunet.inference import FinalOutputPredictor, predict_volume
    from medicai.trainers.nnunet.preprocessing import hash_source_file
    from medicai.trainers.nnunet.sliding_window import stitch_windows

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

    def predict():
        if args.arm == "baseline":
            return predict_volume(
                model,
                image,
                network,
                overlap=overlap,
                mode="gaussian",
                padding_mode="constant",
                cval=0,
                score_space="logits",
                window_policy="nnunet",
            ).values
        return stitch_windows(
            image,
            FinalOutputPredictor(model, score_space="logits"),
            tuple(network.patch_size),
            n_classes=network.n_classes,
            overlap=overlap,
            tiles_per_call=tiles_per_call,
        )

    scores, timing = timed_windows(predict, args.repeats, args.device)
    diagnostic = trace_windows(predict)
    if diagnostic["logit_devices"] != [expected_device]:
        raise RuntimeError(f"Unexpected model output devices: {diagnostic['logit_devices']}.")
    reference_path = args.work / "baseline.npy"
    parity = None
    if args.arm == "baseline":
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite baseline logits.")
        np.save(reference_path, scores)
    else:
        reference = np.load(reference_path, allow_pickle=False)
        atol = 1e-5 if tiles_per_call == 1 else 1e-2
        parity = errors(np.moveaxis(reference, -1, 0), np.moveaxis(scores, -1, 0), atol)
        parity["absolute_tolerance"] = atol
        ids = info["regions_class_order"]
        parity["different_mask_voxels"] = int(
            np.count_nonzero(region_mask(reference, ids) != region_mask(scores, ids))
        )
        parity["mask_voxels"] = int(np.prod(scores.shape[:-1]))
    return {
        "arm": args.arm,
        "jax": jax.__version__,
        "keras": keras.__version__,
        "tiles_per_call": tiles_per_call,
        "input_sha256": info["preprocessed_sha256"],
        "checkpoint_sha256": hash_source_file(checkpoint),
        "trained": False,
        "precision": "mixed_float16",
        "diagnostic": diagnostic,
        "parity": parity,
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
    args = parser.parse_args()
    if args.repeats < 1 or (args.arm == "upstream" and not (args.artifacts and args.dataset_root)):
        parser.error(
            "Use positive repeats and supply both artifact/data paths for the upstream arm."
        )
    args.work.mkdir(parents=True, exist_ok=True)
    report = run_upstream(args) if args.arm == "upstream" else run_medicai(args)
    _write_json(args.output, report)
    print(f"Wrote {args.output}")
    if args.arm == "batch_1" and (
        report["parity"]["scores_outside_tolerance"] or report["parity"]["different_mask_voxels"]
    ):
        raise SystemExit("Dedicated one-tile path did not reproduce the baseline.")


if __name__ == "__main__":
    main()
