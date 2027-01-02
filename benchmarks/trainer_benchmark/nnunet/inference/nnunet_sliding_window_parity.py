"""Compare upstream and MedicAI 3D sliding windows using one frozen patch network."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_postprocessing_parity import _write_json


class TorchPatchAdapter:
    """Present an upstream Torch network as a raw channel-last logit head."""

    def __init__(self, network: Any, device: Any) -> None:
        self.network = network
        self.device = device

    def predict_logits(self, image: Any) -> Any:
        """Run one batch of NDHWC tiles and return NDHWC float32 logits."""
        import torch

        with torch.inference_mode():
            patch_input = torch.as_tensor(image, device=self.device).movedim(-1, 1).contiguous()
            return self.network(patch_input).movedim(1, -1).float()


def errors(reference: np.ndarray, candidate: np.ndarray, atol: float) -> dict:
    """Summarize absolute logit error without applying activation or decoding."""
    if reference.shape != candidate.shape:
        raise ValueError(f"Stitched shapes differ: {reference.shape} and {candidate.shape}.")
    delta = np.abs(np.subtract(reference, candidate, dtype=np.float32))
    if not np.isfinite(delta).all():
        raise ValueError("Stitched logits must be finite.")
    worst = np.unravel_index(delta.argmax(), delta.shape)
    return {
        "dtype": str(reference.dtype),
        "max_absolute_error": float(delta[worst]),
        "mean_absolute_error": float(delta.mean()),
        "scores_outside_tolerance": int(np.count_nonzero(delta > atol)),
        "worst_score_cdhw": [int(index) for index in worst],
    }


def compare_sliding_window(predictor: Any, image: np.ndarray, *, atol: float = 1e-5) -> dict:
    """Compare upstream's native and precision-matched stitching against MedicAI."""
    import keras
    import torch
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian

    from medicai.trainers.nnunet.inference import predictor as inference

    if keras.config.backend() != "torch":
        raise ValueError("The shared Torch patch adapter requires KERAS_BACKEND=torch.")
    patch_size = tuple(predictor.configuration_manager.patch_size)
    if (
        image.ndim != 4
        or len(patch_size) != 3
        or predictor.use_mirroring
        or not predictor.use_gaussian
    ):
        raise ValueError("Use a CDHW image with a 3D predictor, Gaussian weights and no mirroring.")

    source = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
    predictor.network.to(predictor.device).float().eval()
    padded, unpad = pad_nd_image(source, patch_size, "constant", {"value": 0}, True)
    windows = predictor._internal_get_sliding_window_slicers(tuple(padded.shape[1:]))
    patch_starts = [tuple(axis.start for axis in window[1:]) for window in windows]
    padding = [
        [int(axis.start), int(size - axis.stop)]
        for axis, size in zip(unpad[1:], padded.shape[1:], strict=True)
    ]
    gaussian = compute_gaussian(patch_size, dtype=torch.float32, device=torch.device("cpu"))
    channels = predictor.label_manager.num_segmentation_heads
    output_crop = (slice(None), *unpad[1:])

    # Keep upstream's windows, padding, and Gaussian. Match MedicAI's arithmetic
    # separately from upstream's default float16 accumulators and CUDA autocast.
    reference = torch.zeros((channels, *padded.shape[1:]), dtype=torch.float32)
    weight_sum = torch.zeros(padded.shape[1:], dtype=torch.float32)
    with torch.inference_mode():
        for window in windows:
            inputs = padded[window][None].contiguous().to(predictor.device)
            prediction = predictor.network(inputs)[0].float().cpu()
            reference[window] += prediction * gaussian
            weight_sum[window[1:]] += gaussian
        reference.div_(weight_sum)

    observed = {}
    predict_patches = inference.predict_patches

    def record_windows(padded_inputs, info, model, sw_batch_size):
        observed["same_padding"] = info["pad_size"][1:-1] == padding and np.array_equal(
            np.moveaxis(padded_inputs[0], -1, 0), padded.numpy()
        )
        observed["same_tile_starts"] = [
            tuple(axis.start for axis in window) for window in info["slices"]
        ] == patch_starts
        observed["same_gaussian_weights"] = np.array_equal(
            info["importance_map"].reshape(patch_size), gaussian.numpy()
        )
        return predict_patches(padded_inputs, info, model, sw_batch_size)

    with patch.object(inference, "predict_patches", record_windows):
        candidate = inference.predict_volume(
            TorchPatchAdapter(predictor.network, predictor.device),
            np.moveaxis(source.numpy(), 0, -1),
            SimpleNamespace(patch_size=patch_size, spatial_dims=3, n_classes=channels),
            overlap=1 - predictor.tile_step_size,
            mode="gaussian",
            padding_mode="constant",
            cval=0,
            score_space="logits",
            window_policy="nnunet",
        )
    values = np.moveaxis(candidate.values, -1, 0)
    matched = errors(reference[output_crop].numpy(), values, atol)
    native = predictor.predict_sliding_window_return_logits(source).cpu().numpy()
    return {
        "patch_size": patch_size,
        "padded_shape": list(padded.shape[1:]),
        "padding": padding,
        "tile_starts": [sorted({start[axis] for start in patch_starts}) for axis in range(3)],
        "tiles": len(windows),
        "score_shape_cdhw": values.shape,
        "window_policy": candidate.window_policy,
        "mirroring": False,
        **observed,
        "float32_reference": matched,
        "upstream_native": errors(native, values, atol),
        "atol": atol,
        "matches": all(observed.values()) and matched["scores_outside_tolerance"] == 0,
    }


def load_frozen_case(artifacts: Path, dataset_root: Path, device: str) -> tuple[Any, Any, dict]:
    """Restore a trusted upstream fold and preprocess its reserved BraTS case once."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    from medicai.trainers.nnunet.preprocessing import hash_source_file

    run = json.loads((artifacts / "run.json").read_text(encoding="utf-8"))
    case = run["postprocessing_replay_case"]
    if case not in run["split"]["val"] or case in run["split"]["train"]:
        raise ValueError("Sliding-window replay requires the reserved out-of-fold case.")
    checkpoint = artifacts / run["checkpoint"]["file"]
    if hash_source_file(checkpoint) != run["checkpoint"]["sha256"]:
        raise ValueError("The upstream checkpoint does not match the recorded hash.")
    (case_dir,) = [path for path in dataset_root.rglob(case) if path.is_dir()]
    predictor = nnUNetPredictor(
        device=torch.device(device),
        use_mirroring=False,
        perform_everything_on_device=device == "cuda",
        allow_tqdm=False,
    )
    with TemporaryDirectory(prefix="nnunet-shared-fold-") as directory:
        model_dir = Path(directory)
        fold_dir = model_dir / f"fold_{run['fold']}"
        fold_dir.mkdir()
        for name in ("plans.json", "dataset.json"):
            copy2(artifacts / name, model_dir / name)
        copy2(checkpoint, fold_dir / checkpoint.name)
        predictor.initialize_from_trained_model_folder(
            str(model_dir), (run["fold"],), checkpoint_name=checkpoint.name
        )
    if list(predictor.configuration_manager.patch_size) != run["effective_geometry"]["patch_size"]:
        raise ValueError("The checkpoint plan does not match the captured patch geometry.")
    modalities = predictor.dataset_json["channel_names"]
    files = []
    for index in range(len(modalities)):
        stem = f"{case}_{modalities[str(index)]}"
        (modality,) = [path for path in case_dir.glob(f"{stem}.nii*") if path.is_file()]
        files.append(str(modality))
    image, _, _ = predictor.configuration_manager.preprocessor_class().run_case(
        files,
        None,
        predictor.plans_manager,
        predictor.configuration_manager,
        predictor.dataset_json,
    )
    provenance = {
        "upstream_version": version("nnunetv2"),
        "case_id": case,
        "fold": run["fold"],
        "device": device,
        "checkpoint_sha256": run["checkpoint"]["sha256"],
        "preprocessed_shape_cdhw": image.shape,
        "preprocessed_sha256": hashlib.sha256(np.ascontiguousarray(image)).hexdigest(),
    }
    return predictor, image, provenance


def run_frozen_case(artifacts: Path, dataset_root: Path, output: Path, device: str) -> dict:
    """Compare both stitchers on the replayed fold and write the audit report."""
    predictor, image, provenance = load_frozen_case(artifacts, dataset_root, device)
    report = {**provenance, **compare_sliding_window(predictor, image)}
    _write_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run_frozen_case(args.artifacts, args.dataset_root, args.output, args.device)
    print(f"Wrote {args.output}")
    if not report["matches"]:
        raise SystemExit("Sliding-window parity mismatch; inspect the saved report.")


if __name__ == "__main__":
    main()
