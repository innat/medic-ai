"""Compare the private Keras cubic spline prototype with scikit-image."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import keras
import nibabel as nib
import numpy as np
from keras import ops
from skimage import __version__ as skimage_version
from skimage.transform import resize

from medicai.utils.image import _resize_cubic_spline


def _read_volume(path: Path) -> np.ndarray:
    voxels = nib.load(path).get_fdata(dtype=np.float32)
    if voxels.ndim == 3:
        voxels = voxels[..., None]
    if voxels.ndim != 4 or not np.isfinite(voxels).all():
        raise ValueError("Expected a finite 3D NIfTI volume, optionally with trailing modalities.")
    voxels = voxels.transpose(2, 1, 0, 3)
    mean = voxels.mean(axis=(0, 1, 2), keepdims=True)
    std = voxels.std(axis=(0, 1, 2), keepdims=True)
    return (voxels - mean) / np.maximum(std, 1e-8)


def _compare(batch: np.ndarray, shape: tuple[int, ...], device: str) -> dict:
    with keras.device("gpu:0" if device == "gpu" else "cpu"):
        tensor = ops.convert_to_tensor(batch)
        warmup = _resize_cubic_spline(tensor, shape)
        actual_device = str(warmup.device)
        if device == "gpu" and not any(name in actual_device.lower() for name in ("cuda", "gpu")):
            raise RuntimeError(f"Expected a GPU tensor, got {actual_device}.")
        ops.convert_to_numpy(warmup)  # Complete device work before the timed pass.
        del warmup
        started = perf_counter()
        actual = ops.convert_to_numpy(_resize_cubic_spline(tensor, shape))
        keras_seconds = perf_counter() - started

    # Upstream clips each plane or volumetric modality to its intensity range.
    spatial_axes = tuple(range(1, batch.ndim - 1))
    actual = np.clip(
        actual,
        batch.min(axis=spatial_axes, keepdims=True),
        batch.max(axis=spatial_axes, keepdims=True),
    )
    started = perf_counter()
    expected = np.stack(
        [
            np.stack(
                [
                    resize(
                        sample[..., channel],
                        shape,
                        order=3,
                        mode="edge",
                        anti_aliasing=False,
                        preserve_range=True,
                    )
                    for channel in range(sample.shape[-1])
                ],
                axis=-1,
            )
            for sample in batch
        ]
    )
    reference_seconds = perf_counter() - started
    np.testing.assert_allclose(actual, expected, atol=8e-6, rtol=6e-6)
    difference = actual - expected
    return {
        "input_shape": batch.shape,
        "output_shape": actual.shape,
        "device": actual_device,
        "max_abs_error": float(np.max(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "keras_warm_seconds_including_readback": keras_seconds,
        "scikit_image_cpu_seconds": reference_seconds,
    }


def main() -> None:
    """Check each slice and the whole volume against order-3 spline resize."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--target-shape", nargs=3, type=int, required=True, metavar=("D", "H", "W"))
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = _read_volume(args.image)
    target = tuple(args.target_shape)
    report = {
        "backend": keras.config.backend(),
        "scikit_image_version": skimage_version,
        "image": args.image.name,
        "in_plane": _compare(data, target[1:], args.device),
        "volume": _compare(data[None], target, args.device),
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
