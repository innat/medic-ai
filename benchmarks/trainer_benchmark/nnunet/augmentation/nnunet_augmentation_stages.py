"""Time individual nnU-Net intensity stages on the same JAX CPU patch."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import keras
import numpy as np
from keras import ops

from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_cascade import (
    _CASE_IDS,
    _MODALITIES,
    _case_root,
    _volume,
)
from medicai.trainers.nnunet.preprocessing import (
    load_image_channels,
    normalize_and_resample_images,
)
from medicai.trainers.nnunet.sampling.dataset import nnUNetDataset
from medicai.trainers.nnunet.transforms.augmentation import AugmentationConfig
from medicai.trainers.nnunet.transforms.random.random_intensity import image_transforms
from medicai.trainers.nnunet.transforms.spatial.crop_foreground import crop_to_nonzero
from medicai.transforms import Compose

_SEED = 12345


def _read_patch(root: Path, patch_size: tuple[int, ...]) -> np.ndarray:
    case_root = _case_root(root)
    images, spacing, _, _, _ = load_image_channels(
        [_volume(case_root, _CASE_IDS[0], modality) for modality in _MODALITIES]
    )
    cropped, _, _ = crop_to_nonzero(np.stack(images, axis=-1), spatial_dims=3)
    normalized = normalize_and_resample_images(
        cropped,
        spacing,
        spacing,
        "3d_fullres",
        _MODALITIES,
        ("z_score",) * len(_MODALITIES),
        {},
        dict.fromkeys(_MODALITIES, True),
    )
    lower = tuple((size - patch) // 2 for size, patch in zip(normalized.shape[:-1], patch_size))
    return np.ascontiguousarray(nnUNetDataset._crop_and_pad(normalized, lower, patch_size, value=0))


def _measure(pipeline: Compose, image: np.ndarray, iterations: int) -> dict:
    tensor = ops.convert_to_tensor(image)
    times = {"changed": [], "unchanged": []}
    for call in range(iterations + 1):
        started = perf_counter()
        result = pipeline({"image": tensor})["image"].block_until_ready()
        elapsed = (perf_counter() - started) * 1000
        # Compare outside the timing window, so a probabilistic no-op is visible
        # even though compiled Compose does not return the random transform trace.
        actual = ops.convert_to_numpy(result)
        if actual.shape != image.shape or not np.isfinite(actual).all():
            raise RuntimeError(
                "The augmentation must preserve the patch shape and keep finite values."
            )
        if call == 0:
            cold = elapsed
        else:
            times["unchanged" if np.array_equal(actual, image) else "changed"].append(elapsed)
    return {
        "cold_ms": cold,
        "median_ms": median(times["changed"] + times["unchanged"]),
        **{
            name: {"calls": len(values), "median_ms": median(values) if values else None}
            for name, values in times.items()
        },
    }


def _profile(image: np.ndarray, iterations: int, forced_iterations: int) -> dict:
    config = AugmentationConfig(intensity_augmentation=True)
    with keras.device("cpu"):
        stages, metadata = image_transforms(config, "DHWC", (), _SEED)
        forced_stages, _ = image_transforms(config, "DHWC", (), _SEED)
        results = {}
        for stage, forced, info in zip(stages, forced_stages, metadata, strict=True):
            name = info["transform"]
            forced.prob = 1.0
            if hasattr(forced, "channel_prob"):
                forced.channel_prob = 1.0
            results[name] = {
                "recipe": info,
                "normal": _measure(Compose([stage], jit_compile=True), image, iterations),
                "forced_active": _measure(
                    Compose([forced], jit_compile=True), image, forced_iterations
                ),
            }
        # Use fresh seeds for the composed run rather than continuing from an isolated stage.
        chain, _ = image_transforms(config, "DHWC", (), _SEED)
        composed = _measure(Compose(chain, jit_compile=True), image, iterations)
    return {
        "backend": keras.config.backend(),
        "jax_version": jax.__version__,
        "jit": True,
        "patch_shape": image.shape,
        "seed": _SEED,
        "stages": results,
        "composed": composed,
    }


def main() -> None:
    """Profile a centered BraTS patch or check the profiler with a synthetic patch."""
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--dataset-root", type=Path)
    sources.add_argument("--synthetic", action="store_true")
    parser.add_argument("--patch-size", type=int, nargs=3, default=(128, 128, 128))
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--forced-iterations", type=int, default=6)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if keras.config.backend() != "jax" or jax.default_backend() != "cpu":
        parser.error("Set KERAS_BACKEND=jax and JAX_PLATFORMS=cpu for this profile.")
    if min(*args.patch_size, args.iterations, args.forced_iterations) < 1:
        parser.error("Patch dimensions and iteration counts must be positive.")

    patch_size = tuple(args.patch_size)
    image = (
        np.random.default_rng(_SEED).standard_normal((*patch_size, 4), dtype=np.float32)
        if args.synthetic
        else _read_patch(args.dataset_root, patch_size)
    )
    report = _profile(image, args.iterations, args.forced_iterations)
    report["case"] = "synthetic" if args.synthetic else _CASE_IDS[0]
    encoded = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
