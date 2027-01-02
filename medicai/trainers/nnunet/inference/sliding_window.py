"""nnU-Net tile geometry and a host stitcher with batched model calls."""

from functools import lru_cache
from itertools import product
from math import ceil
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter


def window_starts(size: int, patch: int, overlap: float) -> tuple[int, ...]:
    """Distribute starts evenly so the first and last tiles reach the image edges."""
    extent = size - patch
    if extent == 0:
        return (0,)
    intervals = ceil(extent / (patch * (1 - overlap)))
    step = extent / intervals
    return tuple(round(step * i) for i in range(intervals + 1))


@lru_cache(maxsize=2)
def gaussian_tile_weights(size: tuple[int, ...]) -> np.ndarray:
    """Return float32 Gaussian weights centered at the upstream voxel index."""
    impulse = np.zeros(size, dtype=np.float64)
    impulse[tuple(length // 2 for length in size)] = 1
    weights = gaussian_filter(impulse, sigma=tuple(length / 8 for length in size), mode="constant")
    weights = (weights / weights.max()).astype(np.float32)
    weights[weights == 0] = weights[weights > 0].min()
    return weights


def blend_window_batch(
    scores: np.ndarray,
    weight_sum: np.ndarray,
    predictions: np.ndarray,
    windows: list[tuple[slice, ...]],
    weights: np.ndarray,
) -> None:
    """Accumulate one predicted batch in tile order on the host."""
    for window, prediction in zip(windows, predictions, strict=True):
        scores[window] += prediction * weights
        weight_sum[window] += weights


def stitch_windows(
    image: np.ndarray,
    predictor: Any,
    patch_size: tuple[int, ...],
    *,
    n_classes: int,
    overlap: float,
    tiles_per_call: int,
) -> np.ndarray:
    """Stitch a single HWC or DHWC image with Gaussian blending on CPU.

    The predictor owns model execution and produces NumPy scores per group.
    A short final group is passed as-is, with no synthetic tile predictions.
    Returns channel-last float32 scores in the original unpadded shape.
    """
    if type(tiles_per_call) is not int or tiles_per_call < 1:
        raise ValueError("tiles_per_call must be a positive integer.")
    if len(patch_size) not in (2, 3) or image.ndim != len(patch_size) + 1:
        raise ValueError("Expected a channel-last image and a matching 2D or 3D patch.")
    if any(size < 1 for size in (*patch_size, *image.shape)) or n_classes < 1:
        raise ValueError("Patch, image, and output dimensions must be positive.")
    if not 0 <= overlap < 1:
        raise ValueError("Overlap must be in [0, 1).")

    extra = [max(patch - size, 0) for patch, size in zip(patch_size, image.shape[:-1])]
    pads = [(n // 2, n - n // 2) for n in extra]
    padded = np.pad(image, (*pads, (0, 0))) if any(extra) else image
    axes = [window_starts(n, p, overlap) for n, p in zip(padded.shape[:-1], patch_size)]
    windows = [
        tuple(slice(start, start + size) for start, size in zip(starts, patch_size))
        for starts in product(*axes)
    ]
    weights = gaussian_tile_weights(patch_size)[..., None]
    scores = np.zeros((*padded.shape[:-1], n_classes), dtype=np.float32)
    weight_sum = np.zeros((*padded.shape[:-1], 1), dtype=np.float32)
    for start in range(0, len(windows), tiles_per_call):
        group = windows[start : start + tiles_per_call]
        predictions = predictor.predict(np.stack([padded[window] for window in group]))
        if predictions.shape != (len(group), *patch_size, n_classes):
            raise ValueError(f"Unexpected tile prediction shape: {predictions.shape}.")
        blend_window_batch(scores, weight_sum, predictions, group, weights)

    np.divide(scores, weight_sum, out=scores)
    crop = tuple(slice(low, low + size) for (low, _), size in zip(pads, image.shape[:-1]))
    return scores[crop]
