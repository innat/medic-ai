from collections.abc import Sequence

import keras
import numpy as np
from keras import ops

from medicai.transforms import Resize


def compute_zoom_factors(
    original_spacing: Sequence[float], target_spacing: Sequence[float]
) -> tuple[float, ...]:
    """Return source spacing divided by target spacing for each spatial axis."""
    return tuple(float(o) / float(t) for o, t in zip(original_spacing, target_spacing, strict=True))


def _coarse_axis(current_spacing: Sequence[float], target_spacing: Sequence[float]) -> int | None:
    """Select a unique coarse axis, preferring anisotropy in the current grid."""
    for spacing in (current_spacing, target_spacing):
        if len(spacing) == 3 and max(spacing) > 3 * min(spacing):
            axes = [i for i, value in enumerate(spacing) if value == max(spacing)]
            return axes[0] if len(axes) == 1 else None
    return None


def _resize_spatial(
    data: np.ndarray,
    shape: tuple[int, ...],
    *,
    nearest: bool = False,
    coarse_axis: int | None = None,
) -> np.ndarray:
    """Resize HWC/DHWC data, optionally sampling a coarse axis without blending."""
    if data.shape[:-1] == shape:
        return data

    if coarse_axis is None:
        return _resize(data, shape, "HWC" if len(shape) == 2 else "DHWC", nearest)

    planes = np.moveaxis(data, coarse_axis, 0)
    plane_shape = tuple(size for axis, size in enumerate(shape) if axis != coarse_axis)
    if planes.shape[1:-1] != plane_shape:
        planes = _resize(planes, plane_shape, "BHWC", nearest)
    if planes.shape[0] != shape[coarse_axis]:
        # Nearest sampling at voxel centers, rather than endpoint alignment.
        count = shape[coarse_axis]
        indices = (2 * np.arange(count, dtype=np.intp) + 1) * planes.shape[0] // (2 * count)
        planes = planes[indices]
    return np.moveaxis(planes, 0, coarse_axis)


def _resize(data: np.ndarray, shape: tuple[int, ...], layout: str, nearest: bool) -> np.ndarray:
    interpolation = "nearest" if nearest else "bilinear" if len(shape) == 2 else "trilinear"
    with keras.device("cpu"):
        resize = Resize(
            keys=["data"], interpolation=interpolation, target_shape=shape, input_layout=layout
        )
        result = resize({"data": ops.convert_to_tensor(data, dtype="float32")})
        return ops.convert_to_numpy(result["data"])
