from collections.abc import Sequence
from typing import Any

import keras
import numpy as np
from keras import ops

from medicai.transforms import Resize
from medicai.utils.image import resize_volumes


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


def _resize_label_memberships(
    label: Any,
    shape: tuple[int, ...],
    class_ids: Sequence[int],
    *,
    coarse_axis: int | None = None,
) -> Any:
    """Resize an integer HW/DHW label map on the caller's device.

    Resize binary memberships one at a time using linear interpolation.
    The highest ID wins when multiple memberships reach 0.5, and voxels
    without a qualifying class stay background. A separate coarse axis
    uses nearest sampling at voxel centers and never blends labels.
    """
    if tuple(label.shape) == shape:
        return label
    if coarse_axis is None:
        return _resize_memberships_linear(label, shape, class_ids)

    order = (coarse_axis, *(axis for axis in range(3) if axis != coarse_axis))
    planes = ops.transpose(label, order)
    plane_shape = (shape[order[1]], shape[order[2]])
    if tuple(planes.shape[1:]) != plane_shape:
        planes = _resize_memberships_linear(planes, plane_shape, class_ids, batched=True)
    count = shape[coarse_axis]
    if planes.shape[0] != count:
        idx = ops.arange(count, dtype="int32")
        indices = (2 * idx + 1) * planes.shape[0] // (2 * count)
        planes = ops.take(planes, indices, axis=0)
    return ops.transpose(planes, tuple(order.index(axis) for axis in range(3)))


def _resize_memberships_linear(
    label: Any, shape: tuple[int, ...], class_ids: Sequence[int], *, batched: bool = False
) -> Any:
    output_shape = (ops.shape(label)[0], *shape) if batched else shape
    resized = ops.zeros(output_shape, dtype=label.dtype)
    for class_id in sorted(set(class_ids)):
        mask = ops.cast(ops.equal(label, class_id), "float32")
        if len(shape) == 2:
            membership = ops.image.resize(
                mask[..., None], shape, interpolation="bilinear", data_format="channels_last"
            )[..., 0]
        else:
            membership = resize_volumes(mask[None, ..., None], *shape)[0, ..., 0]
        resized = ops.where(membership >= 0.5, ops.cast(class_id, label.dtype), resized)
    return resized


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
