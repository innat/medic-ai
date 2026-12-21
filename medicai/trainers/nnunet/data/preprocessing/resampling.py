from collections.abc import Sequence
from math import gcd
from typing import Any

import keras
import numpy as np
from keras import ops

from medicai.transforms import Resize

_INT32_MAX = 2**31 - 1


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
    axes = []
    denominator = largest_axis_denominator = 1
    for axis, target in enumerate(shape, start=int(batched)):
        source = label.shape[axis]
        if source == target:
            continue
        divisor = gcd(source, target)
        step, center = source // divisor, target // divisor
        axis_denominator = 2 * center
        if (
            max(axis_denominator, (source - 1) * axis_denominator, (2 * target - 1) * step)
            > _INT32_MAX
        ):
            raise ValueError("Label resampling axis is too large for int32 coordinates.")
        # Compute half-pixel coordinates with a shared integer denominator.
        indices = ops.arange(target, dtype="int32")
        position = (2 * indices + 1) * step - center
        position = ops.clip(position, 0, (source - 1) * axis_denominator)
        lower = position // axis_denominator
        upper = ops.minimum(lower + 1, source - 1)
        weights_shape = [1] * len(label.shape)
        weights_shape[axis] = target
        right = ops.reshape(position % axis_denominator, weights_shape)
        axes.append((axis, lower, upper, axis_denominator - right, right))
        denominator *= axis_denominator
        largest_axis_denominator = max(largest_axis_denominator, axis_denominator)

    # For large 3D grids, split each numerator into high and low int32 parts.
    # This keeps the threshold exact without requiring int64 on JAX.
    base = denominator // _INT32_MAX + 1 if denominator > _INT32_MAX else 0
    if base and (base - 1) * largest_axis_denominator > _INT32_MAX:
        raise ValueError("Label resampling grid is too large for exact integer weights.")
    threshold = (denominator + 1) // 2
    output_shape = (ops.shape(label)[0], *shape) if batched else shape
    resized = ops.zeros(output_shape, dtype=label.dtype)
    for class_id in sorted(set(class_ids)):
        numerator = ops.cast(ops.equal(label, class_id), "int32")
        if base:
            high = ops.zeros_like(numerator)
            for weights in axes:
                numerator = _blend_membership_axis(numerator, *weights)
                high = _blend_membership_axis(high, *weights) + numerator // base
                numerator = numerator % base
            target_high, target_low = divmod(threshold, base)
            qualifies = (high > target_high) | ((high == target_high) & (numerator >= target_low))
        else:
            for weights in axes:
                numerator = _blend_membership_axis(numerator, *weights)
            qualifies = numerator >= threshold
        resized = ops.where(qualifies, ops.cast(class_id, label.dtype), resized)
    return resized


def _blend_membership_axis(
    values: Any, axis: int, lower: Any, upper: Any, left: Any, right: Any
) -> Any:
    return ops.take(values, lower, axis=axis) * left + ops.take(values, upper, axis=axis) * right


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
