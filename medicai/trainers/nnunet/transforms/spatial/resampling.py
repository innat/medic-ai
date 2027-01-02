"""Spacing-aware image, label, and export score resampling for nnU-Net."""

from collections.abc import Sequence
from math import gcd
from typing import Any

import keras
import numpy as np
from keras import ops

from medicai.trainers.nnunet.utils.config import validate_image_resampling
from medicai.transforms import Resize
from medicai.utils.image import _resize_cubic_spline

_INT32_MAX = 2**31 - 1


def compute_zoom_factors(
    original_spacing: Sequence[float], target_spacing: Sequence[float]
) -> tuple[float, ...]:
    """Return source spacing divided by target spacing for each spatial axis."""
    return tuple(float(o) / float(t) for o, t in zip(original_spacing, target_spacing, strict=True))


def select_coarse_axis(
    current_spacing: Sequence[float], target_spacing: Sequence[float]
) -> int | None:
    """Select a unique coarse axis, preferring anisotropy in the current grid."""
    for spacing in (current_spacing, target_spacing):
        if len(spacing) == 3 and max(spacing) > 3 * min(spacing):
            axes = [i for i, value in enumerate(spacing) if value == max(spacing)]
            return axes[0] if len(axes) == 1 else None
    return None


def resize_label_memberships(
    label: Any,
    shape: tuple[int, ...],
    class_ids: Sequence[int],
    *,
    coarse_axis: int | None = None,
) -> Any:
    """Resize an integer HW/DHW label map on the caller's device.

    Resize binary memberships one at a time using linear interpolation. The
    largest membership wins. If tied, use the nearest label when it is one
    of the winners, otherwise use the smallest tied ID. A separate coarse
    axis uses nearest sampling at voxel centers and never blends labels.
    """
    if tuple(label.shape) == shape:
        return label
    if coarse_axis is None:
        return resize_memberships_linear(label, shape, class_ids)

    order = (coarse_axis, *(axis for axis in range(3) if axis != coarse_axis))
    planes = ops.transpose(label, order)
    plane_shape = (shape[order[1]], shape[order[2]])
    if tuple(planes.shape[1:]) != plane_shape:
        planes = resize_memberships_linear(planes, plane_shape, class_ids, batched=True)
    planes = take_nearest_planes(planes, shape[coarse_axis])
    return ops.transpose(planes, tuple(order.index(axis) for axis in range(3)))


def resize_memberships_linear(
    label: Any, shape: tuple[int, ...], class_ids: Sequence[int], *, batched: bool = False
) -> Any:
    axes = []
    nearest = label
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
        right = position % axis_denominator
        nearest = ops.take(nearest, ops.where(right >= center, upper, lower), axis=axis)
        right = ops.reshape(right, weights_shape)
        axes.append((axis, lower, upper, axis_denominator - right, right))
        denominator *= axis_denominator
        largest_axis_denominator = max(largest_axis_denominator, axis_denominator)

    # For large 3D grids, split each numerator into high and low int32 parts.
    # Compare integer scores exactly without requiring int64 on JAX.
    base = denominator // _INT32_MAX + 1 if denominator > _INT32_MAX else 0
    if base and (base - 1) * largest_axis_denominator > _INT32_MAX:
        raise ValueError("Label resampling grid is too large for exact integer weights.")
    best = ops.zeros_like(nearest, dtype="int32")
    best_high = ops.zeros_like(best) if base else None
    resized = ops.zeros_like(nearest)
    for class_id in sorted(set(class_ids)):
        numerator = ops.cast(ops.equal(label, class_id), "int32")
        if base:
            high = ops.zeros_like(numerator)
            for weights in axes:
                numerator = blend_membership_axis(numerator, *weights)
                high = blend_membership_axis(high, *weights) + numerator // base
                numerator = numerator % base
            take = (high > best_high) | (
                (high == best_high)
                & ((numerator > best) | ((numerator == best) & (nearest == class_id)))
            )
            best_high = ops.where(take, high, best_high)
        else:
            for weights in axes:
                numerator = blend_membership_axis(numerator, *weights)
            take = (numerator > best) | ((numerator == best) & (nearest == class_id))
        best = ops.where(take, numerator, best)
        resized = ops.where(take, ops.cast(class_id, label.dtype), resized)
    return resized


def blend_membership_axis(
    values: Any, axis: int, lower: Any, upper: Any, left: Any, right: Any
) -> Any:
    return ops.take(values, lower, axis=axis) * left + ops.take(values, upper, axis=axis) * right


def take_nearest_planes(planes: Any, count: int) -> Any:
    if planes.shape[0] == count:
        return planes
    indices = (2 * ops.arange(count, dtype="int32") + 1) * planes.shape[0] // (2 * count)
    return ops.take(planes, indices, axis=0)


def resize_spline_image(
    image: Any, shape: tuple[int, ...], *, coarse_axis: int | None = None
) -> Any:
    """Resize an HWC or DHWC image on the caller's device, clipping per modality."""
    if tuple(image.shape[:-1]) == shape:
        return image
    if coarse_axis is None:
        return resize_clipped_spline_batch(image[None, ...], shape)[0]

    order = (coarse_axis, *(axis for axis in range(3) if axis != coarse_axis), 3)
    planes = ops.transpose(image, order)
    plane_shape = (shape[order[1]], shape[order[2]])
    if tuple(planes.shape[1:3]) != plane_shape:
        planes = resize_clipped_spline_batch(planes, plane_shape)
    planes = take_nearest_planes(planes, shape[coarse_axis])
    return ops.transpose(planes, tuple(order.index(axis) for axis in range(4)))


def resize_clipped_spline_batch(images: Any, shape: tuple[int, ...]) -> Any:
    # In the separate-axis case each plane is a batch item and clips independently.
    spatial_axes = tuple(range(1, len(shape) + 1))
    low = ops.min(images, axis=spatial_axes, keepdims=True)
    high = ops.max(images, axis=spatial_axes, keepdims=True)
    return ops.clip(_resize_cubic_spline(images, shape), low, high)


def resize_spatial(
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
        return resize_array(data, shape, "HWC" if len(shape) == 2 else "DHWC", nearest)

    planes = np.moveaxis(data, coarse_axis, 0)
    plane_shape = tuple(size for axis, size in enumerate(shape) if axis != coarse_axis)
    if planes.shape[1:-1] != plane_shape:
        planes = resize_array(planes, plane_shape, "BHWC", nearest)
    if planes.shape[0] != shape[coarse_axis]:
        # Nearest sampling at voxel centers, rather than endpoint alignment.
        count = shape[coarse_axis]
        indices = (2 * np.arange(count, dtype=np.intp) + 1) * planes.shape[0] // (2 * count)
        planes = planes[indices]
    return np.moveaxis(planes, 0, coarse_axis)


def resize_score_grid(
    scores: Any, shape: tuple[int, ...], *, coarse_axis: int | None = None
) -> Any:
    """Resize HWC or DHWC float32 scores on the caller's device.

    Compute half-pixel positions with integer arithmetic and convert only
    the blend fractions to FP32. Edges are extended. A separate coarse axis
    uses nearest sampling at voxel centers instead of linear interpolation.
    """
    result = scores
    for axis, (source, target) in enumerate(zip(scores.shape[:-1], shape, strict=True)):
        if source == target:
            continue
        if source < 1 or target < 1:
            raise ValueError("Score resampling requires positive spatial sizes.")
        divisor = gcd(source, target)
        step, center = source // divisor, target // divisor
        denominator = 2 * center
        if max(denominator, (source - 1) * denominator, (2 * target - 1) * step) > _INT32_MAX:
            raise OverflowError("Score grid exceeds int32 coordinate limits.")
        samples = (2 * ops.arange(target, dtype="int32") + 1) * step
        if axis == coarse_axis:
            result = ops.take(result, samples // denominator, axis=axis)
            continue

        # Large FP32 pixel positions can lose the small fractional part.
        position = ops.clip(samples - center, 0, (source - 1) * denominator)
        lower = position // denominator
        upper = ops.minimum(lower + 1, source - 1)
        remainder = position % denominator
        weight_shape = [1] * len(scores.shape)
        weight_shape[axis] = target
        left_weight, right_weight = (
            ops.reshape(ops.cast(numerator, "float32") / denominator, weight_shape)
            for numerator in (denominator - remainder, remainder)
        )
        left = ops.take(result, lower, axis=axis)
        right = ops.take(result, upper, axis=axis)
        result = left * left_weight + right * right_weight
    return result


def resize_export_scores(
    scores: np.ndarray, shape: tuple[int, ...], *, coarse_axis: int | None = None
) -> np.ndarray:
    """Resize channel-last inference scores for source-space export."""
    if scores.shape[:-1] == shape:
        return scores
    with keras.device("cpu"):
        try:
            resized = resize_score_grid(
                ops.convert_to_tensor(scores, dtype="float32"), shape, coarse_axis=coarse_axis
            )
        except OverflowError:
            # Preserve support for unusually large axes without requiring JAX int64.
            return resize_spatial(scores, shape, coarse_axis=coarse_axis)
        return ops.convert_to_numpy(resized)


def resize_array(
    data: np.ndarray, shape: tuple[int, ...], layout: str, nearest: bool
) -> np.ndarray:
    interpolation = "nearest" if nearest else "bilinear" if len(shape) == 2 else "trilinear"
    with keras.device("cpu"):
        resize = Resize(
            keys=["data"], interpolation=interpolation, target_shape=shape, input_layout=layout
        )
        result = resize({"data": ops.convert_to_tensor(data, dtype="float32")})
        return ops.convert_to_numpy(result["data"])


def resampled_shape(spatial_shape, original_spacing, target_spacing, configuration):
    rank = len(spatial_shape)
    sliced_volume = configuration == "2d" and rank == 3
    target_ranks = (2, 3) if sliced_volume else (rank,)
    if (
        rank not in (2, 3)
        or len(original_spacing) != rank
        or len(target_spacing) not in target_ranks
    ):
        raise ValueError("Expected matching 2D or 3D spatial shape and spacing.")
    if sliced_volume:
        zoom = compute_zoom_factors(original_spacing[-2:], target_spacing[-2:])
        zoom = (1, *zoom)
    else:
        zoom = compute_zoom_factors(original_spacing, target_spacing)
    return tuple(
        max(1, int(round(size * factor))) for size, factor in zip(spatial_shape, zoom, strict=True)
    )


def resample_channels(
    images,
    original_spacing,
    target_spacing,
    configuration,
    *,
    separate_coarse_axis=False,
    image_resampling: str = "linear",
):
    validate_image_resampling(image_resampling)
    target_shape = resampled_shape(images[0].shape, original_spacing, target_spacing, configuration)
    axis = select_coarse_axis(original_spacing, target_spacing) if separate_coarse_axis else None
    if image_resampling == "cubic_spline":
        if configuration == "2d" and len(target_shape) == 3:
            axis = 0
        with keras.device("cpu"):
            return [
                ops.convert_to_numpy(
                    resize_spline_image(
                        ops.convert_to_tensor(image[..., None]), target_shape, coarse_axis=axis
                    )
                )[..., 0]
                for image in images
            ]
    return [
        resize_spatial(image[..., None], target_shape, coarse_axis=axis)[..., 0] for image in images
    ]


def resample_label_map(
    label,
    original_spacing,
    target_spacing,
    configuration,
    *,
    separate_coarse_axis=False,
    class_ids: tuple[int, ...] | None = None,
):
    target_shape = resampled_shape(label.shape, original_spacing, target_spacing, configuration)

    axis = select_coarse_axis(original_spacing, target_spacing) if separate_coarse_axis else None
    if class_ids is not None:
        if configuration == "2d" and label.ndim == 3:
            axis = 0  # Resize within each slice, not between slices.
        # Cache preparation runs on CPU; the tensor resampler does not select a device.
        with keras.device("cpu"):
            result = resize_label_memberships(
                ops.convert_to_tensor(label, dtype="int32"),
                target_shape,
                class_ids,
                coarse_axis=axis,
            )
            return ops.convert_to_numpy(result).astype(np.int64)
    result = resize_spatial(label[..., None], target_shape, nearest=True, coarse_axis=axis)
    return result[..., 0].astype(np.int64)
