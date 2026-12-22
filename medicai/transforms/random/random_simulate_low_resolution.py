from numbers import Integral
from typing import Any, Sequence

import keras
from keras import ops

from ..base import RandomTransform, _normalize_keys
from ..tensor_bundle import TensorBundle
from ..utils import (
    _validate_nonnegative_range,
    ensure_batch_axis_for_layout,
    get_input_layout_info,
    resolve_input_layout,
    restore_from_batch_axis,
)


class RandomSimulateLowResolution(RandomTransform):
    """Simulate reduced image resolution without changing the output shape.

    Selected channels are downsampled with center-based nearest-neighbor
    sampling (``nearest-exact`` in PyTorch) and restored to the original grid
    with bilinear or trilinear interpolation, using half-pixel coordinates.
    As in nnU-Net, the scale determines an integer intermediate size; each
    dimension rounds to the nearest integer, with ties to even. Dimensions
    are clamped to at least one voxel. Only the selected floating-point image
    tensors change; shape, dtype, and source geometry are preserved.

    Args:
        keys: Image keys. Leave segmentation keys out of this list.
        scale_range: A fixed scale or an ordered range sampled uniformly in
            ``(0, 1]``. The value one leaves the grid unchanged.
        prob: Probability of applying the transform per sample.
        channel_wise: Sample a separate scale for each selected channel. If
            ``False``, channels share a sampled scale but are gated independently.
        axis_wise: Sample a different scale for each spatial axis instead of
            using the same scale on all non-ignored axes.
        channel_prob: Probability of degrading an eligible channel after the
            sample passes ``prob``.
        ignore_axes: Spatial axes to keep unchanged. For ``DHWC`` or ``BDHWC``,
            ``(0,)`` preserves depth, regardless of whether there is a batch axis.
        allowed_channels: Optional zero-based channel indices eligible for
            degradation. The default allows every channel.
        input_layout: ``HWC``, ``DHWC``, ``BHWC``, or ``BDHWC``.
        seed: Integer seed or ``keras.random.SeedGenerator``. Set a seed for JAX JIT.
        allow_missing_keys: Skip requested keys that are absent instead of raising.

    Examples:
        .. code-block:: python

            from keras import ops
            from medicai.transforms import RandomSimulateLowResolution, TensorBundle

            image = ops.reshape(ops.arange(64, dtype="float32"), (8, 8, 1))
            down_up = RandomSimulateLowResolution(
                "image", 0.5, prob=1, channel_prob=1, input_layout="HWC",
            )
            result = down_up({"image": image})  # The image still has shape (8, 8, 1).

            volume = TensorBundle({"image": ops.stack([image, image])})
            in_plane = RandomSimulateLowResolution(
                "image", ignore_axes=(0,), input_layout="DHWC", seed=7,
            )
            augmented = in_plane(volume)["image"]
    """

    def __init__(
        self,
        keys: Sequence[str] | str,
        scale_range: float | tuple[float, float] = (0.5, 1.0),
        prob: float = 0.25,
        channel_wise: bool = True,
        *,
        axis_wise: bool = False,
        channel_prob: float = 0.5,
        ignore_axes: Sequence[int] | None = None,
        allowed_channels: Sequence[int] | None = None,
        input_layout: str,
        seed: int | keras.random.SeedGenerator | None = None,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(prob=prob, seed=seed)
        self.keys = _normalize_keys(keys)
        self.allow_missing_keys = allow_missing_keys
        self.input_layout = resolve_input_layout(
            input_layout=input_layout, transform_name=type(self).__name__
        )
        self.layout_info = get_input_layout_info(self.input_layout)
        self.scale_range = _validate_nonnegative_range(scale_range, "scale_range", positive=True)
        if self.scale_range[1] > 1:
            raise ValueError("`scale_range` must lie in (0, 1].")
        if not 0 <= channel_prob <= 1:
            raise ValueError("`channel_prob` must be in the range [0, 1].")
        self.channel_prob = channel_prob
        self.channel_wise = channel_wise
        self.axis_wise = axis_wise
        self.ignore_axes = _validate_indices(
            ignore_axes, "ignore_axes", self.layout_info.spatial_rank
        )
        self.allowed_channels = (
            None
            if allowed_channels is None
            else _validate_indices(allowed_channels, "allowed_channels")
        )

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        """Apply randomly selected downsample-and-restore operations to images."""
        keys = [key for key in self.keys if key in bundle.data]
        if not self.allow_missing_keys and len(keys) != len(self.keys):
            missing = next(key for key in self.keys if key not in bundle.data)
            raise KeyError(f"Key {missing!r} not found in input data.")
        applied = False
        if (
            keys
            and self.prob > 0
            and self.channel_prob > 0
            and self.scale_range != (1.0, 1.0)
            and len(self.ignore_axes) < self.layout_info.spatial_rank
            and self.allowed_channels != ()
        ):
            batch = ops.shape(bundle[keys[0]])[0] if self.layout_info.batched else 1
            apply_mask = (
                ops.ones((batch, 1), dtype="bool")
                if self.prob == 1
                else self.random_uniform(shape=(batch, 1)) < self.prob
            )
            for key in keys:
                bundle[key], active = self._transform_tensor(bundle[key], apply_mask)
                applied = ops.logical_or(applied, ops.any(active))
        return self.record_random_transform(
            bundle,
            params={
                "keys": keys,
                "scale_range": self.scale_range,
                "ignore_axes": self.ignore_axes,
                "input_layout": self.input_layout,
            },
            applied=applied,
        )

    def _sample_scales(self, image: Any) -> Any:
        batch, channels = ops.shape(image)[0], ops.shape(image)[-1]
        shape = (
            batch,
            channels if self.channel_wise else 1,
            self.layout_info.spatial_rank if self.axis_wise else 1,
        )
        low, high = self.scale_range
        if low == high:
            return ops.full(shape, low, dtype="float32")
        return self.random_uniform(shape=shape, minval=low, maxval=high)

    def _transform_tensor(self, tensor: Any, apply_mask: Any) -> tuple[Any, Any]:
        image, added_batch = ensure_batch_axis_for_layout(tensor, input_layout=self.input_layout)
        dtype = ops.dtype(image)
        if dtype not in {"float16", "bfloat16", "float32", "float64"}:
            raise TypeError(
                f"RandomSimulateLowResolution requires floating-point images; got {dtype}."
            )
        batch, channels = ops.shape(image)[0], ops.shape(image)[-1]
        if self.channel_prob != 1:
            apply_mask = apply_mask & (
                self.random_uniform(shape=(batch, channels)) < self.channel_prob
            )
        if self.allowed_channels is not None:
            if image.shape[-1] is not None and max(self.allowed_channels) >= image.shape[-1]:
                raise ValueError("`allowed_channels` contains an index outside the image channels.")
            allowed = ops.convert_to_tensor(self.allowed_channels, dtype="int32")
            channel_idx = ops.arange(channels, dtype="int32")
            apply_mask = apply_mask & ops.any(channel_idx[:, None] == allowed[None, :], axis=-1)
        scales = ops.where(apply_mask[..., None], self._sample_scales(image), 1.0)
        work = ops.cast(image, "float32") if dtype in {"float16", "bfloat16"} else image
        for axis in range(self.layout_info.spatial_rank):
            if axis not in self.ignore_axes:
                work = _simulate_axis(work, scales[..., axis if self.axis_wise else 0], axis + 1)
        return restore_from_batch_axis(ops.cast(work, dtype), added_batch), apply_mask


def _validate_indices(
    values: Sequence[int] | None, name: str, limit: int | None = None
) -> tuple[int, ...]:
    indices = tuple(values) if values is not None else ()
    if any(
        isinstance(i, bool)
        or not isinstance(i, Integral)
        or i < 0
        or (limit is not None and i >= limit)
        for i in indices
    ) or len(set(indices)) != len(indices):
        raise ValueError(f"`{name}` must contain distinct valid indices.")
    return tuple(int(i) for i in indices)


def _round_scaled_size(scales: Any, size: Any) -> Any:
    size_f = ops.cast(size, "float32")
    product = scales * size_f
    floor = ops.floor(product)
    midpoint = floor + 0.5
    # Upstream converts float32 scales to Python floats before multiplying.
    # Split the significand to resolve products that float32 rounded onto a tie.
    quantum = ops.power(2.0, ops.floor(ops.log2(ops.maximum(scales, 0.5 / size_f))) - 11)
    high = ops.floor(scales / quantum) * quantum
    residual = (high * size_f - midpoint) + (scales - high) * size_f
    rounded = ops.where(
        (product == midpoint) & (residual != 0),
        floor + ops.cast(residual > 0, "float32"),
        ops.round(product),
    )
    return ops.clip(ops.cast(rounded, "int32"), 1, size)


def _broadcast_along_axis(values: Any, rank: int, axis: int) -> Any:
    batch, channels, samples = ops.shape(values)
    shape = [batch, *([1] * (rank - 2)), channels]
    shape[axis] = samples
    return ops.reshape(ops.transpose(values, (0, 2, 1)), shape)


def _simulate_axis(image: Any, scales: Any, axis: int) -> Any:
    if image.shape[axis] == 1:
        return image
    size = ops.shape(image)[axis]
    reduced = _round_scaled_size(scales, size)[..., None]
    rank = len(image.shape)

    def resample() -> Any:
        dtype = ops.dtype(image)
        original_size = ops.cast(size, dtype)
        centers = ops.arange(size, dtype=dtype) + 0.5
        positions = centers * (ops.cast(reduced, dtype) / original_size) - 0.5
        positions = ops.clip(positions, 0.0, ops.cast(reduced - 1, dtype))
        lower = ops.cast(ops.floor(positions), "int32")
        upper = ops.minimum(lower + 1, reduced - 1)
        weight = _broadcast_along_axis(positions - ops.cast(lower, dtype), rank, axis)

        # Compose the linear neighbors with the nearest-exact downsample grid.
        # Every gather retains the original spatial shape even for mixed scales.
        ratio = ops.cast(size, "float32") / ops.cast(reduced, "float32")

        def gather(index: Any) -> Any:
            source = ops.cast(ops.floor((ops.cast(index, "float32") + 0.5) * ratio), "int32")
            source = _broadcast_along_axis(ops.minimum(source, size - 1), rank, axis)
            return ops.take_along_axis(image, source, axis=axis)

        blended = (1 - weight) * gather(lower) + weight * gather(upper)
        return ops.where(_broadcast_along_axis(reduced == size, rank, axis), image, blended)

    return ops.cond(ops.any(reduced != size), resample, lambda: image)
