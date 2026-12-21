from math import floor
from typing import Any, Sequence

import keras
from keras import ops

from ..base import RandomTransform, _normalize_keys
from ..tensor_bundle import TensorBundle
from ..utils import (
    _reshape_batch_channel_values,
    _validate_nonnegative_range,
    ensure_batch_axis_for_layout,
    get_input_layout_info,
    resolve_input_layout,
    restore_from_batch_axis,
)


class RandomGaussianBlur(RandomTransform):
    """Randomly smooth floating-point images with a separable Gaussian filter.

    The filter works across spatial axes, never mixing channels or batch items.
    It uses whole-sample mirror boundaries (the edge voxel is not repeated).
    Support extends to the nearest integer to four times sigma on either side.
    Output shape and dtype are preserved.

    Args:
        keys: Image keys to augment.
        sigma_range: Nonnegative standard deviation in voxels, or an ordered
            pair sampled uniformly. Zero leaves the axis unfiltered.
        prob: Probability of augmentation per sample.
        channel_wise: Draw separate sigmas for each channel.
        axis_wise: Draw separate sigmas for each spatial axis rather than
            using the same sigma along every spatial axis.
        channel_prob: Probability of blurring each channel of a selected sample.
        input_layout: ``HWC``, ``DHWC``, ``BHWC``, or ``BDHWC``.
        seed: Integer seed or ``keras.random.SeedGenerator``. Set a seed for JAX JIT.
        allow_missing_keys: Skip requested keys that are absent instead of raising.

    Example:
        .. code-block:: python

            from keras import ops
            from medicai.transforms import RandomGaussianBlur, TensorBundle

            blur = RandomGaussianBlur("image", (0.5, 1.0), prob=1.0,
                                      input_layout="HWC", seed=7)
            image = ops.reshape(ops.arange(64, dtype="float32"), (8, 8, 1))
            result = blur({"image": image})

            blur_volume = RandomGaussianBlur("image", 0.8, prob=1.0,
                                             input_layout="DHWC")
            volume = TensorBundle({"image": ops.ones((4, 8, 8, 1))})
            smoothed = blur_volume(volume)["image"]
    """

    def __init__(
        self,
        keys: Sequence[str] | str,
        sigma_range: float | tuple[float, float],
        prob: float = 0.1,
        channel_wise: bool = False,
        *,
        axis_wise: bool = False,
        channel_prob: float = 1.0,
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
        if not 0 <= channel_prob <= 1:
            raise ValueError("`channel_prob` must be in the range [0, 1].")
        self.channel_prob = channel_prob
        self.channel_wise = channel_wise
        self.sigma_range = _validate_nonnegative_range(sigma_range, "sigma_range")
        self.axis_wise = axis_wise
        self._radius = floor(4 * self.sigma_range[1] + 0.5)

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        """Apply independently sampled Gaussian blurs to selected images."""
        present = [key for key in self.keys if key in bundle.data]
        if not self.allow_missing_keys and len(present) != len(self.keys):
            missing = next(key for key in self.keys if key not in bundle.data)
            raise KeyError(f"Key {missing!r} not found in input data.")
        applied = False
        if present and self.prob > 0 and self.channel_prob > 0 and self._radius:
            reference = bundle[present[0]]
            batch_size = ops.shape(reference)[0] if self.layout_info.batched else 1
            shape = (batch_size, 1)
            apply_mask = (
                ops.ones(shape, dtype="bool")
                if self.prob == 1
                else self.random_uniform(shape=shape) < self.prob
            )
            for key in present:
                bundle[key], active = self._transform_tensor(bundle[key], apply_mask)
                applied = ops.logical_or(applied, ops.any(active))
        return self.record_random_transform(
            bundle, params={"keys": present, "input_layout": self.input_layout}, applied=applied
        )

    def _transform_tensor(self, tensor: Any, apply_mask: Any) -> tuple[Any, Any]:
        image, added_batch = ensure_batch_axis_for_layout(tensor, input_layout=self.input_layout)
        dtype = ops.dtype(image)
        if dtype not in {"float16", "bfloat16", "float32", "float64"}:
            raise TypeError(f"RandomGaussianBlur requires floating-point images; got {dtype}.")
        batch, channels = ops.shape(image)[0], ops.shape(image)[-1]
        if self.channel_prob != 1:
            apply_mask = apply_mask & (
                self.random_uniform(shape=(batch, channels)) < self.channel_prob
            )
        work = ops.cast(image, "float32") if dtype in {"float16", "bfloat16"} else image
        spatial_rank = self.layout_info.spatial_rank
        shape = (batch, channels if self.channel_wise else 1, spatial_rank if self.axis_wise else 1)
        low, high = self.sigma_range
        if low == high:
            sigmas = ops.full(shape, low, dtype=ops.dtype(work))
        else:
            sigmas = self.random_uniform(
                shape=shape, minval=low, maxval=high, dtype=ops.dtype(work)
            )

        def blur() -> Any:
            result = work
            for axis in range(1, spatial_rank + 1):
                result = _blur_axis(
                    result, sigmas[..., axis - 1 if self.axis_wise else 0], axis, self._radius
                )
            return result

        if self.prob == 1 and self.channel_prob == 1:
            output = ops.cast(blur(), dtype)
        else:
            changed = ops.cond(ops.any(apply_mask), blur, lambda: work)
            mask = _reshape_batch_channel_values(apply_mask, len(image.shape))
            output = ops.where(mask, ops.cast(changed, dtype), image)
        return restore_from_batch_axis(output, added_batch), apply_mask


def _blur_axis(image: Any, sigma: Any, axis: int, radius: int) -> Any:
    taps = ops.arange(-radius, radius + 1, dtype="int32")
    distances = ops.cast(taps, ops.dtype(image))
    safe_sigma = ops.where(sigma > 0, sigma, 1.0)[..., None]
    weights = ops.exp(-0.5 * ops.square(distances / safe_sigma))
    support = ops.floor(4 * sigma + 0.5)[..., None]
    weights = ops.where(ops.abs(distances) <= support, weights, 0.0)
    weights = weights / ops.sum(weights, axis=-1, keepdims=True)

    size = ops.shape(image)[axis]
    grid = ops.arange(size, dtype="int32")
    # Periodic reflection also handles kernels wider than the input axis.
    period = ops.maximum(2 * (size - 1), 1)

    def add_tap(index: Any, output: Any) -> Any:
        reflected = (grid + index - radius) % period
        coords = ops.minimum(reflected, period - reflected)
        weight = ops.take(weights, index, axis=-1)
        return output + ops.take(image, coords, axis=axis) * _reshape_batch_channel_values(
            weight, len(image.shape)
        )

    return ops.fori_loop(0, 2 * radius + 1, add_tap, ops.zeros_like(image))
