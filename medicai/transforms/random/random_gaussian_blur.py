from math import floor
from typing import Any, Sequence

import keras
from keras import ops

from ._image_augmentation import _RandomImageAugmentation, _validate_range


class RandomGaussianBlur(_RandomImageAugmentation):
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
        super().__init__(
            keys,
            prob=prob,
            channel_wise=channel_wise,
            channel_prob=channel_prob,
            input_layout=input_layout,
            seed=seed,
            allow_missing_keys=allow_missing_keys,
        )
        self.sigma_range = _validate_range(sigma_range, "sigma_range")
        self.axis_wise = axis_wise
        self._radius = floor(4 * self.sigma_range[1] + 0.5)

    def _augment(self, image: Any, active: Any) -> Any:
        if self._radius == 0:
            return image
        spatial_rank = len(image.shape) - 2
        sigma = self._sample_range(
            self.sigma_range,
            (*self._strength_shape(image), spatial_rank if self.axis_wise else 1),
            ops.dtype(image),
        )

        def blur() -> Any:
            result = image
            for axis in range(1, spatial_rank + 1):
                result = _blur_axis(
                    result, sigma[..., axis - 1 if self.axis_wise else 0], axis, self._radius
                )
            return result

        if self.prob == 1 and self.channel_prob == 1:
            return blur()
        return ops.cond(ops.any(active), blur, lambda: image)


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
        return output + ops.take(image, coords, axis=axis) * (
            _RandomImageAugmentation._broadcast_channels(weight, image)
        )

    return ops.fori_loop(0, 2 * radius + 1, add_tap, ops.zeros_like(image))
