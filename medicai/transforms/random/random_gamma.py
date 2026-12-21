from typing import Any, Sequence

import keras
from keras import ops

from ._image_augmentation import _RandomImageAugmentation, _validate_range


class RandomGamma(_RandomImageAugmentation):
    """Randomly adjust image contrast with a power-law gamma curve.

    Each channel is mapped to its own observed intensity range, so negative
    inputs are supported without assuming an image is in ``[0, 1]``. The
    result is mapped back to the original range before optional mean and
    standard deviation restoration. Constant channels are unchanged.

    Args:
        keys: Image keys to augment.
        gamma_range: Positive exponent or ordered range of exponents. One is identity.
        prob: Probability of augmentation per sample.
        channel_wise: Draw separate exponents for each channel.
        invert_image: Apply the curve in the reversed intensity direction,
            then reverse that direction again. Does not flip spatial axes.
        retain_stats: Restore each channel's original spatial mean and standard
            deviation after applying the curve. This may exceed the original range.
        sampling: ``"uniform"`` or ``"balanced"``. Balanced sampling chooses
            either side of one with equal probability for ranges that straddle one.
        channel_prob: Probability of augmenting each channel of a selected sample.
        input_layout: ``HWC``, ``DHWC``, ``BHWC``, or ``BDHWC``. Output preserves
            shape and floating-point dtype.
        seed: Integer seed or ``keras.random.SeedGenerator``. Set a seed for JAX JIT.
        allow_missing_keys: Skip requested keys that are absent instead of raising.

    Example:
        .. code-block:: python

            from keras import ops
            from medicai.transforms import RandomGamma, TensorBundle

            adjust = RandomGamma("image", (0.7, 1.5), prob=1.0,
                                 input_layout="HWC", seed=7)
            image = ops.reshape(ops.linspace(-2.0, 2.0, 64), (8, 8, 1))
            result = adjust({"image": image})

            adjust_volume = RandomGamma("image", 1.4, prob=1.0, retain_stats=True,
                                        input_layout="DHWC")
            volume = TensorBundle({"image": ops.stack([image, image])})
            adjusted = adjust_volume(volume)["image"]
    """

    def __init__(
        self,
        keys: Sequence[str] | str,
        gamma_range: float | tuple[float, float],
        prob: float = 0.1,
        channel_wise: bool = False,
        *,
        invert_image: bool = False,
        retain_stats: bool = False,
        sampling: str = "uniform",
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
        self.gamma_range = _validate_range(gamma_range, "gamma_range", positive=True)
        if sampling not in ("uniform", "balanced"):
            raise ValueError("`sampling` must be 'uniform' or 'balanced'.")
        self.invert_image = invert_image
        self.retain_stats = retain_stats
        self.sampling = sampling

    def _augment(self, image: Any, active: Any) -> Any:
        if self.gamma_range == (1.0, 1.0):
            return image
        exponent = self._sample_range(
            self.gamma_range,
            self._strength_shape(image),
            ops.dtype(image),
            balanced=self.sampling == "balanced",
        )
        exponent = self._broadcast_channels(exponent, image)
        spatial = tuple(range(1, len(image.shape) - 1))
        low = ops.min(image, axis=spatial, keepdims=True)
        span = ops.max(image, axis=spatial, keepdims=True) - low
        normalized = ops.clip((image - low) / ops.where(span > 0, span, 1.0), 0, 1)
        curve = (
            1 - ops.power(1 - normalized, exponent)
            if self.invert_image
            else ops.power(normalized, exponent)
        )
        result = low + span * curve
        if self.retain_stats:
            # Use normalized coordinates for statistics to avoid losing small intensity ranges.
            source_mean = ops.mean(normalized, axis=spatial, keepdims=True)
            source_std = ops.std(normalized, axis=spatial, keepdims=True)
            curve_mean = ops.mean(curve, axis=spatial, keepdims=True)
            curve_std = ops.std(curve, axis=spatial, keepdims=True)
            restored = (curve - curve_mean) * (
                source_std / ops.where(curve_std > 0, curve_std, 1.0)
            )
            result = ops.where(curve_std > 0, low + span * (restored + source_mean), image)
        return ops.where((span > 0) & (exponent != 1), result, image)
