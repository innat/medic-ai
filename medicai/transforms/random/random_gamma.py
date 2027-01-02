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


class RandomGamma(RandomTransform):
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
        self.gamma_range = _validate_nonnegative_range(gamma_range, "gamma_range", positive=True)
        if sampling not in ("uniform", "balanced"):
            raise ValueError("`sampling` must be 'uniform' or 'balanced'.")
        self.invert_image = invert_image
        self.retain_stats = retain_stats
        self.sampling = sampling

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        """Apply independently sampled gamma corrections to selected images."""
        present = [key for key in self.keys if key in bundle.data]
        if not self.allow_missing_keys and len(present) != len(self.keys):
            missing = next(key for key in self.keys if key not in bundle.data)
            raise KeyError(f"Key {missing!r} not found in input data.")
        applied = False
        if present and self.prob > 0 and self.channel_prob > 0 and self.gamma_range != (1.0, 1.0):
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

    def _sample_exponents(self, shape: tuple, dtype: str) -> Any:
        low, high = self.gamma_range
        if low == high:
            return ops.full(shape, low, dtype=dtype)
        draws = self.random_uniform(shape=shape, dtype=dtype)
        if self.sampling == "balanced" and low < 1 < high:
            return ops.where(
                draws < 0.5, low + 2 * draws * (1 - low), 1 + (2 * draws - 1) * (high - 1)
            )
        return low + draws * (high - low)

    def _transform_tensor(self, tensor: Any, apply_mask: Any) -> tuple[Any, Any]:
        image, added_batch = ensure_batch_axis_for_layout(tensor, input_layout=self.input_layout)
        dtype = ops.dtype(image)
        if dtype not in {"float16", "bfloat16", "float32", "float64"}:
            raise TypeError(f"RandomGamma requires floating-point images; got {dtype}.")
        batch, channels = ops.shape(image)[0], ops.shape(image)[-1]
        if self.channel_prob != 1:
            apply_mask = apply_mask & (
                self.random_uniform(shape=(batch, channels)) < self.channel_prob
            )
        work = ops.cast(image, "float32") if dtype in {"float16", "bfloat16"} else image
        exponents = self._sample_exponents(
            (batch, channels if self.channel_wise else 1), ops.dtype(work)
        )
        exponents = _reshape_batch_channel_values(exponents, len(image.shape))
        mask = _reshape_batch_channel_values(apply_mask, len(image.shape))
        output = ops.where(mask, ops.cast(self._adjust_gamma(work, exponents), dtype), image)
        return restore_from_batch_axis(output, added_batch), apply_mask

    def _adjust_gamma(self, image: Any, exponent: Any) -> Any:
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
