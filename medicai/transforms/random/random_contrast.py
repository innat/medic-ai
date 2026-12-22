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


class RandomContrast(RandomTransform):
    """Randomly scale image intensities around each channel's spatial mean.

    For an intensity ``x``, channel mean ``m``, and factor ``f``, the output
    is ``m + f * (x - m)`` before optional clipping. Unlike ``RandomGamma``,
    this is a linear adjustment and does not remap intensities to ``[0, 1]``.
    It accepts signed floating-point images and preserves their shape and dtype.
    The mean and clipping bounds are measured separately for each sample and
    channel, including any background pixels present in that tensor.

    Args:
        keys: Image keys to augment. Unselected labels and other data are unchanged.
        factor_range: A nonnegative factor or an ordered pair of factors. A
            factor of zero gives a constant image at the channel mean, one is
            identity, and factors greater than one increase contrast.
        prob: Probability of augmentation per sample, shared across selected keys.
        channel_wise: Draw independent factors for each channel of a tensor.
            If ``False``, channels share a factor but not their means or bounds.
        preserve_range: Clip to each channel's original minimum and maximum.
            Clipping can change the mean when the factor exceeds one.
        sampling: ``"uniform"`` or ``"balanced"``. For an interval that strictly
            straddles one, balanced sampling assigns equal probability to
            decreasing and increasing contrast, as in nnU-Net.
        channel_prob: Probability of augmenting each channel of a selected sample.
        input_layout: ``HWC``, ``DHWC``, ``BHWC``, or ``BDHWC``.
        seed: Integer seed or ``keras.random.SeedGenerator``. Set a seed for JAX JIT.
        allow_missing_keys: Skip requested keys that are absent instead of raising.

    Examples:
        .. code-block:: python

            from keras import ops
            from medicai.transforms import RandomContrast, TensorBundle

            image = ops.reshape(ops.linspace(-2.0, 2.0, 64), (8, 8, 1))
            adjust = RandomContrast("image", 0.8, prob=1.0, input_layout="HWC")
            result = adjust({"image": image})

            volume = TensorBundle({"image": ops.stack([image, image])})
            augment = RandomContrast(
                "image", (0.75, 1.25), prob=0.15, channel_wise=True,
                sampling="balanced", input_layout="DHWC", seed=7,
            )
            adjusted = augment(volume)["image"]
    """

    def __init__(
        self,
        keys: Sequence[str] | str,
        factor_range: float | tuple[float, float],
        prob: float = 0.1,
        channel_wise: bool = False,
        *,
        preserve_range: bool = True,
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
        self.factor_range = _validate_nonnegative_range(factor_range, "factor_range")
        if not 0 <= channel_prob <= 1:
            raise ValueError("`channel_prob` must be in the range [0, 1].")
        if sampling not in ("uniform", "balanced"):
            raise ValueError("`sampling` must be 'uniform' or 'balanced'.")
        self.channel_prob = channel_prob
        self.channel_wise = channel_wise
        self.preserve_range = preserve_range
        self.sampling = sampling

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        """Apply random contrast adjustment to selected image tensors."""
        present = [key for key in self.keys if key in bundle.data]
        if not self.allow_missing_keys and len(present) != len(self.keys):
            missing = next(key for key in self.keys if key not in bundle.data)
            raise KeyError(f"Key {missing!r} not found in input data.")
        applied = False
        if present and self.prob > 0 and self.channel_prob > 0 and self.factor_range != (1.0, 1.0):
            batch_size = ops.shape(bundle[present[0]])[0] if self.layout_info.batched else 1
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

    def _sample_factors(self, shape: tuple, dtype: str) -> Any:
        low, high = self.factor_range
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
            raise TypeError(f"RandomContrast requires floating-point images; got {dtype}.")
        batch, channels = ops.shape(image)[0], ops.shape(image)[-1]
        if self.channel_prob != 1:
            apply_mask = apply_mask & (
                self.random_uniform(shape=(batch, channels)) < self.channel_prob
            )
        work = ops.cast(image, "float32") if dtype in {"float16", "bfloat16"} else image
        factors = self._sample_factors(
            (batch, channels if self.channel_wise else 1), ops.dtype(work)
        )
        factors = _reshape_batch_channel_values(factors, len(work.shape))
        mask = _reshape_batch_channel_values(apply_mask, len(work.shape))
        adjusted = self._adjust_contrast(work, factors)
        result = ops.where(mask & (factors != 1), ops.cast(adjusted, dtype), image)
        return restore_from_batch_axis(result, added_batch), apply_mask

    def _adjust_contrast(self, image: Any, factors: Any) -> Any:
        spatial = tuple(range(1, len(image.shape) - 1))
        # Center relative to a voxel first so constant channels stay exactly constant.
        anchor = image[(slice(None), *([slice(0, 1)] * len(spatial)), slice(None))]
        centered = image - anchor
        deviation = centered - ops.mean(centered, axis=spatial, keepdims=True)
        result = image + (factors - 1) * deviation
        if self.preserve_range:
            low = ops.min(image, axis=spatial, keepdims=True)
            high = ops.max(image, axis=spatial, keepdims=True)
            result = ops.clip(result, low, high)
        return result
