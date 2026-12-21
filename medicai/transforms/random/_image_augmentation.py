from math import isfinite
from numbers import Real
from typing import Any, Sequence

import keras
from keras import ops

from ..base import KeyedTransform, RandomTransform
from ..tensor_bundle import TensorBundle
from ..utils import ensure_batch_axis_for_layout, resolve_input_layout, restore_from_batch_axis

_FLOAT_DTYPES = {"float16", "bfloat16", "float32", "float64"}


def _validate_range(
    value: float | tuple[float, float], name: str, *, positive: bool = False
) -> tuple[float, float]:
    bounds = value if isinstance(value, (tuple, list)) else (value, value)
    if len(bounds) != 2 or any(
        isinstance(bound, bool) or not isinstance(bound, Real) or not isfinite(bound)
        for bound in bounds
    ):
        raise ValueError(f"`{name}` must be a finite number or a pair of finite bounds.")
    low, high = bounds
    if low > high or low < 0 or (positive and low == 0):
        domain = "positive" if positive else "nonnegative"
        raise ValueError(f"`{name}` must have ordered, {domain} bounds.")
    return float(low), float(high)


class _RandomImageAugmentation(RandomTransform, KeyedTransform):
    """Share keyed image validation and seeded batch/channel masks."""

    def __init__(
        self,
        keys: Sequence[str] | str,
        *,
        prob: float,
        channel_wise: bool,
        channel_prob: float,
        input_layout: str,
        seed: int | keras.random.SeedGenerator | None,
        allow_missing_keys: bool,
    ) -> None:
        RandomTransform.__init__(self, prob=prob, seed=seed)
        KeyedTransform.__init__(self, keys=keys, allow_missing_keys=allow_missing_keys)
        if not 0.0 <= channel_prob <= 1.0:
            raise ValueError("`channel_prob` must be in the range [0, 1].")
        self.channel_wise = channel_wise
        self.channel_prob = channel_prob
        self.input_layout = resolve_input_layout(
            input_layout=input_layout, transform_name=type(self).__name__
        )

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        """Augment selected images while leaving unselected data and metadata intact."""
        present = self.iter_present_keys(bundle)
        active_for_sample, applied = None, False
        for key in present:
            tensor = bundle[key]
            image, added_batch = ensure_batch_axis_for_layout(
                tensor, input_layout=self.input_layout
            )
            dtype = ops.dtype(image)
            if dtype not in _FLOAT_DTYPES:
                raise TypeError(
                    f"{type(self).__name__} requires floating-point images; got {dtype}."
                )
            if self.channel_prob == 0 or self.prob == 0:
                continue
            batch, channels = ops.shape(image)[0], ops.shape(image)[-1]
            if active_for_sample is None:
                active_for_sample = (
                    ops.ones((batch, 1), dtype="bool")
                    if self.prob == 1
                    else self.random_uniform(shape=(batch, 1)) < self.prob
                )
            active = active_for_sample
            if self.channel_prob != 1:
                active = active & (self.random_uniform(shape=(batch, channels)) < self.channel_prob)
            work = ops.cast(image, "float32") if dtype in {"float16", "bfloat16"} else image
            changed = self._augment(work, active)
            mask = self._broadcast_channels(active, image)
            selected = ops.where(mask, ops.cast(changed, dtype), image)
            bundle[key] = restore_from_batch_axis(selected, added_batch)
            applied = ops.logical_or(applied, ops.any(active))
        return self.record_random_transform(
            bundle, params={"keys": present, "input_layout": self.input_layout}, applied=applied
        )

    def _strength_shape(self, image: Any) -> tuple[Any, Any]:
        shape = ops.shape(image)
        return shape[0], shape[-1] if self.channel_wise else 1

    def _sample_range(
        self, bounds: tuple[float, float], shape: tuple, dtype: str, *, balanced: bool = False
    ) -> Any:
        low, high = bounds
        if low == high:
            return ops.full(shape, low, dtype=dtype)
        draws = self.random_uniform(shape=shape, dtype=dtype)
        if balanced and low < 1.0 < high:
            return ops.where(
                draws < 0.5, low + 2 * draws * (1 - low), 1 + (2 * draws - 1) * (high - 1)
            )
        return low + draws * (high - low)

    @staticmethod
    def _broadcast_channels(values: Any, image: Any) -> Any:
        shape = ops.shape(values)
        return ops.reshape(values, (shape[0], *([1] * (len(image.shape) - 2)), shape[-1]))

    def _augment(self, image: Any, active: Any) -> Any:
        raise NotImplementedError
