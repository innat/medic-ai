from typing import Any, Sequence

import keras
from keras import ops

from ..base import RandomTransform, _normalize_keys
from ..intensity.scale_intensity import _multiply_intensity
from ..tensor_bundle import TensorBundle
from ..utils import (
    _reshape_batch_channel_values,
    _validate_nonnegative_range,
    ensure_batch_axis_for_layout,
    get_input_layout_info,
    resolve_input_layout,
    restore_from_batch_axis,
)


class RandomScaleIntensity(RandomTransform):
    """Randomly multiply image intensities to augment brightness.

    Multiplication is relative to zero, not to the image mean. Negative and
    positive intensities retain their sign, and zeros remain zero. Values are
    not clipped or remapped. Images retain their shapes and floating-point dtypes.

    Args:
        keys: Image keys to augment. Unselected data, such as labels, is unchanged.
        factor_range: A positive multiplier or an ordered pair of positive
            bounds. Values below one reduce magnitudes; values above one increase them.
        prob: Probability of augmentation per sample, shared across selected keys.
        channel_wise: Draw a separate multiplier for each channel in a tensor.
        sampling: ``"uniform"`` or ``"balanced"``. If the range strictly
            straddles one, balanced sampling assigns equal probability to
            drawing below and above one, as in the nnU-Net brightness recipe.
        channel_prob: Probability of augmenting each channel of a selected sample.
        input_layout: ``HWC``, ``DHWC``, ``BHWC``, or ``BDHWC``.
        seed: Integer seed or ``keras.random.SeedGenerator``. Set a seed for JAX JIT.
        allow_missing_keys: Skip requested keys that are absent instead of raising.

    Examples:
        .. code-block:: python

            from keras import ops
            from medicai.transforms import RandomScaleIntensity, TensorBundle

            scale = RandomScaleIntensity("image", (0.8, 1.2), input_layout="HWC", seed=7)
            result = scale({"image": ops.ones((16, 16, 1))})

            volume = TensorBundle({"image": ops.ones((4, 16, 16, 2))})
            brightness = RandomScaleIntensity(
                "image", (0.75, 1.25), prob=0.15, channel_wise=True,
                sampling="balanced", input_layout="DHWC", seed=8,
            )
            augmented = brightness(volume)["image"]
    """

    def __init__(
        self,
        keys: Sequence[str] | str,
        factor_range: float | tuple[float, float],
        prob: float = 0.1,
        channel_wise: bool = False,
        *,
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
        self.factor_range = _validate_nonnegative_range(factor_range, "factor_range", positive=True)
        if not 0 <= channel_prob <= 1:
            raise ValueError("`channel_prob` must be in the range [0, 1].")
        if sampling not in ("uniform", "balanced"):
            raise ValueError("`sampling` must be 'uniform' or 'balanced'.")
        self.channel_prob = channel_prob
        self.channel_wise = channel_wise
        self.sampling = sampling

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        """Apply randomly sampled brightness multipliers to selected images."""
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
            bundle,
            params={
                "keys": present,
                "factor_range": self.factor_range,
                "input_layout": self.input_layout,
            },
            applied=applied,
            kernel="ScaleIntensity",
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
        batch, channels = ops.shape(image)[0], ops.shape(image)[-1]
        if self.channel_prob != 1:
            apply_mask = apply_mask & (
                self.random_uniform(shape=(batch, channels)) < self.channel_prob
            )
        dtype = "float64" if ops.dtype(image) == "float64" else "float32"
        factors = self._sample_factors((batch, channels if self.channel_wise else 1), dtype)
        factors = _reshape_batch_channel_values(
            ops.where(apply_mask, factors, 1.0), len(image.shape)
        )
        result = _multiply_intensity(image, factors)
        return restore_from_batch_axis(result, added_batch), apply_mask
