from numbers import Real
from typing import Any, Sequence

from keras import ops

from ..base import KeyedTransform
from ..tensor_bundle import TensorBundle
from ..utils import (
    _validate_nonnegative_range,
    resolve_input_layout,
    validate_tensor_matches_layout,
)


def _multiply_intensity(image: Any, factor: Any) -> Any:
    dtype = ops.dtype(image)
    if dtype not in {"float16", "bfloat16", "float32", "float64"}:
        raise TypeError(f"Intensity scaling requires floating-point images; got {dtype}.")
    work = ops.cast(image, "float32") if dtype in {"float16", "bfloat16"} else image
    multiplier = factor if isinstance(factor, Real) else ops.cast(factor, ops.dtype(work))
    return ops.cast(work * multiplier, dtype)


class ScaleIntensity(KeyedTransform):
    """Multiply selected floating-point images by fixed positive factors.

    This changes brightness relative to zero: negative values are scaled
    without inverting their sign, and zeros remain zero. Unlike
    ``ScaleIntensityRange``, it does not estimate or remap an intensity range
    and never clips. Output tensors keep their input shapes and dtypes.

    Args:
        keys: Image keys to scale. Unselected labels are left unchanged.
        factor: Positive multiplier or a sequence of positive multipliers,
            one per channel. The same factors are used for every batch item.
            One leaves values unchanged.
        input_layout: ``HWC``, ``DHWC``, ``BHWC``, or ``BDHWC``.
        allow_missing_keys: Skip requested keys that are absent instead of raising.

    Raises:
        ValueError: If factors are not positive and finite, or a factor sequence
            has a different number of entries than the image has channels.
        TypeError: If a selected image is not floating-point.

    Examples:
        .. code-block:: python

            from keras import ops
            from medicai.transforms import ScaleIntensity, TensorBundle

            scale = ScaleIntensity("image", 1.2, input_layout="HWC")
            result = scale({"image": ops.ones((16, 16, 1))})

            volume = TensorBundle({"image": ops.ones((4, 16, 16, 2))})
            scale_modalities = ScaleIntensity("image", (0.8, 1.2), input_layout="DHWC")
            scaled = scale_modalities(volume)["image"]
    """

    def __init__(
        self,
        keys: Sequence[str] | str,
        factor: float | Sequence[float],
        *,
        input_layout: str,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys=keys, allow_missing_keys=allow_missing_keys)
        if isinstance(factor, Sequence) and not isinstance(factor, (str, bytes)):
            if not factor or any(not isinstance(x, Real) for x in factor):
                raise ValueError("`factor` must contain one numeric multiplier per channel.")
            self.factor = tuple(
                _validate_nonnegative_range(x, "factor", positive=True)[0] for x in factor
            )
        else:
            self.factor = _validate_nonnegative_range(factor, "factor", positive=True)[0]
        self.input_layout = resolve_input_layout(
            input_layout=input_layout, transform_name=type(self).__name__
        )

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        """Scale the configured image keys and record the applied factors."""
        keys = self.apply_to_present_keys(bundle, lambda tensor, _: self.scale_tensor(tensor))
        bundle.push_transform(
            self.build_trace_entry(
                params={"keys": keys, "factor": self.factor, "input_layout": self.input_layout},
                applied=bool(keys),
            )
        )
        return bundle

    def scale_tensor(self, tensor: Any) -> Any:
        """Multiply a single image tensor using the configured factor and layout."""
        validate_tensor_matches_layout(
            tensor, self.input_layout, transform_name=type(self).__name__
        )
        factor = self.factor
        if isinstance(factor, tuple):
            channels = tensor.shape[-1]
            if channels is not None and channels != len(factor):
                raise ValueError(f"Expected {channels} channel factors, received {len(factor)}.")
            dtype = "float64" if ops.dtype(tensor) == "float64" else "float32"
            factor = ops.reshape(
                ops.convert_to_tensor(factor, dtype=dtype), (ops.shape(tensor)[-1],)
            )
        return _multiply_intensity(tensor, factor)
