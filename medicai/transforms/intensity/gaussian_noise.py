from math import isfinite
from numbers import Real
from typing import Any, Sequence

import keras
from keras import ops

from ..base import KeyedTransform
from ..tensor_bundle import TensorBundle
from ..utils import resolve_input_layout, validate_tensor_matches_layout


class GaussianNoise(KeyedTransform):
    """Add zero-mean Gaussian noise at a fixed strength on every call.

    Noise values are sampled independently for every voxel. The transform does
    not sample an apply decision or a noise level. Values are not clipped, and
    the output preserves the input's shape and floating-point dtype.

    Args:
        keys: Image keys to process. Unselected labels are left unchanged.
        stddev: Fixed, nonnegative standard deviation in the input's intensity
            units, not variance. Zero leaves the image unchanged.
        input_layout: ``HWC``, ``DHWC``, ``BHWC``, or ``BDHWC``.
        seed: Integer seed or ``keras.random.SeedGenerator``. A seed reproduces
            the sequence across instances; each call draws new values. Supply
            a seed when using JAX JIT.
        allow_missing_keys: Skip requested keys that are absent instead of raising.

    Example:
        .. code-block:: python

            from keras import ops
            from medicai.transforms import GaussianNoise, TensorBundle

            add_noise = GaussianNoise("image", stddev=0.1, input_layout="HWC", seed=7)
            result = add_noise({"image": ops.zeros((32, 32, 1))})

            add_volume_noise = GaussianNoise("image", stddev=0.05, input_layout="DHWC")
            volume = TensorBundle({"image": ops.zeros((8, 32, 32, 1))})
            noisy = add_volume_noise(volume)["image"]
    """

    def __init__(
        self,
        keys: Sequence[str] | str,
        stddev: float,
        *,
        input_layout: str,
        seed: int | keras.random.SeedGenerator | None = None,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys=keys, allow_missing_keys=allow_missing_keys)
        if (
            isinstance(stddev, bool)
            or not isinstance(stddev, Real)
            or not isfinite(stddev)
            or stddev < 0
        ):
            raise ValueError("`stddev` must be a finite, nonnegative number.")
        self.stddev = float(stddev)
        self.input_layout = resolve_input_layout(
            input_layout=input_layout, transform_name=type(self).__name__
        )
        if seed is not None and not isinstance(seed, keras.random.SeedGenerator):
            seed = keras.random.SeedGenerator(seed)
        self.seed_generator = seed

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        """Add noise to selected image tensors and record the operation."""
        keys = self.apply_to_present_keys(bundle, lambda tensor, _: self.transform_tensor(tensor))
        applied = bool(keys) and self.stddev > 0
        bundle.push_transform(
            self.build_trace_entry(
                params={"keys": keys, "stddev": self.stddev, "input_layout": self.input_layout},
                applied=applied,
                random=applied,
            )
        )
        return bundle

    def transform_tensor(self, tensor: Any) -> Any:
        """Add fixed-strength noise to an image in the configured layout."""
        validate_tensor_matches_layout(
            tensor, self.input_layout, transform_name=type(self).__name__
        )
        dtype = ops.dtype(tensor)
        if dtype not in {"float16", "bfloat16", "float32", "float64"}:
            raise TypeError(f"GaussianNoise requires floating-point images; got {dtype}.")
        if self.stddev == 0:
            return tensor
        work = ops.cast(tensor, "float32") if dtype in {"float16", "bfloat16"} else tensor
        noise = keras.random.normal(
            ops.shape(work), stddev=self.stddev, dtype=ops.dtype(work), seed=self.seed_generator
        )
        return ops.cast(work + noise, dtype)
