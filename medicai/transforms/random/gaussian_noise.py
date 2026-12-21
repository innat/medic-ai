from typing import Any, Sequence

import keras
from keras import ops

from ._image_augmentation import _RandomImageAugmentation, _validate_range


class GaussianNoise(_RandomImageAugmentation):
    """Randomly add zero-mean Gaussian noise to floating-point images.

    Each selected voxel receives an independent draw. Sharing a noise level
    between channels shares only the standard deviation, not the noise itself.
    Values are not clipped, and the output preserves the input's shape and dtype.

    Args:
        keys: Image keys to augment. Keep labels out of this list.
        stddev_range: Nonnegative noise standard deviation or an ordered pair
            sampled uniformly, in the input's intensity units (not variance).
        prob: Probability of augmentation per sample.
        channel_wise: Sample independent noise levels for each channel.
        channel_prob: Probability of augmenting each channel of a selected sample.
        input_layout: ``HWC``, ``DHWC``, ``BHWC``, or ``BDHWC``.
        seed: Integer seed or ``keras.random.SeedGenerator``. Set a seed for JAX JIT.
        allow_missing_keys: Skip requested keys that are absent instead of raising.

    Example:
        .. code-block:: python

            from keras import ops
            from medicai.transforms import GaussianNoise, TensorBundle

            add_noise = GaussianNoise("image", (0.0, 0.1), prob=1.0,
                                      input_layout="HWC", seed=7)
            result = add_noise({"image": ops.zeros((32, 32, 1))})

            add_volume_noise = GaussianNoise("image", 0.05, prob=1.0,
                                             input_layout="DHWC", seed=8)
            volume = TensorBundle({"image": ops.zeros((8, 32, 32, 1))})
            noisy = add_volume_noise(volume)["image"]
    """

    def __init__(
        self,
        keys: Sequence[str] | str,
        stddev_range: float | tuple[float, float],
        prob: float = 0.1,
        channel_wise: bool = False,
        *,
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
        self.stddev_range = _validate_range(stddev_range, "stddev_range")

    def _augment(self, image: Any, active: Any) -> Any:
        if self.stddev_range[1] == 0:
            return image
        dtype = ops.dtype(image)
        stddev = self._sample_range(self.stddev_range, self._strength_shape(image), dtype)
        noise = self.random_normal(shape=ops.shape(image), dtype=dtype)
        return image + noise * self._broadcast_channels(stddev, image)
