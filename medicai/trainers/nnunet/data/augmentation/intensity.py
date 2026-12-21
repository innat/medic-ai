from __future__ import annotations

from typing import TYPE_CHECKING, Any

from keras import StatelessScope, ops

from medicai.transforms import (
    RandomContrast,
    RandomGamma,
    RandomGaussianBlur,
    RandomScaleIntensity,
    RandomSimulateLowResolution,
    RandomTransform,
    TensorBundle,
)
from medicai.transforms.utils import (
    _reshape_batch_channel_values,
    _validate_nonnegative_range,
    ensure_batch_axis_for_layout,
    restore_from_batch_axis,
)

if TYPE_CHECKING:
    from .transforms import AugmentationConfig


class _RandomPatchGaussianNoise(RandomTransform):
    """Sample one stddev for all modalities, with independent voxel noise."""

    def __init__(self, stddev_range: tuple[float, float], prob: float, seed: int | None) -> None:
        super().__init__(prob=prob, seed=seed)
        self.stddev_range = _validate_nonnegative_range(stddev_range, "noise_stddev_range")

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        image = bundle["image"]
        active = True if self.prob == 1 else self.sample_should_apply()
        low, high = self.stddev_range
        stddev = low if low == high else self.random_uniform(shape=(), minval=low, maxval=high)

        def add_noise() -> Any:
            noise = self.random_normal(shape=ops.shape(image), dtype=ops.dtype(image))
            return image + stddev * noise

        if self.prob == 1:
            bundle["image"] = add_noise()
        elif self.seed_generator is None:
            bundle["image"] = ops.where(active, add_noise(), image)
        else:
            # Reserve the draw even on skipped patches to preserve the seeded sequence.
            generator = self.seed_generator
            noise_seed = generator.next()

            def apply_with_seed() -> Any:
                # Replay the reserved seed without mutating the outer state in the branch.
                with StatelessScope(state_mapping=[(generator.state, noise_seed)]):
                    return add_noise()

            bundle["image"] = ops.cond(active, apply_with_seed, lambda: image)
        return self.record_random_transform(bundle, params={"keys": ["image"]}, applied=active)


class _RandomPatchGamma(RandomGamma):
    """Skip the gamma correction when no channel is selected."""

    def _transform_tensor(self, tensor: Any, apply_mask: Any) -> tuple[Any, Any]:
        if self.prob == 1 and self.channel_prob == 1:
            return super()._transform_tensor(tensor, apply_mask)

        image, added_batch = ensure_batch_axis_for_layout(tensor, input_layout=self.input_layout)
        dtype = ops.dtype(image)
        if dtype not in {"float16", "bfloat16", "float32", "float64"}:
            raise TypeError(f"RandomGamma requires floating-point images; got {dtype}.")
        batch, channels = ops.shape(image)[0], ops.shape(image)[-1]
        if self.channel_prob != 1:
            apply_mask = apply_mask & (
                self.random_uniform(shape=(batch, channels)) < self.channel_prob
            )
        # Sample even on skipped patches so the seed advances as in RandomGamma.
        work_dtype = "float32" if dtype in {"float16", "bfloat16"} else dtype
        exponents = self._sample_exponents(
            (batch, channels if self.channel_wise else 1), work_dtype
        )
        exponents = _reshape_batch_channel_values(exponents, len(image.shape))
        mask = _reshape_batch_channel_values(apply_mask, len(image.shape))

        def correct() -> Any:
            corrected = self._adjust_gamma(ops.cast(image, work_dtype), exponents)
            return ops.where(mask, ops.cast(corrected, dtype), image)

        output = ops.cond(ops.any(apply_mask), correct, lambda: image)
        return restore_from_batch_axis(output, added_batch), apply_mask


def _image_transforms(
    config: AugmentationConfig, layout: str, ignored_axes: tuple[int, ...], seed: int | None
) -> tuple[list[RandomTransform], list[dict[str, Any]]]:
    """Build the nnU-Net image-only recipe and its ordered provenance."""
    contrast = {"factor_range": (0.75, 1.25), "channel_wise": True, "sampling": "balanced"}
    gamma = {
        "gamma_range": config.gamma_range,
        "channel_wise": True,
        "retain_stats": True,
        "sampling": "balanced",
    }
    specs = (
        (
            "gaussian_noise",
            _RandomPatchGaussianNoise,
            config.p_noise,
            {"stddev_range": config.noise_stddev_range},
        ),
        (
            "gaussian_blur",
            RandomGaussianBlur,
            config.p_blur,
            {
                "sigma_range": (0.5, 1.0),
                "channel_wise": True,
                "axis_wise": True,
                "channel_prob": 0.5,
            },
        ),
        ("brightness", RandomScaleIntensity, config.p_brightness, contrast),
        ("contrast", RandomContrast, config.p_contrast, {**contrast, "preserve_range": True}),
        (
            "low_resolution",
            RandomSimulateLowResolution,
            config.p_low_resolution,
            {
                "scale_range": (0.5, 1.0),
                "channel_wise": True,
                "axis_wise": False,
                "ignore_axes": ignored_axes,
                "channel_prob": 0.5,
            },
        ),
        (
            "inverted_gamma",
            _RandomPatchGamma,
            config.p_inverted_gamma,
            {**gamma, "invert_image": True},
        ),
        ("gamma", _RandomPatchGamma, config.p_gamma, {**gamma, "invert_image": False}),
    )
    transforms, stages = [], []
    for index, (name, transform, prob, options) in enumerate(specs):
        if not 0 <= prob <= 1:
            raise ValueError(f"The {name} probability must be in [0, 1].")
        if prob == 0:
            continue
        kwargs = {"prob": prob, **options}
        stage_seed = None if seed is None else seed + index
        if transform is _RandomPatchGaussianNoise:
            transforms.append(transform(seed=stage_seed, **kwargs))
        else:
            transforms.append(transform("image", input_layout=layout, seed=stage_seed, **kwargs))
        stages.append({"transform": name, **kwargs})
    return transforms, stages
