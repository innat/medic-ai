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
from medicai.transforms.utils import _validate_nonnegative_range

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
        ("inverted_gamma", RandomGamma, config.p_inverted_gamma, {**gamma, "invert_image": True}),
        ("gamma", RandomGamma, config.p_gamma, {**gamma, "invert_image": False}),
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
