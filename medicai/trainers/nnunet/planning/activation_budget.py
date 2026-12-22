"""Backend-independent activation proxy for the plain nnU-Net architecture."""

from collections.abc import Sequence
from math import prod


def _count_conv_activations(
    patch_size: Sequence[int],
    strides: Sequence[Sequence[int]],
    *,
    base_filters: int,
    max_filters: int,
    output_channels: int,
) -> int:
    """Count convolution output elements for one patch with deep supervision.

    The encoder has two convolutions per stage, and the decoder has a
    transposed convolution, two convolutions and a segmentation projection at
    each resolution. ``strides`` excludes the stride-one stem. This is a
    planning proxy, not an estimate of allocator bytes or peak runtime memory.
    """
    shape = tuple(patch_size)
    stage_volumes = [prod(shape)]
    for stride in strides:
        shape = tuple(size // step for size, step in zip(shape, stride, strict=True))
        stage_volumes.append(prod(shape))
    channels = [min(base_filters * 2**i, max_filters) for i in range(len(stage_volumes))]
    encoder = sum(2 * volume * features for volume, features in zip(stage_volumes, channels))
    decoder = sum(
        volume * (3 * features + output_channels)
        for volume, features in zip(stage_volumes[:-1], channels[:-1])
    )
    return encoder + decoder


def _conv_activation_budget(spatial_dims: int, gpu_gb: float, mixed_precision: bool) -> float:
    """Scale the upstream rank-specific reference to one batch at the target budget."""
    # Reference feature-map counts at 8 GiB, multiplied by their reference batch sizes.
    reference = {2: 85_000_000 * 12, 3: 560_000_000 * 2}[spatial_dims]
    return reference * (gpu_gb / 8.0) * (1.0 if mixed_precision else 0.5)
