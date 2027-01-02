"""Backend-independent activation proxies for nnU-Net architectures."""

from collections.abc import Sequence
from math import prod


def count_conv_activations(
    patch_size: Sequence[int],
    strides: Sequence[Sequence[int]],
    *,
    base_filters: int,
    max_filters: int,
    output_channels: int,
    encoder_blocks_per_stage: Sequence[int] | None = None,
    deep_supervision: bool = True,
) -> int:
    """Count convolution output elements for one patch.

    Count two convolutions per plain encoder stage, or a separate stem and
    the planned residual blocks and shortcuts. The decoder includes
    upsampling, one or two convolutions, and the final segmentation projection.
    With ``deep_supervision``, it also counts auxiliary projections.
    ``strides`` excludes the stride-one stem. This proxy
    does not estimate allocator bytes or peak runtime memory.
    """
    shape = tuple(patch_size)
    stage_volumes = [prod(shape)]
    for stride in strides:
        shape = tuple(size // step for size, step in zip(shape, stride, strict=True))
        stage_volumes.append(prod(shape))
    channels = [min(base_filters * 2**i, max_filters) for i in range(len(stage_volumes))]
    if encoder_blocks_per_stage is None:
        encoder = sum(2 * volume * features for volume, features in zip(stage_volumes, channels))
        decoder_convs = 2
    else:
        encoder = stage_volumes[0] * channels[0]  # Input stem convolution.
        encoder += sum(
            2 * blocks * volume * features
            for blocks, volume, features in zip(
                encoder_blocks_per_stage, stage_volumes, channels, strict=True
            )
        )
        # Match upstream's proxy, which counts the pooled shortcut even without projection.
        encoder += sum(
            stage_volumes[i] * channels[i]
            for i, stride in enumerate(strides, start=1)
            if channels[i] != channels[i - 1] or any(step != 1 for step in stride)
        )
        decoder_convs = 1
    decoder = sum(
        volume * (1 + decoder_convs) * features
        for volume, features in zip(stage_volumes[:-1], channels[:-1])
    )
    projected_volume = sum(stage_volumes[:-1]) if deep_supervision else stage_volumes[0]
    return encoder + decoder + projected_volume * output_channels


def conv_activation_budget(spatial_dims: int, gpu_gb: float, mixed_precision: bool) -> float:
    """Scale the upstream rank-specific reference to one batch at the target budget."""
    # Reference feature-map counts at 8 GiB, multiplied by their reference batch sizes.
    reference = {2: 85_000_000 * 12, 3: 560_000_000 * 2}[spatial_dims]
    return reference * (gpu_gb / 8.0) * (1.0 if mixed_precision else 0.5)
