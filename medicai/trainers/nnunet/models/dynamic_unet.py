from medicai.trainers.nnunet.utils.config import NetworkConfig, nnUNetPlan

from .unet import UNet


def build_unet_from_plan(
    plan,
    configuration="3d_fullres",
):
    """
    Build a UNet from a saved plan.

    Parameters
    ----------
    plan          : nnUNetPlan loaded from ``nnunet_plans.json``
    configuration : name of the sub-plan to use

    Returns
    -------
    UNet (not yet compiled; call model.compile() before training)
    """
    return build_unet_from_config(plan.get_configuration(configuration))


def build_unet_from_config(
    cfg: NetworkConfig,
    *,
    # TODO(release-cleanup): Drop the padded decoder experiment and route any
    # retained shuffle optimization internally rather than as a builder option.
    jax_padded_upsampling: bool = False,
    jax_shuffle_upsampling: bool = False,
) -> UNet:
    """
    Build a UNet from a NetworkConfig.

    This is the low-level factory used by ``build_unet_from_plan`` and by
    unit tests.

    Args:
        cfg: Planned network and decoder geometry.
        jax_padded_upsampling: Opt into explicit padding for supported lower
            resolution decoder stages during JAX training only.
        jax_shuffle_upsampling: Opt into projection and shuffle for supported
            stride-two 3D decoder stages during JAX training only.
    """
    conv_kernel_sizes = cfg.conv_kernel_sizes or _derive_conv_kernels(
        cfg.pool_op_kernel_sizes,
        cfg.spatial_dims,
        cfg.n_pooling,
    )

    return UNet(
        spatial_dims=cfg.spatial_dims,
        n_classes=cfg.n_classes,
        n_input_channels=cfg.input_channels,
        n_pooling=cfg.n_pooling,
        base_filters=cfg.base_filters,
        max_filters=cfg.max_filters,
        pool_op_kernel_sizes=cfg.pool_op_kernel_sizes if cfg.pool_op_kernel_sizes else None,
        conv_kernel_sizes=conv_kernel_sizes,
        deep_supervision=cfg.deep_supervision,
        output_activation=cfg.output_activation,
        encoder_blocks_per_stage=cfg.encoder_blocks_per_stage,
        jax_padded_upsampling=jax_padded_upsampling,
        jax_shuffle_upsampling=jax_shuffle_upsampling,
    )


def _derive_conv_kernels(
    pool_op_kernel_sizes,
    spatial_dims,
    n_pooling,
):
    """
    Derive convolution kernel sizes from the pool op kernel sizes.

    Rule: where pool stride is 1 (anisotropic, thick axis), use kernel=1
    in that axis (avoids blurring across slice). Otherwise use kernel=3.
    Applied to each stage (n_pooling + 1 for the bottleneck).
    """
    if not pool_op_kernel_sizes:
        k = [3] * spatial_dims
        return [k] * (n_pooling + 1)

    conv_kernels = []
    for pool_k in pool_op_kernel_sizes:
        # kernel = 3 where we pool (stride=2), kernel = 1 where we don't
        ck = [3 if p >= 2 else 1 for p in pool_k]
        conv_kernels.append(ck)

    # Add bottleneck (use last stage kernel)
    conv_kernels.append(conv_kernels[-1] if conv_kernels else [3] * spatial_dims)

    return conv_kernels
