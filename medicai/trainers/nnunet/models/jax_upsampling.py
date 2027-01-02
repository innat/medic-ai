"""Keras-ops decoder workarounds selected for JAX training."""

from typing import Any

from keras import ops


def padded_conv3d_transpose(image: Any, kernel: Any, bias: Any) -> Any:
    """Upsample an NDHWC tensor with a 2x2x2 kernel and stride, using SAME padding."""
    # TODO(release-cleanup): Rebenchmark native Conv3DTranspose when
    # https://github.com/jax-ml/jax/issues/31662 is fixed. Explicit padding can cost memory.
    _, depth, height, width, in_channels = image.shape
    # Pad each singleton axis on the left, then merge it into its spatial axis.
    # The size-2 SAME convolution adds the matching right boundary padding.
    expanded = ops.reshape(image, (-1, depth, 1, height, 1, width, 1, in_channels))
    expanded = ops.pad(expanded, ((0, 0),) + ((0, 0), (1, 0)) * 3 + ((0, 0),))
    expanded = ops.reshape(expanded, (-1, 2 * depth, 2 * height, 2 * width, in_channels))
    kernel = ops.cast(kernel, image.dtype)
    result = ops.conv(
        expanded,
        ops.swapaxes(ops.flip(kernel, axis=(0, 1, 2)), -1, -2),
        padding="same",
        data_format="channels_last",
    )
    return result + ops.cast(bias, image.dtype)


def shuffle_conv3d_transpose(image: Any, kernel: Any, bias: Any) -> Any:
    """Project eight disjoint output voxels per input voxel, then interleave them."""
    # TODO(release-cleanup): Rebenchmark native Conv3DTranspose backward on
    # nnU-Net decoder shapes when https://github.com/jax-ml/jax/issues/31662 is fixed.
    _, depth, height, width, in_channels = image.shape
    out_channels = bias.shape[0]
    # Kernel and stride both equal 2 on each axis, so output blocks do not
    # overlap. Project with the existing Keras kernel and interleave those blocks.
    projection = ops.transpose(ops.cast(kernel, image.dtype), (4, 0, 1, 2, 3))
    projection = ops.reshape(projection, (in_channels, 8 * out_channels))
    voxels = ops.matmul(image, projection)
    voxels = ops.reshape(voxels, (-1, depth, height, width, 2, 2, 2, out_channels))
    voxels = ops.transpose(voxels, (0, 1, 4, 2, 5, 3, 6, 7))
    result = ops.reshape(voxels, (-1, 2 * depth, 2 * height, 2 * width, out_channels))
    return result + ops.cast(bias, image.dtype)
