"""JAX-specific decoder kernels for nnU-Net."""

from typing import Any


def _padded_conv3d_transpose(image: Any, kernel: Any, bias: Any) -> Any:
    """Upsample an NDHWC tensor with a 2x2x2 kernel and stride, using SAME padding."""
    from jax import lax
    from jax import numpy as jnp

    # Work around jax-ml/jax#31662. Remove this path once an upstream fix is
    # verified on our 3D decoder shapes; explicit padding can otherwise cost memory.
    kernel, bias = kernel.astype(image.dtype), bias.astype(image.dtype)
    interior = ((0, 0, 1),) * 3
    expanded = lax.pad(image, jnp.zeros((), image.dtype), ((0, 0, 0), *interior, (0, 0, 0)))
    result = lax.conv_general_dilated(
        expanded,
        jnp.flip(kernel, axis=(0, 1, 2)).swapaxes(-1, -2),
        window_strides=(1, 1, 1),
        padding=((1, 1),) * 3,
        dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
    )
    return result + bias.reshape((1, 1, 1, 1, -1))
