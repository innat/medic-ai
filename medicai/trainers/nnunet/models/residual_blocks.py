"""Residual encoder stages for the nnU-Net ResEnc presets."""

from collections.abc import Sequence
from typing import Any

from keras import layers

from medicai.utils.model_utils import get_pooling_layer

from .blocks import ConvNormAct


class _ResidualBlock(layers.Layer):
    """ResNet-D block with pooled shortcuts and optional channel projection."""

    def __init__(
        self,
        in_filters: int,
        filters: int,
        kernel: Sequence[int],
        stride: Sequence[int],
        spatial_dims: int,
        negative_slope: float,
        *,
        name: str,
    ) -> None:
        super().__init__(name=name)
        shared = dict(spatial_dims=spatial_dims, affine_norm=True, negative_slope=negative_slope)
        self.conv1 = ConvNormAct(filters, kernel, stride=stride, use_bias=True, **shared)
        self.conv2 = ConvNormAct(filters, kernel, activate=False, use_bias=True, **shared)
        self.pool = (
            get_pooling_layer(
                spatial_dims, "avg", pool_size=stride, strides=stride, padding="valid"
            )
            if any(step != 1 for step in stride)
            else None
        )
        self.projection = (
            ConvNormAct(filters, 1, activate=False, use_bias=False, **shared)
            if in_filters != filters
            else None
        )
        self.activation = layers.LeakyReLU(negative_slope=negative_slope)

    def call(self, x: Any, training: bool | None = None) -> Any:
        shortcut = self.pool(x) if self.pool is not None else x
        if self.projection is not None:
            shortcut = self.projection(shortcut, training=training)
        x = self.conv1(x, training=training)
        return self.activation(self.conv2(x, training=training) + shortcut)


class _ResidualStage(layers.Layer):
    """Apply a planned number of residual blocks with stride on the first."""

    def __init__(
        self,
        in_filters: int,
        filters: int,
        kernel: Sequence[int],
        stride: Sequence[int],
        spatial_dims: int,
        negative_slope: float,
        count: int,
        *,
        name: str,
    ) -> None:
        super().__init__(name=name)
        self.blocks = [
            _ResidualBlock(
                in_filters if index == 0 else filters,
                filters,
                kernel,
                stride if index == 0 else (1,) * spatial_dims,
                spatial_dims,
                negative_slope,
                name=f"block_{index}",
            )
            for index in range(count)
        ]

    def call(self, x: Any, training: bool | None = None) -> Any:
        for block in self.blocks:
            x = block(x, training=training)
        return x
