import keras
from keras import layers

from medicai.utils.model_utils import get_conv_layer, get_norm_layer

from .jax_upsampling import padded_conv3d_transpose, shuffle_conv3d_transpose


class ConvNormAct(keras.Layer):
    """
    Conv -> InstanceNorm -> LeakyReLU.

    Parameters
    ----------
    filters     : number of output feature maps
    kernel_size : int or list; per-axis kernel sizes for anisotropy support
    spatial_dims: 2 or 3
    stride      : int or list; stride for the convolution
    dilation    : dilation rate (int)
    negative_slope : LeakyReLU slope (0.01 matches nnU-Net default)
    """

    def __init__(
        self,
        filters,
        kernel_size=3,
        spatial_dims=3,
        stride=1,
        dilation=1,
        negative_slope=0.01,
        use_norm=True,
        activate: bool = True,
        affine_norm: bool = False,
        use_bias: bool | None = None,
        padding: str = "same",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.spatial_dims = spatial_dims
        self.stride = stride
        self.dilation = dilation
        self.negative_slope = negative_slope
        self.use_norm = use_norm
        self.activate = activate
        self.affine_norm = affine_norm
        self.use_bias = use_bias
        self.padding = padding

        self.conv = get_conv_layer(
            spatial_dims=spatial_dims,
            layer_type="conv",
            filters=filters,
            kernel_size=kernel_size,
            strides=stride,
            padding=padding,
            dilation_rate=dilation,
            use_bias=not use_norm if use_bias is None else use_bias,
            kernel_initializer="he_normal",
        )
        self.norm = (
            get_norm_layer("instance", scale=affine_norm, center=affine_norm) if use_norm else None
        )
        self.act = layers.LeakyReLU(negative_slope=negative_slope) if activate else None

    def call(self, x, training=None):
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x, training=training)
        return self.act(x) if self.act is not None else x

    def get_config(self):
        config = super().get_config()
        config.update(
            filters=self.filters,
            kernel_size=self.kernel_size,
            spatial_dims=self.spatial_dims,
            stride=self.stride,
            dilation=self.dilation,
            negative_slope=self.negative_slope,
            use_norm=self.use_norm,
            activate=self.activate,
            affine_norm=self.affine_norm,
            use_bias=self.use_bias,
            padding=self.padding,
        )
        return config


class DoubleConvBlock(keras.Layer):
    """Two biased convolutions with affine instance normalization and activation."""

    def __init__(
        self,
        filters,
        kernel_size=3,
        spatial_dims=3,
        negative_slope=0.01,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.spatial_dims = spatial_dims
        self.negative_slope = negative_slope
        block_options = dict(negative_slope=negative_slope, affine_norm=True, use_bias=True)
        self.conv1 = ConvNormAct(filters, kernel_size, spatial_dims, **block_options)
        self.conv2 = ConvNormAct(filters, kernel_size, spatial_dims, **block_options)

    def call(self, x, training=None):
        x = self.conv1(x, training=training)
        x = self.conv2(x, training=training)
        return x

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            filters=self.filters,
            kernel_size=self.kernel_size,
            spatial_dims=self.spatial_dims,
            negative_slope=self.negative_slope,
        )
        return cfg


class DownBlock(keras.Layer):
    """
    Encoder stage: strided convolution (downsampling) -> ConvNormAct.

    Using strided conv instead of max-pool gives the network more flexibility
    and is what nnU-Net v2 uses by default.

    Parameters
    ----------
    filters      : output feature maps
    kernel_size  : conv kernel size (3 for isotropic, [1,3,3] for anisotropic)
    pool_kernel  : downsampling stride per axis, e.g. [2,2,2] or [1,2,2]
    spatial_dims : 2 or 3
    """

    def __init__(
        self,
        filters,
        kernel_size=3,
        pool_kernel=2,
        spatial_dims=3,
        negative_slope=0.01,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.pool_kernel = pool_kernel
        self.spatial_dims = spatial_dims
        self.negative_slope = negative_slope
        kernels = (kernel_size,) * spatial_dims if isinstance(kernel_size, int) else kernel_size
        padding = tuple((size - 1) // 2 for size in kernels)
        pad_layer = layers.ZeroPadding2D if spatial_dims == 2 else layers.ZeroPadding3D
        # Upstream pads both sides equally. Keras "same" can shift the origin at stride > 1.
        self.pad = pad_layer(padding, data_format="channels_last") if any(padding) else None
        self.conv1 = ConvNormAct(
            filters,
            kernel_size=kernel_size,
            spatial_dims=spatial_dims,
            stride=pool_kernel,
            negative_slope=negative_slope,
            affine_norm=True,
            use_bias=True,
            padding="valid",
        )
        self.conv2 = ConvNormAct(
            filters,
            kernel_size=kernel_size,
            spatial_dims=spatial_dims,
            stride=1,
            negative_slope=negative_slope,
            affine_norm=True,
            use_bias=True,
        )

    def call(self, x, training=None):
        if self.pad is not None:
            x = self.pad(x)
        x = self.conv1(x, training=training)
        x = self.conv2(x, training=training)
        return x

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            filters=self.filters,
            kernel_size=self.kernel_size,
            pool_kernel=self.pool_kernel,
            spatial_dims=self.spatial_dims,
            negative_slope=self.negative_slope,
        )
        return cfg


class UpBlock(keras.Layer):
    """
    Decoder stage: transposed conv (upsample) -> concat skip -> DoubleConvBlock.

    Parameters
    ----------
    filters      : output feature maps
    kernel_size  : conv kernel
    up_kernel    : upsampling stride per axis (inverse of pool_kernel)
    spatial_dims : 2 or 3
    jax_padded_upsampling: use explicit padding for supported JAX training calls
    jax_shuffle_upsampling: use projection and shuffle for supported JAX training calls
    """

    def __init__(
        self,
        filters,
        kernel_size=3,
        up_kernel=2,
        spatial_dims=3,
        negative_slope=0.01,
        single_conv: bool = False,
        jax_padded_upsampling: bool = False,
        jax_shuffle_upsampling: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.up_kernel = up_kernel
        self.spatial_dims = spatial_dims
        self.negative_slope = negative_slope
        self.single_conv = single_conv
        self.up_conv = get_conv_layer(
            spatial_dims=spatial_dims,
            layer_type="conv_transpose",
            filters=filters,
            kernel_size=up_kernel,
            strides=up_kernel,
            padding="same",
            kernel_initializer="he_normal",
        )
        self.jax_padded_upsampling = jax_padded_upsampling and self.up_conv.strides == (2, 2, 2)
        self.jax_shuffle_upsampling = jax_shuffle_upsampling and self.up_conv.strides == (2, 2, 2)
        self.concat = layers.Concatenate(axis=-1)
        self.double_conv = (
            ConvNormAct(
                filters,
                kernel_size,
                spatial_dims,
                negative_slope=negative_slope,
                affine_norm=True,
                use_bias=True,
            )
            if single_conv
            else DoubleConvBlock(filters, kernel_size, spatial_dims, negative_slope)
        )

    def call(self, x, skip, training=None):
        # The opt-in JAX kernels avoid a slow 3D transpose-convolution backward
        # pass without changing the weights. Validation, inference, and other
        # backends still use the standard Keras layer.
        if (
            (self.jax_padded_upsampling or self.jax_shuffle_upsampling)
            and training is True
            and keras.config.backend() == "jax"
        ):
            if not self.up_conv.built:
                self.up_conv.build(x.shape)
            upsample = (
                shuffle_conv3d_transpose if self.jax_shuffle_upsampling else padded_conv3d_transpose
            )
            x = upsample(x, self.up_conv.kernel.value, self.up_conv.bias.value)
        else:
            x = self.up_conv(x)
        x = self.concat([x, skip])
        x = self.double_conv(x, training=training)
        return x

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            filters=self.filters,
            kernel_size=self.kernel_size,
            up_kernel=self.up_kernel,
            spatial_dims=self.spatial_dims,
            negative_slope=self.negative_slope,
            single_conv=self.single_conv,
        )
        if self.jax_padded_upsampling:
            cfg["jax_padded_upsampling"] = True
        if self.jax_shuffle_upsampling:
            cfg["jax_shuffle_upsampling"] = True
        return cfg


class SegmentationHead(keras.Layer):
    """Float32 segmentation convolution with optional output activation."""

    def __init__(self, n_classes, spatial_dims=3, activation="softmax", **kwargs):
        super().__init__(**kwargs)
        self.n_classes = n_classes
        self.spatial_dims = spatial_dims
        self.activation = activation
        self._activate = keras.activations.get(activation)
        self.conv = get_conv_layer(
            spatial_dims=spatial_dims,
            layer_type="conv",
            filters=n_classes,
            kernel_size=1,
            padding="same",
            kernel_initializer="he_normal",
            # Keep the activation in float32 too, before mixed precision can saturate it.
            dtype="float32",
        )

    def call(self, x, training=None, return_logits: bool = False):
        logits = self.conv(x)
        return logits if return_logits else self._activate(logits)

    def get_config(self):
        config = super().get_config()
        config.update(
            n_classes=self.n_classes,
            spatial_dims=self.spatial_dims,
            activation=self.activation,
        )
        return config
