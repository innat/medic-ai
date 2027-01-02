from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import keras

from ..training.objectives import nnUNetDiceCELoss
from .blocks import (
    ConvNormAct,
    DoubleConvBlock,
    DownBlock,
    SegmentationHead,
    UpBlock,
)
from .residual_blocks import ResidualStage

_LOGITS_FOR_LOSS: ContextVar[Any] = ContextVar("nnunet_logits_for_loss", default=None)


@keras.saving.register_keras_serializable(package="medicai_nnunet")
class UNet(keras.Model):
    """
    Generic U-Net for 2D or 3D medical image segmentation.

    Parameters
    ----------
    spatial_dims        : 2 or 3
    n_classes           : number of output classes (including background)
    n_input_channels    : number of input modalities / channels
    n_pooling           : number of encoder stages (depth of U-Net)
    base_filters        : feature maps in first encoder stage
    max_filters         : feature map cap (default 320, same as nnU-Net)
    pool_op_kernel_sizes: per-stage pooling strides [[kD,kH,kW],…]
                          If None, all stages use 2×2×2 (or 2×2 for 2D)
    conv_kernel_sizes   : per-stage conv kernel sizes; same length as n_pooling+1
                          If None, all stages use 3×3×3 (or 3×3)
    deep_supervision    : return named multi-scale outputs in training and evaluation
    encoder_blocks_per_stage: optional residual blocks per encoder stage,
                              from full resolution through the bottleneck
    negative_slope      : LeakyReLU slope
    jax_padded_upsampling: opt-in training-only workaround for isotropic 3D
                           decoder stages below full resolution on JAX
    jax_shuffle_upsampling: use projection and shuffle in every supported 3D
                            decoder stage during JAX training only
    """

    def __init__(
        self,
        spatial_dims=3,
        n_classes=2,
        n_input_channels=1,
        n_pooling=5,
        base_filters=32,
        max_filters=320,
        pool_op_kernel_sizes=None,
        conv_kernel_sizes=None,
        deep_supervision=True,
        negative_slope=0.01,
        output_activation="softmax",
        encoder_blocks_per_stage: list[int] | None = None,
        jax_padded_upsampling: bool = False,
        jax_shuffle_upsampling: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.spatial_dims = spatial_dims
        self.n_classes = n_classes
        self.n_input_channels = n_input_channels
        self.n_pooling = n_pooling
        self.base_filters = base_filters
        self.max_filters = max_filters
        self.deep_supervision = deep_supervision
        self.negative_slope = negative_slope
        self.output_activation = output_activation
        if jax_padded_upsampling and jax_shuffle_upsampling:
            raise ValueError("Choose either JAX padded or shuffle upsampling, not both.")
        self.jax_padded_upsampling = jax_padded_upsampling
        self.jax_shuffle_upsampling = jax_shuffle_upsampling
        self.encoder_blocks_per_stage = (
            list(encoder_blocks_per_stage) if encoder_blocks_per_stage is not None else None
        )

        # Default pooling strides
        if pool_op_kernel_sizes is None:
            k = [2] * spatial_dims
            pool_op_kernel_sizes = [k] * n_pooling

        # Default conv kernels
        if conv_kernel_sizes is None:
            k = [3] * spatial_dims
            conv_kernel_sizes = [k] * (n_pooling + 1)

        self.pool_op_kernel_sizes = pool_op_kernel_sizes
        self.conv_kernel_sizes = conv_kernel_sizes

        # Build encoder feature map schedule
        filter_schedule = make_filter_schedule(base_filters, max_filters, n_pooling)
        self._filter_schedule = filter_schedule  # [f0, f1, …, f_n_pooling]

        self.encoder_blocks = []
        if self.encoder_blocks_per_stage is None:
            self.stem = DoubleConvBlock(
                filters=filter_schedule[0],
                kernel_size=conv_kernel_sizes[0],
                spatial_dims=spatial_dims,
                negative_slope=negative_slope,
                name="stem",
            )
            for stage in range(n_pooling):
                self.encoder_blocks.append(
                    DownBlock(
                        filters=filter_schedule[stage + 1],
                        kernel_size=conv_kernel_sizes[min(stage + 1, len(conv_kernel_sizes) - 1)],
                        pool_kernel=pool_op_kernel_sizes[stage],
                        spatial_dims=spatial_dims,
                        negative_slope=negative_slope,
                        name=f"enc_{stage}",
                    )
                )
        else:
            if len(self.encoder_blocks_per_stage) != n_pooling + 1 or any(
                type(count) is not int or count < 1 for count in self.encoder_blocks_per_stage
            ):
                raise ValueError("A residual encoder needs one positive block count per stage.")
            self.stem = keras.Sequential(
                [
                    ConvNormAct(
                        filter_schedule[0],
                        conv_kernel_sizes[0],
                        spatial_dims,
                        negative_slope=negative_slope,
                        affine_norm=True,
                        use_bias=True,
                    ),
                    ResidualStage(
                        filter_schedule[0],
                        filter_schedule[0],
                        conv_kernel_sizes[0],
                        (1,) * spatial_dims,
                        spatial_dims,
                        negative_slope,
                        self.encoder_blocks_per_stage[0],
                        name="residual_stem",
                    ),
                ],
                name="stem",
            )
            for stage in range(n_pooling):
                self.encoder_blocks.append(
                    ResidualStage(
                        filter_schedule[stage],
                        filter_schedule[stage + 1],
                        conv_kernel_sizes[stage + 1],
                        pool_op_kernel_sizes[stage],
                        spatial_dims,
                        negative_slope,
                        self.encoder_blocks_per_stage[stage + 1],
                        name=f"enc_{stage}",
                    )
                )

        # Decoder
        self.decoder_blocks = []
        for stage in range(n_pooling):
            dec_stage = n_pooling - 1 - stage  # mirror of encoder
            skip_filters = filter_schedule[dec_stage]
            out_filters = filter_schedule[dec_stage]
            up_kernel = pool_op_kernel_sizes[dec_stage]

            block = UpBlock(
                filters=out_filters,
                kernel_size=conv_kernel_sizes[min(dec_stage, len(conv_kernel_sizes) - 1)],
                up_kernel=up_kernel,
                spatial_dims=spatial_dims,
                negative_slope=negative_slope,
                single_conv=self.encoder_blocks_per_stage is not None,
                jax_padded_upsampling=jax_padded_upsampling and dec_stage > 0,
                jax_shuffle_upsampling=jax_shuffle_upsampling,
                name=f"dec_{stage}",
            )
            self.decoder_blocks.append(block)

        # Segmentation heads (one per decoder level for deep supervision)
        self.seg_heads = []
        for stage in range(n_pooling):
            head = SegmentationHead(
                n_classes=n_classes,
                spatial_dims=spatial_dims,
                activation=output_activation,
                name=f"seg_head_{stage}",
            )
            self.seg_heads.append(head)

    def call(self, x: Any, training: bool = False, return_logits: bool = False) -> Any:
        """Return segmentation outputs for a channel-last patch batch.

        Args:
            x: A 2D ``(B, H, W, C)`` or 3D ``(B, D, H, W, C)`` batch.
            training: Whether layers execute in training mode.
            return_logits: Return only the unactivated full-resolution head.

        Returns:
            A full-resolution tensor (raw logits when requested), or a mapping with
            ``final`` and lower-resolution ``aux_*`` tensors when deep
            supervision is enabled. All heads return float32, including under
            mixed precision. Training and evaluation share the
            output structure so Keras can match losses and targets.
        """
        # Stem
        x = self.stem(x, training=training)
        encoder_skips = [x]

        # Encoder
        for block in self.encoder_blocks:
            x = block(x, training=training)
            encoder_skips.append(x)

        # Bottleneck is the last encoder output; pop it (no skip for it)
        x = encoder_skips.pop()  # bottleneck features

        # Decoder
        decoder_outputs = []
        for i, block in enumerate(self.decoder_blocks):
            skip = encoder_skips[-(i + 1)]
            x = block(x, skip, training=training)
            if not return_logits:
                decoder_outputs.append(x)

        if return_logits:
            return self.seg_heads[-1](x, training=training, return_logits=True)

        # Use unactivated heads only within the built-in logits loss's train/test steps.
        all_logits = _LOGITS_FOR_LOSS.get() is self
        seg_outputs = []
        for i, head in enumerate(self.seg_heads):
            out = head(decoder_outputs[i], training=training, return_logits=all_logits)
            seg_outputs.append(out)

        # Full resolution is LAST decoder output (index -1)
        if self.deep_supervision:
            outputs = {"final": seg_outputs[-1]}
            for i, output in enumerate(reversed(seg_outputs[:-1])):
                outputs[f"aux_{i}"] = output
            return outputs
        return seg_outputs[-1]

    @contextmanager
    def _loss_outputs(self):
        loss = self.loss
        heads = tuple(loss.values()) if isinstance(loss, Mapping) else (loss,)
        use_logits = heads and all(
            type(head) is nnUNetDiceCELoss and head.from_logits for head in heads
        )
        # Keras owns differentiation and JIT. The scope selects the output representation
        # when its train/test step calls (or traces) this model, without a second forward.
        token = _LOGITS_FOR_LOSS.set(self if use_logits else None)
        try:
            yield
        finally:
            _LOGITS_FOR_LOSS.reset(token)

    def train_step(self, *args: Any, **kwargs: Any) -> Any:
        """Run the native Keras train step with the compiled loss's output format."""
        with self._loss_outputs():
            return super().train_step(*args, **kwargs)

    def test_step(self, *args: Any, **kwargs: Any) -> Any:
        """Use the same loss input format for Keras validation and training."""
        with self._loss_outputs():
            return super().test_step(*args, **kwargs)

    def compute_metrics(
        self, x: Any, y: Any, y_pred: Any, sample_weight: Any = None
    ) -> dict[str, Any]:
        """Keep probability inputs for built-in and custom Keras metrics."""
        if _LOGITS_FOR_LOSS.get() is self:
            y_pred = keras.tree.map_structure(lambda z: keras.ops.softmax(z, axis=-1), y_pred)
        return super().compute_metrics(x, y, y_pred, sample_weight)

    def predict_logits(self, inputs: Any) -> Any:
        """Return the unactivated full-resolution head for a channel-last patch batch.

        Unlike ``model(inputs)``, this returns a single tensor even when deep
        supervision is enabled. Its shape is ``(B, *spatial, n_classes)``.
        """
        return self(inputs, training=False, return_logits=True)

    def get_config(self):
        config = super().get_config()
        config.update(
            spatial_dims=self.spatial_dims,
            n_classes=self.n_classes,
            n_input_channels=self.n_input_channels,
            n_pooling=self.n_pooling,
            base_filters=self.base_filters,
            max_filters=self.max_filters,
            pool_op_kernel_sizes=self.pool_op_kernel_sizes,
            conv_kernel_sizes=self.conv_kernel_sizes,
            deep_supervision=self.deep_supervision,
            negative_slope=self.negative_slope,
            output_activation=self.output_activation,
        )
        if self.encoder_blocks_per_stage is not None:
            config["encoder_blocks_per_stage"] = self.encoder_blocks_per_stage
        if self.jax_padded_upsampling:
            config["jax_padded_upsampling"] = True
        if self.jax_shuffle_upsampling:
            config["jax_shuffle_upsampling"] = True
        return config


def make_filter_schedule(
    base_filters,
    max_filters,
    n_pooling,
):
    """
    Feature map schedule: double at each encoder stage, capped at max_filters.

    Returns list of length n_pooling + 1:
      [base, base*2, base*4, …, min(base*2^n, max)]
    """
    schedule = []
    f = base_filters
    for _ in range(n_pooling + 1):
        schedule.append(min(f, max_filters))
        f *= 2
    return schedule
