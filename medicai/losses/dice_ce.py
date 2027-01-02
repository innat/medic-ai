from typing import Any

from keras import ops

from medicai.utils import DescribeMixin

from .base import BASE_COMMON_ARGS
from .dice import BinaryDiceLoss, CategoricalDiceLoss, SparseDiceLoss


def _mean_over_spatial_dims(loss: Any, mask: Any | None) -> Any:
    spatial_dims = tuple(range(1, len(loss.shape) - 1))
    if mask is not None:
        valid_pixels = ops.sum(mask, axis=spatial_dims)
        return ops.sum(loss * mask, axis=spatial_dims) / ops.maximum(valid_pixels, 1.0)
    return ops.mean(loss, axis=spatial_dims)


def cross_entropy(
    y_true: Any,
    y_pred: Any,
    smooth: float = 1e-7,
    mask: Any | None = None,
    *,
    from_log_probs: bool = False,
) -> Any:
    """Return per-class categorical CE, averaged over valid spatial positions."""
    log_probs = y_pred if from_log_probs else ops.log(ops.clip(y_pred, smooth, 1.0 - smooth))
    return _mean_over_spatial_dims(-y_true * log_probs, mask)


def binary_cross_entropy(
    y_true: Any,
    y_pred: Any,
    smooth: float = 1e-7,
    mask: Any | None = None,
    *,
    from_logits: bool = False,
) -> Any:
    """Return per-channel BCE, averaged over valid spatial positions."""
    if from_logits:
        if mask is not None:
            y_true = ops.where(mask != 0, y_true, 0.0)
        ce_loss = y_true * ops.softplus(-y_pred) + (1.0 - y_true) * ops.softplus(y_pred)
    else:
        y_pred = ops.clip(y_pred, smooth, 1.0 - smooth)
        ce_loss = -(y_true * ops.log(y_pred) + (1.0 - y_true) * ops.log(1.0 - y_pred))
    return _mean_over_spatial_dims(ce_loss, mask)


def apply_reduction(loss, reduction):
    if reduction == "none":
        return loss
    elif reduction == "sum":
        return ops.sum(loss)
    elif reduction == "mean":
        return ops.mean(loss)
    elif reduction == "sum_over_batch_size":
        batch_size = ops.cast(ops.shape(loss)[0], loss.dtype)
        return ops.sum(loss) / batch_size
    else:
        raise ValueError(
            f"Unsupported reduction type: {reduction} "
            "Supported methods are none, mean, sum, sum_over_batch_size"
        )


class SparseDiceCELoss(SparseDiceLoss, DescribeMixin):
    def __init__(
        self,
        from_logits,
        num_classes,
        target_class_ids=None,
        ignore_class_ids=None,
        smooth=1e-7,
        dice_weight=1.0,
        ce_weight=1.0,
        reduction="mean",
        name=None,
        **kwargs,
    ):
        super().__init__(
            from_logits=from_logits,
            num_classes=num_classes,
            target_class_ids=target_class_ids,
            ignore_class_ids=ignore_class_ids,
            smooth=smooth,
            reduction="none",
            name=name or "sparse_dice_crossentropy",
            **kwargs,
        )
        if dice_weight < 0.0:
            raise ValueError("dice_weight must be >= 0.0")
        if ce_weight < 0.0:
            raise ValueError("ce_weight must be >= 0.0")

        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.hybrid_reduction = reduction

    def call(self, y_true: Any, y_pred: Any) -> Any:
        """Computes the combined Sparse Dice and Categorical Cross-Entropy loss.

        Args:
            y_true (Tensor): Sparse ground truth tensor (integer class indices).
            y_pred (Tensor): Prediction tensor (logits or probabilities).

        Returns:
            Tensor: The combined loss.
        """
        # Prepare inputs
        y_true_processed, y_pred_processed, valid_mask = self._process_inputs(y_true, y_pred)

        # Compute dice loss using parent's compute_loss
        dice_loss = self.compute_loss(y_true_processed, y_pred_processed, valid_mask)

        # Normalize across all classes before selecting the scored channels.
        ce_prediction = (
            self._select_class_channels(ops.log_softmax(y_pred, axis=-1))
            if self.from_logits
            else y_pred_processed
        )
        ce_loss = cross_entropy(
            y_true_processed,
            ce_prediction,
            smooth=self.smooth,
            mask=valid_mask,
            from_log_probs=self.from_logits,
        )

        combined_loss = (self.dice_weight * dice_loss) + (self.ce_weight * ce_loss)
        combined_loss = apply_reduction(combined_loss, self.hybrid_reduction)
        return combined_loss


class CategoricalDiceCELoss(CategoricalDiceLoss, DescribeMixin):
    def __init__(
        self,
        from_logits,
        num_classes,
        target_class_ids=None,
        smooth=1e-7,
        dice_weight=1.0,
        ce_weight=1.0,
        reduction="mean",
        name=None,
        **kwargs,
    ):
        super().__init__(
            from_logits=from_logits,
            num_classes=num_classes,
            target_class_ids=target_class_ids,
            smooth=smooth,
            reduction="none",
            name=name or "categorical_dice_crossentropy",
            **kwargs,
        )
        if dice_weight < 0.0:
            raise ValueError("dice_weight must be >= 0.0")
        if ce_weight < 0.0:
            raise ValueError("ce_weight must be >= 0.0")

        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.hybrid_reduction = reduction

    def call(self, y_true: Any, y_pred: Any) -> Any:
        """Computes the combined Categorical Dice and Categorical Cross-Entropy loss.

        Args:
            y_true (Tensor): One-hot encoded ground truth tensor.
            y_pred (Tensor): Prediction tensor (logits or probabilities).

        Returns:
            Tensor: The combined loss.
        """
        # Prepare inputs
        y_true_processed, y_pred_processed, valid_mask = self._process_inputs(y_true, y_pred)

        # Compute dice loss using parent's compute_loss
        dice_loss = self.compute_loss(y_true_processed, y_pred_processed, valid_mask)

        ce_prediction = (
            self._select_class_channels(ops.log_softmax(y_pred, axis=-1))
            if self.from_logits
            else y_pred_processed
        )
        ce_loss = cross_entropy(
            y_true_processed,
            ce_prediction,
            smooth=self.smooth,
            mask=valid_mask,
            from_log_probs=self.from_logits,
        )

        combined_loss = (self.dice_weight * dice_loss) + (self.ce_weight * ce_loss)
        combined_loss = apply_reduction(combined_loss, self.hybrid_reduction)
        return combined_loss


class BinaryDiceCELoss(BinaryDiceLoss, DescribeMixin):
    def __init__(
        self,
        from_logits,
        num_classes,
        target_class_ids=None,
        ignore_class_ids=None,
        smooth=1e-7,
        dice_weight=1.0,
        ce_weight=1.0,
        reduction="mean",
        name=None,
        **kwargs,
    ):
        super().__init__(
            from_logits=from_logits,
            num_classes=num_classes,
            target_class_ids=target_class_ids,
            ignore_class_ids=ignore_class_ids,
            smooth=smooth,
            reduction="none",
            name=name or "binary_dice_crossentropy",
            **kwargs,
        )
        if dice_weight < 0.0:
            raise ValueError("dice_weight must be >= 0.0")
        if ce_weight < 0.0:
            raise ValueError("ce_weight must be >= 0.0")

        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.hybrid_reduction = reduction

    def call(self, y_true: Any, y_pred: Any) -> Any:
        """Compute the combined Binary Dice and Binary Cross-Entropy loss.

        Args:
            y_true (Tensor): Ground truth tensor.
                - For single-class binary: Typically has one channel (values 0 or 1).
                - For multi-label binary: One binary target channel per prediction channel.
            y_pred (Tensor): Prediction tensor.
                - For single-class binary: Shape `(..., 1)`.
                - For multi-label binary: Shape `(..., C)` where C > 1.

        Returns:
            Tensor: The combined loss.
        """
        # Prepare inputs
        y_true_processed, y_pred_processed, valid_mask = self._process_inputs(y_true, y_pred)

        # Compute dice loss using parent's compute_loss
        dice_loss = self.compute_loss(y_true_processed, y_pred_processed, valid_mask)

        ce_prediction = (
            self._select_class_channels(y_pred) if self.from_logits else y_pred_processed
        )
        bce_loss = binary_cross_entropy(
            y_true_processed,
            ce_prediction,
            smooth=self.smooth,
            mask=valid_mask,
            from_logits=self.from_logits,
        )

        combined_loss = (self.dice_weight * dice_loss) + (self.ce_weight * bce_loss)
        combined_loss = apply_reduction(combined_loss, self.hybrid_reduction)
        return combined_loss


DICE_CE_DOCSTRING = """    dice_weight (float): Weight applied to the Dice loss component.
        Must be greater than or equal to ``0.0``. Defaults to ``1.0``.
    ce_weight (float): Weight applied to the cross-entropy loss component.
        Must be greater than or equal to ``0.0``. Defaults to ``1.0``.
"""

CATEGORICAL_LOSS_DOCSTRING = """Combined Categorical Dice and Categorical Cross-Entropy Loss.

This loss function combines the Categorical Dice loss with the standard
Categorical Cross-Entropy loss. It is suitable for multi-class segmentation
tasks where the ground truth labels are one-hot encoded.

With ``from_logits=True``, Dice uses softmax probabilities and cross-entropy
uses log-softmax of the raw scores. The logits are normalized over all
classes before applying ``target_class_ids``.

""" + BASE_COMMON_ARGS.format(
    specific_args=DICE_CE_DOCSTRING,
    example="""    Compute categorical Dice-CE loss with three common reductions::

        import keras
        from medicai.losses import CategoricalDiceCELoss

        y_true = keras.ops.array(
            [
                [[1.0, 0.0], [0.0, 1.0]],
                [[1.0, 0.0], [0.0, 1.0]],
            ],
            dtype="float32",
        )
        y_pred = keras.ops.array(
            [
                [[0.2, 0.8], [0.8, 0.2]],
                [[0.4, 0.6], [0.6, 0.4]],
            ],
            dtype="float32",
        )

        loss_none = CategoricalDiceCELoss(
            from_logits=False,
            num_classes=2,
            target_class_ids=1,
            reduction="none",
        )
        loss_sum = CategoricalDiceCELoss(
            from_logits=False,
            num_classes=2,
            target_class_ids=1,
            reduction="sum",
        )
        loss_mean = CategoricalDiceCELoss(
            from_logits=False,
            num_classes=2,
            target_class_ids=1,
            reduction="mean",
        )

        # reduction="none" -> [[0.3116], [0.6554]]
        # reduction="sum"  -> 0.9670
        # reduction="mean" -> 0.4835""",
    raises="""    ValueError: If ``target_class_ids`` is provided with an unsupported
        type or contains invalid class IDs.
    ValueError: If ``dice_weight`` or ``ce_weight`` is negative.""",
    default_name="categorical_dice_crossentropy",
)


SPARSE_LOSS_DOCSTRING = """Combined Sparse Dice and Categorical Cross-Entropy Loss.

This loss function combines the Sparse Dice loss with the Categorical
Cross-Entropy loss. It is often used in multi-class segmentation tasks
to leverage the strengths of both loss functions, encouraging both region
overlap (Dice) and per-pixel classification accuracy (Cross-Entropy).

With ``from_logits=True``, Dice uses softmax probabilities and cross-entropy
uses log-softmax of the raw scores. The logits are normalized over all
classes before applying ``target_class_ids``.

""" + BASE_COMMON_ARGS.format(
    specific_args=DICE_CE_DOCSTRING,
    example="""    Compute sparse Dice-CE loss with three common reductions::

        import keras
        from medicai.losses import SparseDiceCELoss

        y_true = keras.ops.array(
            [
                [[1], [0]],
                [[1], [0]],
            ],
            dtype="int32",
        )
        y_pred = keras.ops.array(
            [
                [[0.2, 0.8], [0.8, 0.2]],
                [[0.4, 0.6], [0.6, 0.4]],
            ],
            dtype="float32",
        )

        loss_none = SparseDiceCELoss(
            from_logits=False,
            num_classes=2,
            target_class_ids=1,
            reduction="none",
        )
        loss_sum = SparseDiceCELoss(
            from_logits=False,
            num_classes=2,
            target_class_ids=1,
            reduction="sum",
        )
        loss_mean = SparseDiceCELoss(
            from_logits=False,
            num_classes=2,
            target_class_ids=1,
            reduction="mean",
        )

        # reduction="none" -> [[0.3116], [0.6554]]
        # reduction="sum"  -> 0.9670
        # reduction="mean" -> 0.4835""",
    raises="""    ValueError: If ``target_class_ids`` is provided with an unsupported
        type or contains invalid class IDs.
    ValueError: If ``dice_weight`` or ``ce_weight`` is negative.""",
    default_name="sparse_dice_crossentropy",
)

BINARY_LOSS_DOCSTRING = """Combined Binary Dice and Binary Cross-Entropy Loss.

This loss function combines the Binary Dice loss with Binary Cross-Entropy, 
regardless of the number of channels in the prediction tensor (`y_pred`):

- If `y_pred` has one channel (shape `(..., 1)`), it's treated as a
    single-class binary segmentation problem (e.g., foreground vs. background).
    Binary Cross-Entropy is used in this case.

- If `y_pred` has more than one channel (shape `(..., C)` where C > 1),
    it's treated as a multi-label binary segmentation problem, where each
    channel represents the probability of a specific binary class being present.

With ``from_logits=True``, Dice uses sigmoid probabilities and BCE is computed
directly from the raw, independent logits without clipping probabilities.

""" + BASE_COMMON_ARGS.format(
    specific_args=DICE_CE_DOCSTRING,
    example="""    Compute binary Dice-CE loss with three common reductions::

        import keras
        from medicai.losses import BinaryDiceCELoss

        y_true = keras.ops.array(
            [
                [[1.0], [0.0]],
                [[1.0], [0.0]],
            ],
            dtype="float32",
        )
        y_pred = keras.ops.array(
            [
                [[0.8], [0.2]],
                [[0.6], [0.4]],
            ],
            dtype="float32",
        )

        loss_none = BinaryDiceCELoss(
            from_logits=False,
            num_classes=1,
            reduction="none",
        )
        loss_sum = BinaryDiceCELoss(
            from_logits=False,
            num_classes=1,
            reduction="sum",
        )
        loss_mean = BinaryDiceCELoss(
            from_logits=False,
            num_classes=1,
            reduction="mean",
        )

        # reduction="none" -> [[0.4231], [0.9108]]
        # reduction="sum"  -> 1.3340
        # reduction="mean" -> 0.6670""",
    raises="""    ValueError: If ``target_class_ids`` is provided with an unsupported
        type or contains invalid class IDs.
    ValueError: If ``ignore_class_ids`` is used while ``num_classes > 1``.
    ValueError: If ``dice_weight`` or ``ce_weight`` is negative.""",
    default_name="binary_dice_crossentropy",
)

CategoricalDiceCELoss.__doc__ = CATEGORICAL_LOSS_DOCSTRING
SparseDiceCELoss.__doc__ = SPARSE_LOSS_DOCSTRING
BinaryDiceCELoss.__doc__ = BINARY_LOSS_DOCSTRING
