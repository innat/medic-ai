"""Default compound objectives for the nnU-Net trainer."""

from collections.abc import Sequence
from typing import Any

import keras
from keras import ops


@keras.saving.register_keras_serializable(package="medicai_nnunet", name="_NNUNetDiceCELoss")
class nnUNetDiceCELoss(keras.losses.Loss):
    """Soft Dice and cross-entropy with nnU-Net's configuration reductions.

    Predictions have shape ``(B, H, W, C)`` or ``(B, D, H, W, C)`` and are
    probabilities, or raw multiclass logits when ``from_logits=True``. Binary
    and multiclass targets contain sparse class IDs; region targets have one
    channel per region, plus trailing validity when ignore IDs are configured.
    Dice uses ``1 - Dice`` rather than upstream's ``-Dice`` to keep the loss
    nonnegative.
    """

    def __init__(
        self,
        task_type: str,
        num_classes: int,
        batch_dice: bool,
        ignore_class_ids: Sequence[int] = (),
        reduction: str = "sum_over_batch_size",
        name: str | None = None,
        dtype: str | None = None,
        from_logits: bool = False,
    ) -> None:
        super().__init__(name=name, reduction=reduction, dtype=dtype)
        self.task_type = task_type
        self.num_classes = num_classes
        self.batch_dice = batch_dice
        self.ignore_class_ids = tuple(ignore_class_ids)
        if from_logits and task_type != "multi_class":
            raise ValueError("from_logits is supported only for multiclass nnU-Net loss.")
        self.from_logits = from_logits

    def _targets(self, y_true: Any, y_pred: Any) -> tuple[Any, Any]:
        if self.task_type == "region_based":
            if self.ignore_class_ids:
                if y_true.shape[-1] != self.num_classes + 1:
                    raise ValueError("Region targets with ignore IDs require a validity channel.")
                return y_true[..., :-1], y_true[..., -1:] > 0
            return y_true, ops.ones_like(y_pred[..., :1], dtype="bool")

        ids = ops.cast(y_true, "int32")
        if len(ids.shape) == len(y_pred.shape):
            ids = ops.squeeze(ids, axis=-1)
        if self.ignore_class_ids:
            ignored = ops.convert_to_tensor(self.ignore_class_ids, dtype="int32")
            valid = ~ops.any(ids[..., None] == ignored, axis=-1, keepdims=True)
        else:
            valid = ops.ones_like(ids[..., None], dtype="bool")
        if self.task_type == "binary":
            return ids[..., None], valid
        ids = ops.where(ops.squeeze(valid, axis=-1), ids, 0)
        return ops.one_hot(ids, self.num_classes, dtype="float32"), valid

    def call(self, y_true: Any, y_pred: Any) -> Any:
        """Return Dice plus cross-entropy, reducing only valid voxels."""
        y_pred = ops.cast(y_pred, "float32")
        targets, valid = self._targets(y_true, y_pred)
        targets = ops.where(valid, ops.cast(targets, "float32"), 0.0)
        if self.from_logits:
            logits = ops.where(valid, y_pred, 0.0)
            y_pred = ops.softmax(logits, axis=-1)
        predictions = ops.where(valid, y_pred, 0.0)
        categorical = self.task_type == "multi_class"

        dice_targets = targets[..., 1:] if categorical else targets
        dice_predictions = predictions[..., 1:] if categorical else predictions
        axes = tuple(range(0 if self.batch_dice else 1, len(y_pred.shape) - 1))
        intersection = ops.sum(dice_predictions * dice_targets, axis=axes)
        mass = ops.sum(dice_targets, axis=axes) + ops.sum(dice_predictions, axis=axes)
        dice_loss = 1.0 - ops.mean((2.0 * intersection + 1e-5) / (mass + 1e-5))

        epsilon = keras.config.epsilon()
        if self.from_logits:
            ce = -targets * ops.log_softmax(logits, axis=-1)
        elif categorical:
            ce = -targets * ops.log(ops.maximum(predictions, epsilon))
        else:
            probabilities = ops.clip(predictions, epsilon, 1.0 - epsilon)
            ce = -(targets * ops.log(probabilities) + (1.0 - targets) * ops.log1p(-probabilities))
            if self.task_type == "region_based" and not self.ignore_class_ids:
                return dice_loss + ops.mean(ce)
        # Masked region BCE, like categorical CE, divides by valid voxels, not channels.
        ce_total = ops.sum(ops.where(valid, ce, 0.0))
        valid_voxels = ops.sum(ops.cast(valid, "float32"))
        return dice_loss + ce_total / ops.maximum(valid_voxels, 1.0)

    def get_config(self) -> dict[str, Any]:
        """Serialize the objective and its configuration-specific aggregation."""
        return {
            **super().get_config(),
            "dtype": self.dtype,
            "task_type": self.task_type,
            "num_classes": self.num_classes,
            "batch_dice": self.batch_dice,
            "ignore_class_ids": list(self.ignore_class_ids),
            **({"from_logits": True} if self.from_logits else {}),
        }
