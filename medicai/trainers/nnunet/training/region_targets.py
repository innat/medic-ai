"""Loss and metric adapters for nnU-Net region targets with a validity channel."""

from typing import Any

from keras import ops

from medicai.losses import BinaryDiceCELoss
from medicai.metrics.dice import BinaryDiceMetric


class _RegionValidityInputs:
    def _process_inputs(self, y_true: Any, y_pred: Any) -> tuple[Any, Any, Any]:
        if y_true.shape[-1] != y_pred.shape[-1] + 1:
            raise ValueError(
                "Region targets with ignore IDs require one trailing valid-voxel channel."
            )
        valid = y_true[..., -1:] > 0
        targets = ops.where(valid, y_true[..., :-1], 0)
        targets, predictions, _ = super()._process_inputs(targets, y_pred)
        return targets, predictions, ops.cast(valid, predictions.dtype)


class _MaskedRegionDiceCELoss(_RegionValidityInputs, BinaryDiceCELoss):
    """Compute Dice and BCE only over valid region voxels."""


class _MaskedRegionDiceMetric(_RegionValidityInputs, BinaryDiceMetric):
    """Compute region Dice only over valid voxels."""
