"""Dice adapters for integer segmentation targets in the nnU-Net sampler."""

from typing import Any

from keras import ops

from medicai.metrics.dice import BinaryDiceMetric, SparseDiceMetric


class _FloatDiceInputs:
    def _process_inputs(self, y_true: Any, y_pred: Any) -> tuple[Any, Any, Any]:
        # The shared metric aligns predictions to the target dtype before scoring.
        return super()._process_inputs(ops.cast(y_true, "float32"), y_pred)


class _BinaryTargetDiceMetric(_FloatDiceInputs, BinaryDiceMetric):
    """Keep predicted probabilities when scoring integer binary targets."""


class _SparseTargetDiceMetric(_FloatDiceInputs, SparseDiceMetric):
    """Score sparse integer targets using floating-point Dice arithmetic."""
