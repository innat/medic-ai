"""Online foreground Dice over the nnU-Net patch stream."""

from collections.abc import Sequence
from typing import Any

import keras
from keras import ops


@keras.saving.register_keras_serializable(package="medicai_nnunet", name="_ForegroundDice")
class nnUNetForegroundDice(keras.metrics.Metric):
    """Pool hard counts across channel-last 2D or 3D batches before scoring.

    Binary and multiclass labels contain sparse IDs. Region targets contain
    overlapping binary channels, followed by validity if ignore IDs are set.
    The result excludes background and channels with no predicted or true
    positives. An entirely empty foreground score is undefined (NaN).
    """

    def __init__(
        self,
        task_type: str,
        num_classes: int,
        ignore_class_ids: Sequence[int] = (),
        target_class_ids: Sequence[int] = (),
        name: str = "foreground_dice",
        dtype: str = "float32",
    ) -> None:
        super().__init__(name=name, dtype=dtype)
        self.task_type = task_type
        self.num_classes = num_classes
        self.ignore_class_ids = tuple(ignore_class_ids)
        self.target_class_ids = tuple(target_class_ids)
        self._categorical = task_type == "multi_class"
        self._class_ids = self.target_class_ids or tuple(range(1, num_classes))
        channels = len(self._class_ids) if self._categorical else num_classes
        state = {"shape": (channels,), "initializer": "zeros", "dtype": "float32"}
        self.intersection = self.add_variable(name="intersection", **state)
        self.cardinality = self.add_variable(name="cardinality", **state)

    def update_state(self, y_true: Any, y_pred: Any, sample_weight: Any = None) -> None:
        """Accumulate hard foreground intersections and cardinalities."""
        # Grain targets can stay on the host in a Torch metric callback.
        # Convert both inputs on the active device before combining their masks.
        y_true = ops.convert_to_tensor(y_true)
        y_pred = ops.convert_to_tensor(y_pred)
        if self.task_type in {"binary", "multi_class"}:
            ids = ops.cast(y_true, "int32")
            if len(ids.shape) == len(y_pred.shape):
                ids = ops.squeeze(ids, axis=-1)
            ids = ids[..., None]
            valid = ops.ones_like(ids, dtype="bool")
            for ignored_id in self.ignore_class_ids:
                valid = valid & (ids != ignored_id)
            if self._categorical:
                classes = ops.convert_to_tensor(self._class_ids, dtype="int32")
                targets = ids == classes
                predictions = ops.cast(ops.argmax(y_pred, axis=-1), "int32")[..., None] == classes
            else:
                targets = ids == 1
                predictions = y_pred > 0.5
        else:
            predictions = y_pred > 0.5
            if self.task_type == "region_based" and self.ignore_class_ids:
                if y_true.shape[-1] != self.num_classes + 1:
                    raise ValueError("Region targets with ignore IDs require a validity channel.")
                valid = y_true[..., -1:] > 0
                targets = y_true[..., :-1] > 0.5
            else:
                valid = ops.ones_like(y_pred[..., :1], dtype="bool")
                targets = y_true > 0.5

        weights = ops.cast(valid, "float32")
        if sample_weight is not None:
            sample_weight = ops.convert_to_tensor(sample_weight, dtype="float32")
            for _ in range(len(weights.shape) - len(sample_weight.shape)):
                sample_weight = ops.expand_dims(sample_weight, axis=-1)
            weights = weights * sample_weight
        axes = tuple(range(len(y_pred.shape) - 1))
        intersection = ops.cast(targets & predictions, "float32")
        cardinality = ops.cast(targets, "float32") + ops.cast(predictions, "float32")
        self.intersection.assign_add(ops.sum(weights * intersection, axis=axes))
        self.cardinality.assign_add(ops.sum(weights * cardinality, axis=axes))

    def result(self) -> Any:
        """Return the unweighted mean over foreground channels that are present."""
        cardinality = ops.convert_to_tensor(self.cardinality)
        intersection = ops.convert_to_tensor(self.intersection)
        present = cardinality > 0
        per_class = 2.0 * intersection / ops.where(present, cardinality, 1.0)
        count = ops.sum(ops.cast(present, "float32"))
        mean = ops.sum(ops.where(present, per_class, 0.0)) / ops.maximum(count, 1.0)
        return ops.where(count > 0, mean, float("nan"))

    def get_config(self) -> dict[str, Any]:
        """Serialize the target encoding and the selected foreground classes."""
        return {
            **super().get_config(),
            "task_type": self.task_type,
            "num_classes": self.num_classes,
            "ignore_class_ids": list(self.ignore_class_ids),
            "target_class_ids": list(self.target_class_ids),
        }
