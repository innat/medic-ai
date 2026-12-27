"""Optimizer semantics for the standard nnU-Net trainer."""

from typing import Any

import keras
from keras import ops


@keras.saving.register_keras_serializable(package="medicai_nnunet", name="_NNUNetSGD")
class NNUNetSGD(keras.optimizers.SGD):
    """Use coupled weight decay and a momentum buffer independent of the rate.

    Keras handles gradient clipping before calling ``update_step``. Decay is
    then added to that gradient and enters momentum, as in upstream nnU-Net.
    """

    def __init__(self, coupled_weight_decay: float = 0.0, **kwargs: Any) -> None:
        if kwargs.get("weight_decay") is not None:
            raise ValueError(
                "Use coupled_weight_decay instead of Keras weight_decay for nnU-Net SGD."
            )
        super().__init__(**kwargs)
        self.coupled_weight_decay = float(coupled_weight_decay)
        if self.coupled_weight_decay < 0.0:
            raise ValueError("coupled_weight_decay must be nonnegative.")

    def update_step(self, gradient: Any, variable: Any, learning_rate: Any) -> None:
        """Apply an upstream SGD update with optional Nesterov momentum."""
        rate = ops.cast(learning_rate, variable.dtype)
        direction = ops.cast(gradient, variable.dtype)
        if self.coupled_weight_decay:
            decay = ops.cast(self.coupled_weight_decay, variable.dtype)
            direction = direction + decay * variable
        if self.momentum:
            buffer = self.momentums[self._get_variable_index(variable)]
            momentum = ops.cast(self.momentum, variable.dtype)
            updated = momentum * buffer + direction
            self.assign(buffer, updated)
            direction = direction + momentum * updated if self.nesterov else updated
        self.assign_sub(variable, rate * direction)

    def get_config(self) -> dict[str, Any]:
        """Include the coupled-decay coefficient in optimizer provenance."""
        return {**super().get_config(), "coupled_weight_decay": self.coupled_weight_decay}
