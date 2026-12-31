"""Epoch recovery and selection of the best fold checkpoint."""

import json
import math
from pathlib import Path
from typing import Any

import keras


def read_backup_epoch(directory: Path, n_epochs: int) -> int:
    """Read the Keras epoch checkpoint before constructing the Grain iterator."""
    # BackupAndRestore owns these files and restores the weights inside fit().
    # The data adapter is already constructed by then and would start at epoch zero.
    try:
        if not (directory / "latest.weights.h5").is_file():
            raise FileNotFoundError("weights file missing")
        state = json.loads((directory / "training_metadata.json").read_text(encoding="utf-8"))
        epoch = state["epoch"]
        if type(epoch) is not int or not 1 <= epoch <= n_epochs or state.get("batch") != 0:
            raise ValueError("expected a completed epoch boundary")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot recover the saved training epoch from {directory}.") from exc
    return epoch


class nnUNetModelCheckpoint(keras.callbacks.Callback):
    """Track smoothed patch Dice, or a user's validation monitor."""

    def __init__(self, directory: Path, *, monitor: str, smooth: bool, restore: bool) -> None:
        super().__init__()
        self.weights_path = directory / "best_model.weights.h5"
        self.state_path = directory / "best_checkpoint.json"
        self.monitor = monitor
        self.smooth = smooth
        self.restore = restore
        self.ema = None
        self.best = None
        self.last_epoch = -1
        if restore and self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.ema = state["ema"]
            self.best = state["best"]
            self.last_epoch = state["epoch"]

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        """Initialize state for a fresh training run, even before validation."""
        if not self.restore:
            # The named checkpoint is discoverable by filename, independent of state.
            self.weights_path.unlink(missing_ok=True)
            self._save_state()

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Update selection before the recovery callback commits the epoch."""
        if logs is None or self.monitor not in logs:
            return
        score = float(logs[self.monitor])
        if epoch <= self.last_epoch or not math.isfinite(score):
            if self.smooth:
                logs["val_foreground_dice_ema"] = self.ema if self.ema is not None else score
            return
        if self.smooth:
            self.ema = score if self.ema is None else 0.9 * self.ema + 0.1 * score
            score = self.ema
            logs["val_foreground_dice_ema"] = score
        improved = self.best is None or (
            score < self.best if self.monitor == "val_loss" else score > self.best
        )
        if improved:
            pending_weights = self.weights_path.with_name("best_model.pending.weights.h5")
            self.model.save_weights(str(pending_weights))
            pending_weights.replace(self.weights_path)
            self.best = score
        self.last_epoch = epoch
        self._save_state()

    def _save_state(self) -> None:
        pending = self.state_path.with_suffix(".tmp")
        state = {"ema": self.ema, "best": self.best, "epoch": self.last_epoch}
        pending.write_text(json.dumps(state), encoding="utf-8")
        pending.replace(self.state_path)
