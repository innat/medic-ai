"""Experimental epoch recovery for local files; not enabled by nnU-Net."""

from operator import index
from pathlib import Path
from typing import Any

import h5py
import keras

WEIGHTS_NAME = "latest.weights.h5"
EPOCH_ATTRIBUTE = "medicai_completed_epoch"


def write_atomic_epoch(model: keras.Model, directory: Path, epoch: int) -> Path:
    """Publish a fresh weight file and its completed epoch in one replacement."""
    directory.mkdir(parents=True, exist_ok=True)
    committed = directory / WEIGHTS_NAME
    # A killed writer must not put an uncommitted file inside the backup directory.
    pending = directory.with_name(f"{directory.name}.pending.weights.h5")
    pending.unlink(missing_ok=True)
    try:
        model.save_weights(pending)
        with h5py.File(pending, "r+") as stream:
            stream.attrs[EPOCH_ATTRIBUTE] = epoch
        pending.replace(committed)
    finally:
        pending.unlink(missing_ok=True)
    return committed


def read_atomic_epoch(directory: Path, n_epochs: int) -> int:
    """Read the committed epoch before constructing the resumed Grain stream."""
    try:
        with h5py.File(directory / WEIGHTS_NAME, "r") as stream:
            epoch = index(stream.attrs[EPOCH_ATTRIBUTE])
        if not 1 <= epoch <= n_epochs:
            raise ValueError("expected a completed epoch boundary")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot recover the saved training epoch from {directory}.") from exc
    return epoch


class AtomicEpochBackup(keras.callbacks.Callback):
    """Prototype Keras epoch callback for one checkpoint writer per local directory.

    An interrupted save leaves the last completed epoch usable. This does not
    guarantee durability after an OS crash or power loss, or resume mid-epoch.
    """

    def __init__(self, backup_dir: str | Path, save_freq: str = "epoch") -> None:
        super().__init__()
        if save_freq != "epoch":
            raise ValueError("AtomicEpochBackup only supports epoch boundaries.")
        self.directory = Path(backup_dir)

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        """Load weights and optimizer slots from the last committed file."""
        path = self.directory / WEIGHTS_NAME
        if not path.is_file():
            return
        epoch = read_atomic_epoch(self.directory, self.params["epochs"])
        optimizer = self.model.optimizer
        if not optimizer.built:
            optimizer.build(self.model.trainable_variables)
        self.model.load_weights(path)
        # Keras reads this after on_train_begin, as in its own BackupAndRestore.
        self.model._initial_epoch = epoch

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Keep exactly the latest completed epoch available for recovery."""
        write_atomic_epoch(self.model, self.directory, epoch + 1)

    def on_train_end(self, logs: dict[str, Any] | None = None) -> None:
        """Remove the recovery file after a normal return from fit."""
        (self.directory / WEIGHTS_NAME).unlink(missing_ok=True)
