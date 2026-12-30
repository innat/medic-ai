from pathlib import Path
from unittest.mock import patch

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_atomic_recovery import (
    WEIGHTS_NAME,
    AtomicEpochBackup,
    read_atomic_epoch,
    write_atomic_epoch,
)


def make_model():
    model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1)])
    optimizer = keras.mixed_precision.LossScaleOptimizer(
        keras.optimizers.SGD(learning_rate=0.1, momentum=0.9), dynamic_growth_steps=4
    )
    model.compile(optimizer=optimizer, loss="mse")
    return model


def saved_variables(model):
    return [
        keras.ops.convert_to_numpy(variable).copy()
        for variable in [*model.weights, *model.optimizer.variables]
    ]


def assert_restored(directory, epoch, expected):
    assert read_atomic_epoch(directory, 2) == epoch
    model = make_model()
    callback = AtomicEpochBackup(directory)
    callback.set_model(model)
    callback.set_params({"epochs": 2})
    callback.on_train_begin()
    assert model._initial_epoch == epoch
    for saved, restored in zip(expected, saved_variables(model), strict=True):
        np.testing.assert_array_equal(saved, restored)


@pytest.mark.unit
@pytest.mark.parametrize("phase", ["write", "replace"])
@pytest.mark.parametrize("existing", [False, True], ids=["first-save", "existing-save"])
def test_atomic_recovery_never_publishes_partial_epoch(tmp_path, phase, existing):
    directory = tmp_path / "training_backup"
    model = make_model()
    optimizer = model.optimizer
    optimizer.build(model.trainable_variables)
    previous = saved_variables(model)
    if existing:
        committed = write_atomic_epoch(model, directory, 1).read_bytes()

    # Use distinct state in every model and optimizer variable, including LR and loss scale.
    variables = [*model.weights, *optimizer.variables]
    for i, variable in enumerate(variables):
        variable.assign(keras.ops.full(variable.shape, i + 2, dtype=variable.dtype))
    updated = saved_variables(model)

    def fail_write(path):
        path.write_bytes(b"unfinished HDF5")
        raise InterruptedError("interrupted write")

    def fail_replace(_path, _destination):
        raise InterruptedError("interrupted replacement")

    fail = (
        patch.object(model, "save_weights", fail_write)
        if phase == "write"
        else patch.object(Path, "replace", fail_replace)
    )
    with fail, pytest.raises(InterruptedError):
        write_atomic_epoch(model, directory, 2)

    if existing:
        assert (directory / WEIGHTS_NAME).read_bytes() == committed
        assert_restored(directory, 1, previous)
    else:
        assert list(directory.iterdir()) == []

    # Simulate a killed writer that could not clean up a staging file.
    staging = tmp_path / "training_backup.pending.weights.h5"
    staging.write_bytes(b"abandoned write")
    write_atomic_epoch(model, directory, 2)
    assert not staging.exists()
    assert_restored(directory, 2, updated)
