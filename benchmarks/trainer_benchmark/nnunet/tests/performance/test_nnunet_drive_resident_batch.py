import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_drive_resident_batch import (
    measure_batch,
    select_batch,
)


@pytest.mark.unit
def test_drive_resident_control_takes_matching_target_halves():
    image = np.arange(12 * 4).reshape(12, 2, 2, 1)
    targets = {"final": image.copy(), "aux_0": image[:, :1, :1].copy()}
    first = select_batch((image, targets), "first")
    second = select_batch((image, targets), "second")
    np.testing.assert_array_equal(np.concatenate([first[0], second[0]]), image)
    for name in targets:
        np.testing.assert_array_equal(
            np.concatenate([first[1][name], second[1][name]]), targets[name]
        )
    with pytest.raises(ValueError, match="Expected 12 frozen patches"):
        select_batch((image, {"final": image[:-1]}), "second")


@pytest.mark.integration
@pytest.mark.parametrize("replicas", [1, 2], ids=["solo", "pair"])
def test_drive_resident_replay_after_train_on_batch(replicas):
    if keras.config.backend() != "jax":
        pytest.skip("The resident replay exercises the Keras JAX training function.")
    devices = keras.distribution.list_devices("cpu")
    if len(devices) < replicas:
        pytest.skip("Run with two virtual CPU devices to exercise sharding.")
    mesh = keras.distribution.DataParallel(devices=devices[:replicas]) if replicas == 2 else None
    with mesh.scope() if mesh is not None else keras.device(devices[0]):
        inputs = keras.Input((2,))
        outputs = {"final": keras.layers.Dense(1)(inputs), "aux_0": keras.layers.Dense(1)(inputs)}
        model = keras.Model(inputs, outputs)
        model.compile(optimizer="sgd", loss={name: "mse" for name in outputs}, jit_compile=True)
        size = 6 * replicas
        x = np.ones((size, 2), dtype=np.float32)
        y = {name: np.zeros((size, 1), dtype=np.float32) for name in outputs}
        timing = measure_batch(model, (x, y), mesh, steps=2)
    assert timing["median_seconds_per_step"] > 0
    assert [trial["updates"] for trial in timing["trials"]] == [2, 2]
