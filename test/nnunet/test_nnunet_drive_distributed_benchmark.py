from argparse import Namespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_drive_distributed import (
    ObserveDistributedFit,
    profile_resident_steps,
    summarize_utilization,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_loader_stages import LoaderStageProbe


@pytest.mark.unit
def test_utilization_uses_only_samples_within_each_requested_phase():
    phases = [
        {"name": "training", "start": 1, "end": 2},
        {"name": "validation", "start": 2, "end": 3},
        {"name": "training", "start": 4, "end": 5},
        {"name": "epoch_end", "start": 5, "end": 6},
    ]
    samples = [(0.5, 1, 1), (1.5, 80, 60), (2, 50, 40), (3, 100, 100), (4.5, 90, 80)]
    assert summarize_utilization(samples, phases) == {
        "training": {
            "samples": 2,
            "gpu": {"mean_pct": 85, "median_pct": 85, "max_pct": 90},
            "memory_activity": {"mean_pct": 70, "median_pct": 70, "max_pct": 80},
        },
        "validation": {
            "samples": 1,
            "gpu": {"mean_pct": 50, "median_pct": 50, "max_pct": 50},
            "memory_activity": {"mean_pct": 40, "median_pct": 40, "max_pct": 40},
        },
        "epoch_end": {"samples": 0},
    }


@pytest.mark.integration
def test_resident_control_uses_staged_batch_without_mutating_fit_state(tmp_path):
    if keras.config.backend() != "jax" or len(keras.distribution.list_devices()) < 2:
        pytest.skip("Use JAX with two devices, including virtual CPU devices.")
    features = np.arange(24, dtype=np.float32).reshape(8, 3) / 100
    labels = features.sum(axis=1, keepdims=True)
    report = {"epochs": []}
    args = Namespace(epochs=2, warmup_epochs=1, steps=2, resident_steps=2)
    observer = ObserveDistributedFit(report, args, LoaderStageProbe())
    checkpoint = keras.callbacks.ModelCheckpoint(
        tmp_path / "model.weights.h5", save_weights_only=True
    )
    mesh = keras.distribution.DataParallel(devices=keras.distribution.list_devices()[:2])
    with mesh.scope():
        model = keras.Sequential([keras.Input(shape=(3,)), keras.layers.Dense(1)])
        model.compile(optimizer="sgd", loss="mse", jit_compile=True)
        model.fit(
            features,
            labels,
            validation_data=(features, labels),
            batch_size=4,
            epochs=2,
            callbacks=[checkpoint, observer],
            verbose=0,
        )
        before = model.get_weights()
        original_iterations = int(keras.ops.convert_to_numpy(model.optimizer.iterations))
        assert observer.resident_batch is not None
        resident = profile_resident_steps(model, observer.resident_batch, steps=2)
        assert [row["updates"] for row in resident["trials"]] == [2, 2]
        assert int(keras.ops.convert_to_numpy(model.optimizer.iterations)) == original_iterations
        for expected, actual in zip(before, model.get_weights(), strict=True):
            np.testing.assert_array_equal(actual, expected)
    warm = report["epochs"][-1]
    assert len(report["warm_steps"]) == 2
    assert warm["checkpoint_saves"] == 1
    assert 0 < warm["checkpoint_save_seconds"] <= warm["epoch_end_seconds"]
