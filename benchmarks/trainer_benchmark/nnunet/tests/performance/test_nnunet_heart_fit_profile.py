import json

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_heart_fit_profile import (
    FitProfile,
    UpstreamFitProfile,
    make_keras_epoch_callback,
    warm_summary,
)


@pytest.mark.parametrize("synchronize", [False, True], ids=["native", "synchronized"])
def test_heart_profile_taps_jax_grain_train_and_validation(synchronize):
    if keras.config.backend() != "jax":
        pytest.skip("The fit probe targets the Keras JAX loop.")
    grain = pytest.importorskip("grain.python")
    batch = (np.ones((2, 4), dtype=np.float32), np.zeros((2, 1), dtype=np.float32))
    train = grain.MapDataset.source([batch, batch]).repeat(2).to_iter_dataset()
    validation = grain.MapDataset.source([batch]).to_iter_dataset()
    model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(1)])
    model.compile(optimizer="sgd", loss="mse", jit_compile=True, steps_per_execution=1)
    report = {"epoch_seconds": []}
    profile = FitProfile()
    callback = make_keras_epoch_callback(report, profile, synchronize=synchronize)()
    model.fit(
        train,
        validation_data=validation,
        steps_per_epoch=2,
        validation_steps=1,
        epochs=2,
        callbacks=[callback],
        verbose=0,
        shuffle=False,
    )

    assert report["optimizer_updates"] == 4
    assert len(profile.epochs) == 2
    warm = warm_summary(profile.epochs, train_steps=2, validation_steps=1)
    assert 0 <= warm["train"]["input_wait_seconds"] <= warm["train_phase_seconds"]
    assert 0 <= warm["validation"]["input_wait_seconds"] <= warm["validation_phase_seconds"]
    with pytest.raises(ValueError, match="Unexpected Heart train count"):
        warm_summary(profile.epochs, train_steps=3, validation_steps=1)


def test_upstream_profile_restores_loader_types_and_tracks_checkpoint(tmp_path, monkeypatch):
    class StockLoop:
        current_epoch = 0

        def on_train_start(self):
            self.dataloader_train = iter([1, 2])
            self.dataloader_val = iter([3, 4])
            self.original_loaders = self.dataloader_train, self.dataloader_val

        def on_epoch_start(self):
            pass

        def train_step(self, batch):
            return {"loss": batch}

        def on_validation_epoch_start(self):
            pass

        def validation_step(self, batch):
            return {"loss": batch}

        def on_epoch_end(self):
            self.save_checkpoint("best")
            self.current_epoch += 1

        def save_checkpoint(self, filename):
            assert filename == "best"

        def on_train_end(self):
            assert (self.dataloader_train, self.dataloader_val) == self.original_loaders

    class Profiled(UpstreamFitProfile, StockLoop):
        pass

    output = tmp_path / "profile.json"
    monkeypatch.setenv("MEDICAI_HEART_UPSTREAM_PROFILE", str(output))
    loop = Profiled()
    loop.on_train_start()
    for step in range(2):
        loop.on_epoch_start()
        assert loop.train_step(next(loop.dataloader_train)) == {"loss": 1 + step}
        loop.on_validation_epoch_start()
        assert loop.validation_step(next(loop.dataloader_val)) == {"loss": 3 + step}
        loop.on_epoch_end()
    loop.on_train_end()

    rows = json.loads(output.read_text())
    assert [row["epoch"] for row in rows] == [0, 1]
    warm = warm_summary(rows, train_steps=1, validation_steps=1)
    assert 0 <= warm["checkpoint_seconds"] <= warm["epoch_end_overhead_seconds"]
