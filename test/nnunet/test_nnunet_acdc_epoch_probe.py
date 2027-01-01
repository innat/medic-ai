import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_epoch_probe import score_fixed_patches


@pytest.mark.unit
def test_fixed_probe_counts_missed_and_misplaced_predictions():
    labels = np.array([0, 1, 1, 2, 0], dtype=np.int32).reshape(1, 1, 1, 5, 1)
    scores = np.eye(4)[[1, 0, 2, 2, 0]].reshape(1, 1, 1, 5, 4)
    report = score_fixed_patches(lambda _: scores, [(None, {"final": labels})] * 2)
    assert report["classes"]["RV"] == {
        "target_voxels": 4,
        "predicted_voxels": 2,
        "overlap_voxels": 0,
        "dice": 0.0,
        "recall": 0.0,
    }
    assert report["confusion_true_by_predicted"][1] == [2, 0, 2, 0]
    assert report["classes"]["MYO"]["dice"] == pytest.approx(2 / 3)
    assert report["classes"]["LV"]["dice"] is None
    assert report["classes"]["LV"]["recall"] is None


@pytest.mark.unit
def test_fixed_probe_rejects_invalid_grid_and_nonfinite_scores():
    labels = np.zeros((1, 1, 1, 5, 1), dtype=np.int32)
    batches = [(None, {"final": labels})]
    with pytest.raises(ValueError, match="four-class"):
        score_fixed_patches(lambda _: np.zeros((1, 1, 1, 5, 2)), batches)
    with pytest.raises(ValueError, match="four-class"):
        score_fixed_patches(lambda _: np.full((1, 1, 1, 5, 4), np.nan), batches)
    with pytest.raises(ValueError, match="empty"):
        score_fixed_patches(lambda _: None, [])


@pytest.mark.unit
def test_fitting_continues_after_in_epoch_prediction():
    class Observe(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.predictions = []

        def on_epoch_end(self, epoch, logs=None):
            self.predictions.append(float(self.model.predict_on_batch(images)[0, 0]))

    images = np.ones((2, 1), dtype=np.float32)
    targets = np.zeros_like(images)
    model = keras.Sequential([keras.Input((1,)), keras.layers.Dense(1, kernel_initializer="ones")])
    model.compile(optimizer=keras.optimizers.SGD(0.1), loss="mse", jit_compile=False)
    callback = Observe()
    model.fit(images, targets, epochs=2, batch_size=2, callbacks=[callback], verbose=0)
    assert callback.predictions == pytest.approx([0.6, 0.36])
    assert int(keras.ops.convert_to_numpy(model.optimizer.iterations)) == 2
