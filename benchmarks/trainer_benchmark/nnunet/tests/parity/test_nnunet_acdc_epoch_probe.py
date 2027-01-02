import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_epoch_probe import (
    capture_medicai_initial,
    restore_initial_weights,
    restore_reference_initial,
    score_fixed_patches,
)
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_frozen_fit import weight_digest
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import write_json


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


@pytest.mark.unit
def test_capture_refuses_a_different_start_before_creating_archive(tmp_path):
    model = keras.Sequential([keras.Input((1,)), keras.layers.Dense(1)])
    model.compile(optimizer="sgd", loss="mse")
    with pytest.raises(ValueError, match="v4 initial state"):
        capture_medicai_initial(model, tmp_path, {"updates": 0, "optimizer": [], "weights": []})
    assert not (tmp_path / "shared_initial.npz").exists()


@pytest.mark.unit
def test_capture_and_restore_match_a_compiled_keras_model(tmp_path):
    from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_nifti_resume import _training_state
    from medicai.trainers.nnunet.models.unet import UNet

    model = UNet(spatial_dims=3, n_pooling=1, base_filters=2, max_filters=4, n_classes=4)
    model(np.zeros((1, 4, 4, 4, 1), dtype=np.float32))
    model.compile(optimizer=keras.optimizers.SGD(0.01, momentum=0.9), loss="mse")
    model.optimizer.build(model.trainable_variables)
    expected = _training_state(model)

    receipt = capture_medicai_initial(model, tmp_path, expected)
    write_json(tmp_path / "upstream_epochs.json", receipt)
    model.seg_heads[-1].conv.bias.assign([1, 1, 1, 1])

    assert restore_initial_weights(model, tmp_path) == receipt["initial_digest"]
    assert _training_state(model) == expected


@pytest.mark.unit
def test_reverse_handoff_restores_the_exact_kernel_in_channel_first_layout(tmp_path):
    torch = pytest.importorskip("torch")
    kernel = np.arange(240, dtype=np.float32).reshape(2, 3, 2, 4, 5)
    bias = np.arange(5, dtype=np.float32)
    digest = weight_digest((bias, kernel))
    np.savez(tmp_path / "shared_initial.npz", kernel=kernel, bias=bias)
    write_json(
        tmp_path / "medicai_initial.json",
        {"initial_digest": digest, "matched_recorded_state": True},
    )
    reference = torch.nn.Conv3d(4, 5, (2, 3, 2))
    params = {"kernel": (reference.weight, (2, 3, 4, 1, 0)), "bias": (reference.bias, None)}

    assert restore_reference_initial(params, tmp_path) == digest
    np.testing.assert_array_equal(
        reference.weight.detach().numpy(), kernel.transpose(4, 3, 0, 1, 2)
    )
    np.testing.assert_array_equal(reference.bias.detach().numpy(), bias)
