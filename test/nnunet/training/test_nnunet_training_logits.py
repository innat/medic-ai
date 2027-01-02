import keras
import numpy as np
import pytest

from medicai.trainers.nnunet.models.unet import UNet
from medicai.trainers.nnunet.training.objectives import nnUNetDiceCELoss
from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig, nnUNetPlan


def make_trainer(tmp_path, *, trainer_class=nnUNetTrainer, deep_supervision=True, **compile_kwargs):
    configuration = NetworkConfig(n_classes=3, n_pooling=2, deep_supervision=deep_supervision)
    model = UNet(
        spatial_dims=2,
        n_classes=3,
        n_pooling=2,
        base_filters=2,
        max_filters=8,
        deep_supervision=deep_supervision,
    )
    images = np.ones((1, 8, 8, 1), dtype=np.float32)
    model(images)
    for head in model.seg_heads:
        head.conv.kernel.assign(np.zeros(head.conv.kernel.shape, dtype=np.float32))
        head.conv.bias.assign([-30.0, 0.0, 0.0])
    trainer = trainer_class(
        model=model,
        configuration="2d",
        plan=nnUNetPlan(task_type="multi_class", plan_2d=configuration),
        train_config=TrainingConfig(
            checkpoint_dir=str(tmp_path), deep_supervision=deep_supervision
        ),
        auto_compile=False,
    )
    trainer.compile(**{"jit_compile": False, **compile_kwargs})
    return trainer, images


def probability_mass(y_true, y_pred):
    del y_true
    return keras.ops.mean(keras.ops.sum(y_pred, axis=-1))


@pytest.mark.unit
@pytest.mark.parametrize("deep_supervision", [True, False], ids=["deep-supervision", "final-only"])
def test_default_unet_trains_and_validates_with_logits(tmp_path, deep_supervision):
    trainer, image = make_trainer(
        tmp_path,
        deep_supervision=deep_supervision,
        metrics=[keras.metrics.MeanMetricWrapper(probability_mass, name="probability_mass")],
        jit_compile=deep_supervision and keras.config.backend() == "jax",
    )
    model = trainer.model
    probabilities = keras.tree.map_structure(
        keras.ops.convert_to_numpy, model.predict_on_batch(image)
    )
    target = np.zeros((1, 8, 8, 1), dtype=np.int32)
    if deep_supervision:
        target = {"final": target, "aux_0": target[:, ::2, ::2]}
    loss = trainer.losses["final"] if deep_supervision else trainer.losses
    assert loss.get_config()["from_logits"] is True
    assert model.test_on_batch(image, target, return_dict=True)["loss"] > 30
    model.reset_metrics()
    logs = model.train_on_batch(image, target, return_dict=True)
    assert logs["loss"] > 30
    metric = "final_probability_mass" if deep_supervision else "probability_mass"
    assert logs[metric] == pytest.approx(1.0)
    # Label zero was below the old probability floor, but its logit must still update.
    assert float(keras.ops.convert_to_numpy(model.seg_heads[-1].conv.bias)[0]) > -30
    for output in keras.tree.flatten(probabilities):
        np.testing.assert_allclose(np.sum(output, axis=-1), 1)
    for output in keras.tree.flatten(model(image, training=True)):
        np.testing.assert_allclose(np.sum(keras.ops.convert_to_numpy(output), axis=-1), 1)


@pytest.mark.unit
def test_user_loss_and_subclass_keep_probabilities(tmp_path):
    class CustomTrainer(nnUNetTrainer):
        def create_loss(self):
            return super().create_loss()

    subclass, _ = make_trainer(tmp_path, trainer_class=CustomTrainer)
    assert not subclass.losses["final"].get_config().get("from_logits", False)
    # TensorFlow may recover cached logits from softmax outputs inside its CE.
    # Inspect what the custom loss actually receives instead.
    custom = probability_mass
    trainer, image = make_trainer(tmp_path, loss={"final": custom, "aux_0": custom})
    labels = {"final": np.zeros((1, 8, 8, 1)), "aux_0": np.zeros((1, 4, 4, 1))}
    assert trainer.losses["final"] is custom
    assert trainer.model.test_on_batch(image, labels, return_dict=True)["loss"] == pytest.approx(1)


@pytest.mark.unit
def test_logits_loss_masks_ignored_voxels_and_serializes():
    loss = nnUNetDiceCELoss("multi_class", 3, False, ignore_class_ids=(9,), from_logits=True)
    scores = np.array([[[[-30, 0, 0], [100, -100, 0]]]], dtype=np.float32)
    labels = np.array([[[[0], [9]]]], dtype=np.int32)
    actual = keras.ops.convert_to_numpy(loss(labels, scores))
    expected = keras.ops.convert_to_numpy(loss(labels[:, :, :1], scores[:, :, :1]))
    assert actual > 30
    np.testing.assert_allclose(actual, expected)
    clone = keras.saving.deserialize_keras_object(keras.saving.serialize_keras_object(loss))
    assert clone.get_config()["from_logits"] is True


@pytest.mark.unit
def test_logits_training_survives_full_model_save_and_load(tmp_path):
    trainer, image = make_trainer(tmp_path, deep_supervision=False)
    labels = np.zeros((*image.shape[:-1], 1), dtype=np.int32)
    trainer.model.train_on_batch(image, labels)
    model_file = tmp_path / "multiclass.keras"
    trainer.model.save(model_file)
    model = keras.models.load_model(model_file)
    probabilities = model.predict_on_batch(image)
    np.testing.assert_allclose(np.sum(probabilities, axis=-1), 1)
    assert model.test_on_batch(image, labels, return_dict=True)["loss"] > 30
