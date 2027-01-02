import keras
import numpy as np
import pytest

from medicai.losses import SparseDiceCELoss
from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig, nnUNetPlan


def _trainer(tmp_path, task, configuration, ignore=(), has_lowres=False, subset=()):
    classes = {"binary": 2, "multi_class": 3, "region_based": 2}[task]
    network = NetworkConfig(n_classes=classes, deep_supervision=False)
    plan = nnUNetPlan(
        task_type="region_based" if task == "region_based" else "multi_class",
        ignore_class_ids=list(ignore),
        target_class_ids=list(subset),
        plan_2d=network,
        plan_3d_fullres=network,
        plan_3d_lowres=network if has_lowres or configuration == "3d_lowres" else None,
        plan_3d_cascade_fullres=network if configuration == "3d_cascade_fullres" else None,
    )
    return nnUNetTrainer(
        model=keras.Sequential(),
        plan=plan,
        configuration=configuration,
        train_config=TrainingConfig(checkpoint_dir=str(tmp_path), deep_supervision=False),
        auto_compile=False,
    )


def _reference(target, pred, valid, task_type, batch, masked):
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    axes = (0, 1, 2) if batch else (1, 2)
    intersection = (target * pred * valid).sum(axis=axes)
    size = ((target + pred) * valid).sum(axis=axes)
    dice = (2 * intersection + 1e-5) / (size + 1e-5)
    ce = -target * np.log(pred)
    if task_type != "region_based":
        dice = dice[..., 1:]
        divisor = valid.sum()
    else:
        ce -= (1 - target) * np.log1p(-pred)
        divisor = valid.sum() if masked else valid.sum() * pred.shape[-1]
    return 1 - dice.mean() + (ce * valid).sum() / max(divisor, 1)


@pytest.mark.parametrize("task", ["binary", "multi_class", "region_based"])
@pytest.mark.parametrize("batch", [False, True], ids=["patch-dice", "batch-dice"])
@pytest.mark.parametrize("masked", [False, True], ids=["fully-annotated", "ignore-voxels"])
def test_default_compound_loss_matches_configuration_reductions(tmp_path, task, batch, masked):
    ids = np.array([[[0, 1, 0], [0, 0, 0]], [[2, 2, 1], [2, 0, 1]]], dtype=np.int32)
    valid = np.ones((*ids.shape, 1), dtype=bool)
    if masked:
        valid[0, 1, :, 0] = False
        valid[1, 0, 0, 0] = False
    if task != "region_based":
        if task == "binary":
            ids = (ids > 0).astype(np.int32)
        target = np.eye(2 if task == "binary" else 3, dtype=np.float32)[ids]
        inputs = np.where(valid, ids[..., None], 9)
    else:
        target = np.stack((ids > 0, ids == 2), axis=-1).astype(np.float32)
        inputs = np.concatenate((target, valid), axis=-1) if masked else target

    pred = np.random.default_rng(42).uniform(0.08, 0.92, size=target.shape).astype(np.float32)
    if task != "region_based":
        pred /= pred.sum(axis=-1, keepdims=True)
    trainer = _trainer(tmp_path, task, "2d" if batch else "3d_fullres", (9,) if masked else ())
    loss, _ = trainer.create_loss()
    expected = _reference(target, pred, valid, task, batch, masked)
    actual = keras.ops.convert_to_numpy(loss(inputs, pred))
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-6)

    if masked:
        changed = np.where(valid, pred, 1 - pred)
        np.testing.assert_allclose(keras.ops.convert_to_numpy(loss(inputs, changed)), actual)
        empty = np.full_like(inputs, 9) if task != "region_based" else np.zeros_like(inputs)
        np.testing.assert_allclose(keras.ops.convert_to_numpy(loss(empty, pred)), 0.0, atol=1e-7)


@pytest.mark.parametrize(
    ("configuration", "has_lowres", "batch_dice"),
    [
        ("2d", False, True),
        ("3d_lowres", True, False),
        ("3d_fullres", False, False),
        ("3d_fullres", True, True),
        ("3d_cascade_fullres", True, True),
    ],
)
def test_default_batch_dice_policy(tmp_path, configuration, has_lowres, batch_dice):
    trainer = _trainer(tmp_path, "binary", configuration, has_lowres=has_lowres)
    loss, _ = trainer.create_loss()
    assert loss.get_config()["batch_dice"] is batch_dice
    clone = keras.saving.deserialize_keras_object(keras.saving.serialize_keras_object(loss))
    assert clone.get_config() == loss.get_config()


def test_explicit_class_subset_keeps_the_configured_loss_contract(tmp_path):
    trainer = _trainer(tmp_path, "multi_class", "2d", subset=(2,))
    loss, _ = trainer.create_loss()
    assert isinstance(loss, SparseDiceCELoss)
    assert loss.target_class_ids == [2]


def test_two_class_task_uses_the_categorical_objective(tmp_path):
    loss, _ = _trainer(tmp_path, "binary", "2d").create_loss()
    assert loss.get_config()["batch_dice"] is True
    assert loss.get_config()["task_type"] == "multi_class"
    assert loss.get_config()["num_classes"] == 2


def test_compound_loss_accumulates_large_float16_targets_in_float32(tmp_path):
    loss, _ = _trainer(tmp_path, "binary", "2d").create_loss()
    target = keras.ops.ones((2, 256, 256, 1), dtype="float16")
    predictions = keras.ops.broadcast_to(
        keras.ops.convert_to_tensor([0.75, 0.25], dtype="float16"), (*target.shape[:-1], 2)
    )
    result = loss.call(target, predictions)
    assert keras.backend.standardize_dtype(result.dtype) == "float32"
    np.testing.assert_allclose(keras.ops.convert_to_numpy(result), 0.6 - np.log(0.25), rtol=2e-6)
