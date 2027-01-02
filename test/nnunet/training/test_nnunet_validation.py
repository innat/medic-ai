"""Validation patch Dice and best-checkpoint selection for nnU-Net."""

from pathlib import Path
from types import SimpleNamespace

import keras
import numpy as np
import pytest

from medicai.trainers.nnunet import TaskSpec
from medicai.trainers.nnunet.training.trainer import TrainingProgressLogger, nnUNetTrainer
from medicai.trainers.nnunet.training.validation import PatchDiceLogger


def _metric(task_type, channels, *, ignore=(), target=()):
    trainer = nnUNetTrainer()
    trainer.task_type = task_type
    trainer.n_classes = channels
    trainer.custom_metrics = None
    trainer.plan = SimpleNamespace(ignore_class_ids=list(ignore), target_class_ids=list(target))
    (metric,) = trainer.create_metrics()
    return metric


@pytest.mark.unit
@pytest.mark.parametrize("spatial", [(2, 4), (1, 2, 4)], ids=["2d", "3d"])
def test_two_class_dice_pools_hard_counts_across_batches(spatial):
    metric = _metric("multi_class", 2, ignore=(9,), target=(1,))
    shape = (1, *spatial, 1)
    target = np.array([1, 0, 9, 0, 0, 0, 0, 0], dtype=np.int32).reshape(shape)
    foreground = np.array([0.51, 0.5, 0.9, 0, 0, 0, 0, 0], dtype=np.float16).reshape(shape)
    score = np.concatenate((1 - foreground, foreground), axis=-1)
    metric.update_state(target, score)
    np.testing.assert_allclose(metric.result(), 1.0)

    target = np.ones(shape, dtype=np.int32)
    score = np.broadcast_to(np.array([0.51, 0.49], dtype=np.float16), (*shape[:-1], 2))
    metric.update_state(target, score)
    np.testing.assert_allclose(metric.result(), 2 / 10)
    metric.reset_state()
    assert np.isnan(keras.ops.convert_to_numpy(metric.result()))


@pytest.mark.unit
def test_multiclass_uses_argmax_and_excludes_background_and_absent_classes():
    metric = _metric("multi_class", 4, ignore=(9,))
    target = np.array([[[1, 2, 9, 0, 0]]], dtype=np.int32)
    score = np.array(
        [[[[0.1, 0.4, 0.3, 0.2], [0.1, 0.6, 0.3, 0], [0, 0, 0, 1], [1, 0, 0, 0], [1, 0, 0, 0]]]],
        dtype=np.float32,
    )
    metric.update_state(target, score)
    np.testing.assert_allclose(metric.result(), (2 / 3 + 0) / 2)
    assert metric.score_channels == ("class_1", "class_2", "class_3")
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(metric.per_class_dice()), [2 / 3, 0, np.nan]
    )

    # A class is not absent if the network predicts it, even with no positives.
    score[..., -1, :] = [0, 0, 0, 1]
    metric.reset_state()
    metric.update_state(target, score)
    np.testing.assert_allclose(metric.result(), (2 / 3 + 0 + 0) / 3)

    subset = _metric("multi_class", 4, ignore=(9,), target=(1,))
    subset.update_state(target, score)
    np.testing.assert_allclose(subset.result(), 2 / 3)
    assert subset.score_channels == ("class_1",)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.int32, np.float32], ids=["integer", "float"])
def test_region_dice_keeps_overlaps_and_masks_invalid_voxels(dtype):
    metric = _metric("region_based", 3, ignore=(9,))
    target = np.array([[[[1, 1, 0, 1], [1, 0, 0, 1], [0, 0, 0, 0]]]], dtype=dtype)
    score = np.array([[[[0.7, 0.51, 0.5], [0.9, 0.8, 0.1], [1, 1, 1]]]], dtype=np.float32)
    metric.update_state(target, score)
    np.testing.assert_allclose(metric.result(), (1 + 2 / 3) / 2)
    assert metric.score_channels == ("region_0", "region_1", "region_2")
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(metric.per_class_dice()), [1, 2 / 3, np.nan]
    )


@pytest.mark.unit
def test_validation_dice_uses_manifest_names_in_selected_id_order():
    metric = _metric("multi_class", 4, target=(3, 1))
    task = TaskSpec(["MRI"], {"background": 0, "LV": 3, "RV": 1, "Myocardium": 2})
    logger = PatchDiceLogger(metric, "val_foreground_dice", task=task)
    target = np.array([[[[3], [1]]]], dtype=np.int32)
    score = np.array([[[[0, 0, 0, 1], [1, 0, 0, 0]]]], dtype=np.float32)
    metric.update_state(target, score)
    logs = {"val_foreground_dice": 0.5}
    logger.on_epoch_end(0, logs)
    assert logs == {"val_foreground_dice": 0.5, "val_dice_lv": 1.0, "val_dice_rv": 0.0}


@pytest.mark.unit
@pytest.mark.parametrize("task_type", ["binary", "multi_class"])
def test_categorical_progress_shows_only_named_foreground_classes(task_type, capsys):
    binary = task_type == "binary"
    classes = (
        {"organ": 1, "background": 0} if binary else {"lesion": 2, "background": 0, "organ": 1}
    )
    task = TaskSpec(["MRI"], classes)
    metric = _metric("multi_class", len(classes))
    dice = PatchDiceLogger(metric, "val_foreground_dice", task=task)
    logs = {"foreground_dice": 1.0, "val_foreground_dice": 1.0}
    dice.on_epoch_end(0, logs)

    progress = TrainingProgressLogger(dice)
    progress.set_params({"verbose": 2, "epochs": 1, "steps": 1})
    progress.on_epoch_begin(0)
    progress.on_epoch_end(0, logs)
    output = capsys.readouterr().out

    for prefix in ("", "val_"):
        assert f" {prefix}dice_organ:" in output
        assert (f" {prefix}dice_lesion:" in output) is not binary
        assert f" {prefix}dice_background:" not in output


@pytest.mark.unit
def test_validation_dice_uses_declared_region_names_and_order():
    metric = _metric("region_based", 2)
    task = TaskSpec(
        ["MRI"],
        {"background": 0, "core": 1, "enhancing": 4},
        regions={"Whole Tumor": [1, 4], "Enhancing-Tumor": [4]},
        regions_class_order=[1, 4],
    )
    logger = PatchDiceLogger(metric, "val_foreground_dice", task=task)
    target = np.array([[[[1, 1], [1, 0]]]], dtype=np.int32)
    score = np.array([[[[0.9, 0.1], [0.8, 0.1]]]], dtype=np.float32)
    metric.update_state(target, score)
    logs = {"val_foreground_dice": 0.5}
    logger.on_epoch_end(0, logs)
    assert logs == {
        "val_foreground_dice": 0.5,
        "val_dice_whole_tumor": 1.0,
        "val_dice_enhancing_tumor": 0.0,
    }


@pytest.mark.unit
def test_validation_dice_falls_back_when_names_normalize_to_collisions():
    metric = _metric("multi_class", 5)
    task = TaskSpec(
        ["MRI"],
        {"background": 0, "Left Atrium": 1, "LEFT-atrium": 2, "---": 3, "class_1": 4},
    )
    logger = PatchDiceLogger(metric, "val_foreground_dice", task=task)
    logs = {}
    logger.on_epoch_end(0, logs)
    assert list(logs) == [f"val_dice_class_{index}" for index in range(1, 5)]
    assert all(np.isnan(value) for value in logs.values())


@pytest.mark.gpu
@pytest.mark.parametrize("task_type", ["binary", "multi_class", "region_based"])
@pytest.mark.parametrize("host_format", ["numpy", "torch"])
def test_torch_foreground_dice_accepts_host_targets_on_cuda(task_type, host_format):
    if keras.config.backend() != "torch":
        pytest.skip("Only the Torch training path is under test.")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Requires a Torch CUDA device.")
    if task_type == "binary":
        target, scores = [[1], [1], [9]], [[0.1, 0.9], [0.8, 0.2], [0.2, 0.8]]
    elif task_type == "multi_class":
        target, scores = [[1], [2], [9]], [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
    else:
        # Two overlapping region channels followed by a validity mask.
        target = [[1, 1, 1], [1, 0, 1], [0, 0, 0]]
        scores = [[0.9, 0.8], [0.2, 0.9], [0.8, 0.8]]

    target = np.asarray(target, dtype=np.int32).reshape(1, 1, 1, 3, -1)
    weights = np.array([1.0, 0.0, 1.0], dtype=np.float32).reshape(1, 1, 1, 3)
    if host_format == "torch":
        target, weights = torch.from_numpy(target), torch.from_numpy(weights)
    scores = torch.tensor(scores, dtype=torch.float16, device="cuda:0").reshape(1, 1, 1, 3, -1)

    with keras.device("gpu:0"):
        metric = _metric(
            "region_based" if task_type == "region_based" else "multi_class",
            scores.shape[-1],
            ignore=(9,),
        )
        metric.update_state(target, scores, sample_weight=weights)
        result = metric.result()
        assert result.device.type == "cuda"
        np.testing.assert_allclose(keras.ops.convert_to_numpy(result), 1.0)


@pytest.mark.unit
def test_best_checkpoint_smooths_validation_dice_and_recovers_previous_best(tmp_path):
    from medicai.trainers.nnunet.training.checkpoints import nnUNetModelCheckpoint

    weights = tmp_path / "best_model.weights.h5"
    model = SimpleNamespace(save_weights=lambda path: Path(path).write_text(str(epoch)))
    callback = nnUNetModelCheckpoint(
        tmp_path, monitor="val_final_foreground_dice", smooth=True, restore=False
    )
    callback.set_model(model)
    for epoch, value in enumerate([float("nan"), 0.7, 0.2]):
        logs = {"val_final_foreground_dice": value}
        callback.on_epoch_end(epoch, logs)
    assert logs["val_foreground_dice_ema"] == pytest.approx(0.65)
    assert weights.read_text() == "1"

    missing = {"val_final_foreground_dice": float("nan")}
    callback.on_epoch_end(3, missing)
    assert missing["val_foreground_dice_ema"] == pytest.approx(0.65)
    assert weights.read_text() == "1"

    callback = nnUNetModelCheckpoint(
        tmp_path, monitor="val_final_foreground_dice", smooth=True, restore=True
    )
    callback.set_model(model)
    replay = {"val_final_foreground_dice": 1.0}
    callback.on_epoch_end(2, replay)
    assert replay["val_foreground_dice_ema"] == pytest.approx(0.65)
    for epoch, value in enumerate([0.9, 1.0], start=3):
        logs = {"val_final_foreground_dice": value}
        callback.on_epoch_end(epoch, logs)
        assert weights.read_text() == ("1" if epoch == 3 else "4")
    assert logs["val_foreground_dice_ema"] == pytest.approx(0.7075)


@pytest.mark.unit
def test_latest_checkpoint_saves_on_default_cadence_independently_of_validation(tmp_path):
    from medicai.trainers.nnunet.training.checkpoints import nnUNetModelCheckpoint

    best = tmp_path / "best_model.weights.h5"
    latest = tmp_path / "checkpoint_latest.weights.h5"
    callback = nnUNetModelCheckpoint(tmp_path, monitor="val_loss", smooth=False, restore=False)
    callback.set_model(SimpleNamespace(save_weights=lambda path: Path(path).write_text(str(epoch))))
    callback.on_train_begin()
    for epoch, logs in ((0, {"val_loss": 0.4}), (48, {})):
        callback.on_epoch_end(epoch, logs)
        assert not latest.exists()

    for epoch, logs in ((49, None), (99, {"val_loss": float("nan")})):
        callback.on_epoch_end(epoch, logs)
        assert latest.read_text() == str(epoch)
        assert best.read_text() == "0"
    assert not (tmp_path / "final_model.weights.h5").exists()


@pytest.mark.unit
def test_resumed_checkpoint_keeps_best_state_and_absolute_latest_cadence(tmp_path):
    from medicai.trainers.nnunet.training.checkpoints import nnUNetModelCheckpoint

    best = tmp_path / "best_model.weights.h5"
    latest = tmp_path / "checkpoint_latest.weights.h5"
    model = SimpleNamespace(save_weights=lambda path: Path(path).write_text(str(epoch)))
    config = dict(monitor="val_loss", smooth=False, save_every_n_epochs=2)
    first = nnUNetModelCheckpoint(tmp_path, restore=False, **config)
    first.set_model(model)
    first.on_train_begin()
    for epoch, logs in ((0, {"val_loss": 0.4}), (1, {})):
        first.on_epoch_end(epoch, logs)
    assert best.read_text() == "0"
    assert latest.read_text() == "1"

    resumed = nnUNetModelCheckpoint(tmp_path, restore=True, **config)
    resumed.set_model(model)
    resumed.on_train_begin()
    epoch = 2
    resumed.on_epoch_end(epoch, {"val_loss": 0.6})
    assert best.read_text() == "0"
    assert latest.read_text() == "1"
    epoch = 3
    resumed.on_epoch_end(epoch, {"val_loss": 0.3})
    assert best.read_text() == latest.read_text() == "3"


@pytest.mark.unit
def test_loss_fallback_minimizes_validation_loss_and_skips_missing_validation(tmp_path):
    from medicai.trainers.nnunet.training.checkpoints import nnUNetModelCheckpoint

    weights = tmp_path / "best_model.weights.h5"
    callback = nnUNetModelCheckpoint(tmp_path, monitor="val_loss", smooth=False, restore=False)
    callback.set_model(SimpleNamespace(save_weights=lambda path: Path(path).write_text(str(epoch))))
    for epoch, logs in enumerate([{}, {"val_loss": 2.0}, {"val_loss": 3.0}, {"val_loss": 1.0}]):
        callback.on_epoch_end(epoch, logs)
        if not epoch:
            assert not weights.exists()
    assert weights.read_text() == "3"


@pytest.mark.unit
def test_fresh_run_does_not_reuse_old_best_when_validation_is_nonfinite(tmp_path):
    from medicai.trainers.nnunet.training.checkpoints import nnUNetModelCheckpoint

    weights = tmp_path / "best_model.weights.h5"
    first = nnUNetModelCheckpoint(tmp_path, monitor="val_loss", smooth=False, restore=False)
    first.set_model(SimpleNamespace(save_weights=lambda path: Path(path).write_text("first")))
    first.on_train_begin()
    first.on_epoch_end(0, {"val_loss": 0.4})

    resumed = nnUNetModelCheckpoint(tmp_path, monitor="val_loss", smooth=False, restore=True)
    resumed.on_train_begin()
    assert weights.read_text() == "first"

    fresh = nnUNetModelCheckpoint(tmp_path, monitor="val_loss", smooth=False, restore=False)
    fresh.set_model(SimpleNamespace(save_weights=lambda path: Path(path).write_text("fresh")))
    fresh.on_train_begin()
    fresh.on_epoch_end(0, {"val_loss": float("nan")})
    assert not weights.exists()
    fresh.on_epoch_end(1, {"val_loss": 0.6})
    assert weights.read_text() == "fresh"
