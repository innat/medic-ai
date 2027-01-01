import csv
import json

import keras
import numpy as np
import pytest

from medicai.trainers.nnunet import TaskSpec
from medicai.trainers.nnunet.training.trainer import TrainingCSVLogger, nnUNetTrainer
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig, nnUNetPlan


def _trainer(tmp_path, n_scales, *, deep_supervision=True, task_type="multi_class"):
    patch = (16, 16)
    region_based = task_type == "region_based"
    channels, activation = (3, "sigmoid") if region_based else (2, "softmax")
    biases = [2.0, 2.0, -2.0] if region_based else [2.0, -2.0]
    config = NetworkConfig(
        spatial_dims=2,
        patch_size=patch,
        n_pooling=n_scales,
        n_classes=channels,
        deep_supervision=deep_supervision,
    )
    plan = nnUNetPlan(task_type=task_type, network_type="2d", plan_2d=config)
    inputs = keras.Input((*patch, 1))
    heads = {}
    features = inputs
    for level in range(n_scales if deep_supervision else 1):
        if level:
            features = keras.layers.AveragePooling2D(pool_size=2)(features)
        name = f"aux_{level - 1}" if level else "final"
        heads[name] = keras.layers.Conv2D(
            channels,
            1,
            activation=activation,
            kernel_initializer="zeros",
            bias_initializer=keras.initializers.Constant(biases),
            name=name,
        )(features)
    model = keras.Model(inputs, heads if deep_supervision else heads["final"])
    return nnUNetTrainer(
        model=model,
        plan=plan,
        configuration="2d",
        train_config=TrainingConfig(checkpoint_dir=str(tmp_path), use_ema=False),
        auto_compile=False,
    )


@pytest.mark.parametrize(
    ("scales", "expected"),
    [
        (1, {"final": 1.0}),
        (2, {"final": 1.0, "aux_0": 0.0}),
        (4, {"final": 4 / 7, "aux_0": 2 / 7, "aux_1": 1 / 7, "aux_2": 0.0}),
    ],
)
def test_default_deep_supervision_weights_zero_only_the_coarsest_aux(tmp_path, scales, expected):
    trainer = _trainer(tmp_path, scales)
    losses, weights = trainer.create_loss()
    assert list(losses) == list(expected)
    assert weights == pytest.approx(expected)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_training_without_deep_supervision_has_no_loss_weights(tmp_path):
    trainer = _trainer(tmp_path, 2, deep_supervision=False)
    loss, weights = trainer.create_loss()
    assert callable(loss)
    assert weights is None


def test_coarsest_target_does_not_change_default_loss_but_can_be_reenabled(tmp_path):
    trainer = _trainer(tmp_path, 2)
    image = np.ones((1, 16, 16, 1), dtype=np.float32)
    label = np.zeros_like(image, dtype=np.int32)
    coarse = np.zeros((1, 8, 8, 1), dtype=np.int32)

    def loss(aux):
        trainer.model.reset_metrics()
        return trainer.model.test_on_batch(image, {"final": label, "aux_0": aux}, return_dict=True)[
            "loss"
        ]

    trainer.compile(jit_compile=False)
    np.testing.assert_allclose(loss(coarse), loss(1 - coarse))

    override = {"final": 0.25, "aux_0": 0.75}
    trainer.compile(jit_compile=False, loss_weights=override)
    assert trainer.loss_weights == override
    assert trainer._run_signature()["compile_config"]["loss_weights"] == override
    assert loss(1 - coarse) > loss(coarse) + 0.5


@pytest.mark.parametrize(
    ("fit_kwargs", "full_progress"),
    [({}, False), ({"verbose": 2}, False), ({"verbose": 0}, False), ({"verbose": 2}, True)],
    ids=["default", "epoch-only", "silent", "custom-progress"],
)
def test_training_progress_keeps_per_head_losses_in_history_and_csv(
    tmp_path, capsys, fit_kwargs, full_progress
):
    image = np.ones((1, 16, 16, 1), dtype=np.float32)
    targets = {
        name: np.ones((1, size, size, 1), dtype=np.int32)
        for name, size in (("final", 16), ("aux_0", 8), ("aux_1", 4))
    }

    class SingleBatch(keras.utils.PyDataset):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return image, targets

    trainer = _trainer(tmp_path, 3)
    trainer.cfg.n_epochs = 1
    trainer.cfg.iters_per_epoch = 1
    trainer.train_dataset = trainer.val_dataset = SingleBatch()
    trainer.compile(jit_compile=False)
    observed = {}
    callbacks = [keras.callbacks.LambdaCallback(on_epoch_end=lambda _, logs: observed.update(logs))]
    if full_progress:
        callbacks.append(keras.callbacks.ProgbarLogger())
    history = trainer.run(callbacks=callbacks, fit_kwargs=fit_kwargs)
    progress = capsys.readouterr().out

    if fit_kwargs.get("verbose") == 0:
        assert not progress
    else:
        assert "loss:" in progress
        assert ("final_foreground_dice:" in progress) is full_progress
        assert (" dice:" in progress) is not full_progress
        assert (" val_dice:" in progress) is not full_progress
        assert "val_loss:" in progress

    with (trainer.output_dir / "training_log.csv").open(newline="", encoding="utf-8") as stream:
        (row,) = csv.DictReader(stream)
    for metric in ("aux_0_loss", "aux_1_loss", "final_loss"):
        for name in (metric, f"val_{metric}"):
            assert (f"{name}:" in progress) is full_progress
            assert history[name][0] == pytest.approx(observed[name])
            assert history[name][0] == pytest.approx(float(row[name]))

    name = "val_dice_class_1"
    assert history[name][0] == pytest.approx(history["val_final_foreground_dice"][0])
    assert history[name][0] == pytest.approx(observed[name])
    assert history[name][0] == pytest.approx(float(row[name]))
    assert (f"{name}:" in progress) is (fit_kwargs.get("verbose") != 0)


@pytest.mark.unit
def test_region_progress_uses_manifest_names_without_changing_saved_scores(tmp_path, capsys):
    trainer = _trainer(tmp_path, 2, task_type="region_based")
    trainer.cfg.n_epochs = trainer.cfg.iters_per_epoch = 1
    trainer._validation_task = TaskSpec(
        "region_based",
        ["MRI"],
        {"background": 0, "edema": 2, "core": 1, "enhancing": 4},
        regions={"whole_tumor": [1, 2, 4], "tumor_core": [1, 4], "enhancing_tumor": [4]},
        regions_class_order=[2, 1, 4],
    )

    class OneBatch(keras.utils.PyDataset):
        def __init__(self, channels):
            super().__init__()
            self.channels = np.asarray(channels, dtype=np.float32)

        def __len__(self):
            return 1

        def __getitem__(self, index):
            image = np.ones((1, 16, 16, 1), dtype=np.float32)
            labels = {
                name: np.broadcast_to(self.channels, (1, size, size, 3))
                for name, size in (("final", 16), ("aux_0", 8))
            }
            return image, labels

    trainer.train_dataset = OneBatch([1, 0, 0])
    trainer.val_dataset = OneBatch([1, 1, 1])
    trainer.compile(jit_compile=False)
    history = trainer.run(fit_kwargs={"verbose": 2})
    progress = capsys.readouterr().out

    assert trainer._metric_monitor_name() == "val_final_foreground_dice"
    assert history["final_foreground_dice"] == pytest.approx([0.5])
    assert history["val_final_foreground_dice"] == pytest.approx([2 / 3])
    for name, abbreviation, training, validation in (
        ("whole_tumor", "wt", 1.0, 1.0),
        ("tumor_core", "tc", 0.0, 1.0),
        ("enhancing_tumor", "et", np.nan, 0.0),
    ):
        np.testing.assert_allclose(history[f"dice_{name}"], [training])
        np.testing.assert_allclose(history[f"val_dice_{name}"], [validation])
        for prefix in ("", "val_"):
            assert f" {prefix}dice_{name}:" in progress
            assert f" {prefix}dice_{abbreviation}:" not in progress
    assert " dice:" in progress and " val_dice:" in progress
    assert "final_foreground_dice:" not in progress


@pytest.mark.unit
@pytest.mark.parametrize("custom", [False, True], ids=["default-metric", "custom-metric"])
def test_validation_class_logs_follow_validation_frequency(tmp_path, custom):
    trainer = _trainer(tmp_path, 1, deep_supervision=False)
    trainer.cfg.n_epochs = 2
    trainer.cfg.iters_per_epoch = 1
    image = np.ones((1, 16, 16, 1), dtype=np.float32)
    label = np.ones_like(image, dtype=np.int32)

    class SingleBatch(keras.utils.PyDataset):
        def __init__(self, labels):
            super().__init__()
            self.labels = labels

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return image, self.labels

    trainer.train_dataset = SingleBatch(np.zeros_like(label))
    trainer.val_dataset = SingleBatch(label)
    trainer._validation_task = TaskSpec("multi_class", ["MRI"], {"background": 0, "RV": 1})
    compile_kwargs = {"metrics": [keras.metrics.SparseCategoricalAccuracy()]} if custom else {}
    trainer.compile(jit_compile=False, **compile_kwargs)
    history = trainer.run(fit_kwargs={"validation_freq": 2, "verbose": 0})
    monitor = "val_sparse_categorical_accuracy" if custom else "val_foreground_dice"
    assert trainer._metric_monitor_name() == monitor
    assert len(history[monitor]) == 1
    name = "val_dice_rv"
    with (trainer.output_dir / "training_log.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if custom:
        assert name not in history
        assert "dice_rv" not in history
        assert all(name not in row for row in rows)
    else:
        assert np.isnan(history[name][0])
        assert history[name][1] == history[monitor][0] == 0.0
        assert rows[0][monitor] == "NA"
        assert float(rows[1][monitor]) == 0.0
        assert len(history["dice_rv"]) == 2
        np.testing.assert_allclose([float(row[name]) for row in rows], history[name])
        np.testing.assert_allclose([float(row["dice_rv"]) for row in rows], history["dice_rv"])


@pytest.mark.unit
def test_training_only_csv_has_no_validation_columns(tmp_path):
    path = tmp_path / "training_log.csv"
    logger = TrainingCSVLogger(str(path), include_validation=False)
    logger.on_train_begin()
    logger.on_epoch_end(0, {"loss": 0.8, "dice_object": 0.6})
    logger.on_train_end()
    with path.open(newline="", encoding="utf-8") as stream:
        (row,) = csv.DictReader(stream)
    assert row == {"epoch": "0", "dice_object": "0.6", "loss": "0.8"}


@pytest.mark.unit
def test_resume_preserves_existing_csv_header(tmp_path):
    path = tmp_path / "training_log.csv"
    path.write_text("epoch,loss,val_foreground_dice\n0,1.2,0.4\n", encoding="utf-8")
    logger = TrainingCSVLogger(str(path), append=True)
    logger.on_train_begin()
    logger.on_epoch_end(1, {"loss": 0.8, "val_foreground_dice": 0.6, "val_dice_class_1": 0.6})
    logger.on_train_end()
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        {"epoch": "0", "loss": "1.2", "val_foreground_dice": "0.4"},
        {"epoch": "1", "loss": "0.8", "val_foreground_dice": "0.6"},
    ]


@pytest.mark.unit
def test_named_dice_keeps_existing_numbered_csv_column_on_resume(tmp_path):
    path = tmp_path / "training_log.csv"
    path.write_text("epoch,loss,val_dice_class_1\n0,1.2,0.4\n", encoding="utf-8")
    logger = TrainingCSVLogger(
        str(path), append=True, dice_columns={"val_dice_class_1": "val_dice_rv"}
    )
    logs = {"loss": 0.8, "val_dice_rv": 0.6}
    logger.on_train_begin()
    logger.on_epoch_end(1, logs)
    logger.on_train_end()
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[-1] == {"epoch": "1", "loss": "0.8", "val_dice_class_1": "0.6"}
    assert set(logs) == {"loss", "val_dice_rv"}


def _write_previous_signature(trainer, *, remove_effective_weights=False):
    trainer.run_metadata.update(fit_kwargs={}, callbacks=[])
    signature = trainer._run_signature()
    if remove_effective_weights:
        signature["compile_config"].pop("loss_weights", None)
    trainer.output_dir.mkdir(parents=True)
    path = trainer.output_dir / "training_run.json"
    path.write_text(json.dumps(signature), encoding="utf-8")


def test_resume_rejects_unrecorded_previous_default_weights(tmp_path):
    trainer = _trainer(tmp_path, 2)
    trainer.compile(jit_compile=False)
    _write_previous_signature(trainer, remove_effective_weights=True)
    with pytest.raises(ValueError, match="Cannot resume because training settings differ"):
        trainer.run(resume=True)


@pytest.mark.parametrize("explicit", [False, True], ids=["lone-final", "explicit-aux"])
def test_resume_accepts_unchanged_weights_from_older_runs(tmp_path, monkeypatch, explicit):
    trainer = _trainer(tmp_path, 2 if explicit else 1)
    options = {"loss_weights": {"final": 0.75, "aux_0": 0.25}} if explicit else {}
    trainer.compile(jit_compile=False, **options)
    _write_previous_signature(trainer, remove_effective_weights=True)
    history = keras.callbacks.History()
    history.history = {"loss": [1.0]}
    monkeypatch.setattr(trainer.model, "fit", lambda *_, **__: history)
    monkeypatch.setattr(trainer, "_save_checkpoint", lambda _: None)
    assert trainer.run(resume=True) == history.history
