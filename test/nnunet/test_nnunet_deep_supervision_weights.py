import csv
import json

import keras
import numpy as np
import pytest

from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig, nnUNetPlan


def _trainer(tmp_path, n_scales, *, deep_supervision=True):
    patch = (16, 16)
    config = NetworkConfig(
        spatial_dims=2,
        patch_size=patch,
        n_pooling=n_scales,
        n_classes=2,
        deep_supervision=deep_supervision,
    )
    plan = nnUNetPlan(task_type="multi_class", network_type="2d", plan_2d=config)
    inputs = keras.Input((*patch, 1))
    heads = {}
    features = inputs
    for level in range(n_scales if deep_supervision else 1):
        if level:
            features = keras.layers.AveragePooling2D(pool_size=2)(features)
        name = f"aux_{level - 1}" if level else "final"
        heads[name] = keras.layers.Conv2D(
            2,
            1,
            activation="softmax",
            kernel_initializer="zeros",
            bias_initializer=keras.initializers.Constant([2.0, -2.0]),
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
        assert "final_foreground_dice:" in progress
        assert "val_loss:" in progress

    with (trainer.output_dir / "training_log.csv").open(newline="", encoding="utf-8") as stream:
        (row,) = csv.DictReader(stream)
    for metric in ("aux_0_loss", "aux_1_loss", "final_loss"):
        for name in (metric, f"val_{metric}"):
            assert (f"{name}:" in progress) is full_progress
            assert history[name][0] == pytest.approx(observed[name])
            assert history[name][0] == pytest.approx(float(row[name]))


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
