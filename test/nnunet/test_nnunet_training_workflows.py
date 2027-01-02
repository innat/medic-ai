import csv
import json
from copy import copy
from functools import partial

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.recipes import SpatialOnlyPipeline, comparison_plan
from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    PerFoldFactory,
    TaskSpec,
    nnUNetPipeline,
    nnUNetTrainer,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.inference.predictor import resolve_predict_folds
from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
from medicai.trainers.nnunet.models.unet import UNet
from medicai.trainers.nnunet.training.checkpoints import read_backup_epoch


@pytest.mark.parametrize("option", ["batch_size", "steps_per_epoch"])
def test_pipeline_fit_keeps_plan_managed_arguments(tmp_path, option):
    pipeline = nnUNetPipeline(tmp_path)
    with pytest.raises(TypeError, match=rf"{option} are managed by nnUNetPipeline\.fit\(\)"):
        pipeline.fit(**{option: 2})
    assert not hasattr(pipeline, "train")


@pytest.mark.parametrize("kwargs", [{"x": object()}, {"cross_validation": CrossValidationConfig()}])
def test_refit_requires_the_entire_manifest_training_pool(tmp_path, kwargs):
    with pytest.raises(ValueError, match="refit requires the built-in.*without cross_validation"):
        nnUNetPipeline(tmp_path).fit(fold="all", **kwargs)


class _InterruptedTraining(RuntimeError):
    pass


class _BottleneckTrainer(nnUNetTrainer):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def create_network(self, network_context):
        config = copy(network_context.plan_config)
        config.max_filters = self.width
        return build_unet_from_config(config)

    def architecture_config(self, network_context):
        return {**super().architecture_config(network_context), "bottleneck_cap": self.width}


class _ObserveTraining(keras.callbacks.Callback):
    def __init__(self, observations, interrupt=False):
        super().__init__()
        self.observations = observations
        self.interrupt = interrupt

    def _optimizer_state(self):
        return [keras.ops.convert_to_numpy(var).copy() for var in self.model.optimizer.variables]

    def on_train_begin(self, logs=None):
        self.observations["restored_optimizer"] = self._optimizer_state()
        self.observations["restored_weights"] = self.model.get_weights()

    def on_epoch_begin(self, epoch, logs=None):
        self.observations.setdefault("epochs", []).append(epoch)
        lr = keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)
        self.observations.setdefault("learning_rates", []).append(float(lr))

    def on_test_end(self, logs=None):
        # Capture training state before the epoch-end EMA swap, like the backup.
        self.observations["optimizer"] = self._optimizer_state()
        self.observations["weights"] = self.model.get_weights()

    def on_epoch_end(self, epoch, logs=None):
        if self.interrupt:
            raise _InterruptedTraining("simulated interruption after checkpoint")


class _CountBatches(keras.callbacks.Callback):
    def __init__(self, counts):
        super().__init__()
        self.counts = counts

    def on_epoch_begin(self, epoch, logs=None):
        self.counts.append({"train": 0, "validation": 0})

    def on_train_batch_end(self, batch, logs=None):
        self.counts[-1]["train"] += 1

    def on_test_batch_end(self, batch, logs=None):
        self.counts[-1]["validation"] += 1


def _fixture_pipeline(
    tmp_path,
    task_type,
    configuration,
    monkeypatch,
    trainer_factory=None,
    *,
    image_resampling="linear",
    target_spacing=None,
    properties_dirname="properties",
):
    monkeypatch.setattr(pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", 2)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_VALIDATION_STEPS", 1)
    labels = {"background": 0, "object": 1}
    if task_type == "multi_class":
        labels["another_object"] = 2
    task = TaskSpec(channel_names=["T1"], class_names=labels)
    rng = np.random.default_rng(13)
    cases = []
    for case_index in range(3):
        case_id = f"case_{case_index:02d}"
        image_path = tmp_path / f"{case_id}_image.npy"
        label_path = tmp_path / f"{case_id}_label.npy"
        image = rng.uniform(0.5, 1.5, (16, 16, 16)).astype(np.float32)
        label = np.zeros(image.shape, dtype=np.int16)
        label[:, 2:7, 2:7] = 1
        if task_type == "multi_class":
            label[:, 8:14, 8:14] = 2
        image += label
        np.save(image_path, image)
        np.save(label_path, label)
        cases.append(CaseRecord(case_id, image_path, label_path, "DHW", (1.0, 1.0, 1.0)))

    manifest_path = tmp_path / "manifest.json"
    DatasetManifest(name="TrainingWorkflow", task=task, cases=cases).to_json(manifest_path)

    def open_pipeline(*, intensity_augmentation=False, output_path=None):
        kwargs = {} if trainer_factory is None else {"trainer": trainer_factory()}
        pipeline_class = nnUNetPipeline if intensity_augmentation else SpatialOnlyPipeline
        return pipeline_class(
            input_path=tmp_path,
            output_path=output_path or tmp_path / "models",
            **kwargs,
        )

    pipeline = open_pipeline()
    pipeline.analyze().raise_if_errors()
    plan = comparison_plan(pipeline, image_resampling)
    config = plan.configurations[configuration]
    if target_spacing is not None:
        config.target_spacing = target_spacing
        if configuration == "3d_fullres":
            plan.target_spacing = target_spacing
    # Keep the synthetic network affordable without altering production planning.
    config.batch_size = 2
    config.base_filters = 4
    config.max_filters = 8
    plan.preprocessed_properties_dirname = properties_dirname
    plan.selected_configuration = configuration
    plan.to_json(pipeline.plan_path)
    report = pipeline.preprocess(configurations=configuration, num_workers=1)
    assert report["configurations"][configuration]["processed_cases"] == [c.id for c in cases]
    return open_pipeline, config, CrossValidationConfig(n_folds=len(cases))


@pytest.mark.unit
def test_pipeline_rejects_the_retired_intensity_override(tmp_path):
    with pytest.raises(TypeError, match="intensity_augmentation"):
        nnUNetPipeline(tmp_path, intensity_augmentation=False)


@pytest.mark.unit
def test_pipeline_rejects_the_retired_resampling_override(tmp_path):
    with pytest.raises(TypeError, match="image_resampling"):
        nnUNetPipeline(tmp_path).plan(image_resampling="linear")


@pytest.mark.integration
def test_default_intensity_recipe_is_enabled_only_for_training_patches(tmp_path, monkeypatch):
    _fixture, _, cv = _fixture_pipeline(tmp_path, "binary", "2d", monkeypatch)
    pipeline = nnUNetPipeline(tmp_path)
    monkeypatch.setattr(pipeline_module, "build_pygrain_dataset", lambda dataset, **_: dataset)

    training = pipeline.dataset(cross_validation=cv)
    validation = pipeline.dataset(split="validation", cross_validation=cv)
    assert len(training.augmentor.intensity_recipe["stages"]) == 7
    assert training.augment and not validation.augment


@pytest.mark.integration
def test_jax_fullres_loader_enables_center_output_and_matches_reference(tmp_path, monkeypatch):
    if keras.config.backend() != "jax":
        pytest.skip("The optimized full-resolution path is JAX-only.")
    open_pipeline, _, cv = _fixture_pipeline(tmp_path, "multi_class", "3d_fullres", monkeypatch)
    pipeline = open_pipeline(intensity_augmentation=True)
    original = pipeline_module.AugmentationPipeline

    def full_grid(*args, **kwargs):
        return original(*args, **{**kwargs, "center_output": False})

    with monkeypatch.context() as scope:
        scope.setattr(pipeline_module, "build_pygrain_dataset", lambda dataset, **_: dataset)
        candidate = pipeline.dataset(cross_validation=cv, seed=19)
        scope.setattr(pipeline_module, "AugmentationPipeline", full_grid)
        reference = pipeline.dataset(cross_validation=cv, seed=19)

    assert candidate.augmentor._uses_center_output
    assert not reference.augmentor._uses_center_output
    image, targets = candidate._sample_batch(6, seed=19)
    expected_image, expected_targets = reference._sample_batch(6, seed=19)
    np.testing.assert_allclose(image, expected_image, rtol=2e-5, atol=2e-5)
    assert targets.keys() == expected_targets.keys()
    for key in targets:
        np.testing.assert_array_equal(targets[key], expected_targets[key])


@pytest.mark.integration
@pytest.mark.filterwarnings("error:.*shuffle=True.*grain dataset:UserWarning")
@pytest.mark.parametrize("configuration", ["2d", "3d_fullres"])
@pytest.mark.parametrize("task_type, channels", [("binary", 2), ("multi_class", 3)])
def test_categorical_training_from_saved_cache(
    tmp_path, monkeypatch, configuration, task_type, channels
):
    pytest.importorskip("grain")
    open_pipeline, config, cv = _fixture_pipeline(tmp_path, task_type, configuration, monkeypatch)
    pipeline = open_pipeline()
    pipeline.compile(jit_compile=False)
    history = pipeline.fit(cross_validation=cv, epochs=1, verbose=0)
    assert len(history["val_loss"]) == 1
    assert all(np.isfinite(values).all() for values in history.values())

    images, targets = next(iter(pipeline.dataset(split="validation", cross_validation=cv)))
    final_target = targets["final"]
    assert final_target.shape == (config.batch_size, *config.patch_size, 1)
    assert final_target.dtype == np.int32
    np.testing.assert_array_equal(np.unique(final_target), np.arange(channels))
    original_call = UNet.__call__

    def reject_eager_probe(self, inputs, *args, **kwargs):
        assert keras.backend.is_keras_tensor(
            inputs
        ), "load_model should not run an eager U-Net probe"
        return original_call(self, inputs, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(UNet, "__call__", reject_eager_probe)
        model = pipeline.load_model(checkpoint="final")
    prediction = keras.ops.convert_to_numpy(model(images[:1], training=False)["final"])
    assert prediction.shape == (1, *config.patch_size, channels)
    assert np.isfinite(prediction).all()
    (provenance_path,) = pipeline.output_path.rglob("training_run.json")
    provenance = json.loads(provenance_path.read_text())
    metadata = provenance["run_metadata"]
    assert "training_data" not in metadata  # No full cache scan for ordinary training.
    assert metadata["inference_mirror_axes"] == list(range(config.spatial_dims))
    assert "task_type" not in metadata["ensemble_contract"]["task"]
    assert provenance["task_type"] == "multi_class"
    assert "intensity_augmentation" not in metadata
    np.testing.assert_allclose(prediction.sum(axis=-1), 1.0, atol=1e-5)
    losses = pipeline._compiled_trainer.losses
    assert all(loss.from_logits for loss in losses.values())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("configuration", "resampling"),
    [("2d", "linear"), ("2d", "cubic_spline"), ("3d_fullres", "cubic_spline")],
    ids=["linear-slices", "cubic-slices", "cubic-volume"],
)
def test_default_intensity_recipe_trains_and_records_provenance(
    tmp_path, monkeypatch, configuration, resampling
):
    pytest.importorskip("grain")
    spacing = [1.25] * (2 if configuration == "2d" else 3) if resampling == "cubic_spline" else None
    open_pipeline, config, cv = _fixture_pipeline(
        tmp_path,
        "binary",
        configuration,
        monkeypatch,
        image_resampling=resampling,
        target_spacing=spacing,
    )
    pipeline = nnUNetPipeline(tmp_path)
    if spacing is not None:
        expected_grid = (16, 13, 13) if configuration == "2d" else (13, 13, 13)
        with np.load(pipeline.preprocessed_dir / configuration / "case_00.npz") as cached:
            assert cached["image"].shape == (*expected_grid, 1)
            assert set(np.unique(cached["label"])) <= {0, 1}
    pipeline.compile(jit_compile=False)
    preview, targets = next(iter(pipeline.dataset(cross_validation=cv, num_threads=1)))
    assert preview.shape == (config.batch_size, *config.patch_size, 1)
    assert np.isfinite(preview).all()
    assert set(np.unique(targets["final"])) <= {0, 1}
    history = pipeline.fit(cross_validation=cv, epochs=1, verbose=0)
    assert np.isfinite(history["loss"]).all() and np.isfinite(history["val_loss"]).all()
    (path,) = pipeline.output_path.rglob("training_run.json")
    provenance = json.loads(path.read_text())
    assert provenance.get("image_resampling", "linear") == resampling
    assert provenance["normalization_version"] == 2
    assert provenance["run_metadata"]["ensemble_contract"]["normalization_version"] == 2
    recipe = provenance["run_metadata"]["intensity_augmentation"]
    assert recipe["version"] == 1
    assert recipe["jit_compile"] == (keras.config.backend() == "jax")
    assert recipe["seed"] == pipeline_module._DEFAULT_SEED
    assert recipe["stages"][0]["stddev_range"] == [0.0, 0.1]
    assert recipe["stages"][4]["transform"] == "low_resolution"
    assert recipe["stages"][4]["ignore_axes"] == []
    if spacing is not None:
        reopened = nnUNetPipeline(tmp_path)
        result = reopened.evaluate(save_probabilities=True)
        assert result["source_provenance"] == "verified"
        (case,) = result["metric_per_case"]
        assert np.load(case["prediction_file"]).shape == (16, 16, 16)
        with np.load(case["probabilities_file"]) as archive:
            assert archive["probabilities"].shape == (16, 16, 16, 2)
            assert archive["channel_names"].tolist() == ["background", "object"]
            assert np.isfinite(archive["probabilities"]).all()
    spatial_only = open_pipeline(output_path=pipeline.output_path)
    spatial_only.compile(jit_compile=False)
    with pytest.raises(ValueError, match="training settings differ"):
        spatial_only.fit(cross_validation=cv, epochs=1, verbose=0, resume=True)


@pytest.mark.integration
def test_default_intensity_requires_and_uses_cached_normalization_mask(tmp_path, monkeypatch):
    pytest.importorskip("grain")
    _, _, cv = _fixture_pipeline(tmp_path, "binary", "2d", monkeypatch)
    pipeline = nnUNetPipeline(tmp_path)
    fingerprint = json.loads(pipeline.fingerprint_path.read_text())
    fingerprint["use_mask_for_norm"] = {"T1": True}
    pipeline.fingerprint_path.write_text(json.dumps(fingerprint))
    with pytest.raises(ValueError, match="normalization masks"):
        pipeline.dataset(cross_validation=cv)
    images, _ = next(iter(pipeline.dataset(split="validation", cross_validation=cv, num_threads=1)))
    assert np.isfinite(images).all()
    report = pipeline.preprocess(configurations="2d", num_workers=1)["configurations"]["2d"]
    assert len(report["processed_cases"]) == 3
    with np.load(pipeline.preprocessed_dir / "2d" / "case_00.npz") as archive:
        mask = archive["normalization_mask"]
        assert mask.dtype == np.bool_
        assert mask.shape == archive["image"].shape[:-1]
        assert mask.all()
    second = pipeline.preprocess(configurations="2d", num_workers=1)["configurations"]["2d"]
    assert len(second["skipped_cases"]) == 3
    images, _ = next(iter(pipeline.dataset(cross_validation=cv, num_threads=1)))
    assert np.isfinite(images).all()


@pytest.mark.integration
@pytest.mark.filterwarnings("error:Your input ran out of data:UserWarning")
@pytest.mark.parametrize(
    "validation_steps", [None, 2], ids=["default-validation", "explicit-validation"]
)
def test_multi_epoch_training_preserves_batch_budget(tmp_path, monkeypatch, validation_steps):
    pytest.importorskip("grain")
    open_pipeline, _, cv = _fixture_pipeline(tmp_path, "binary", "2d", monkeypatch)
    pipeline = open_pipeline()
    pipeline.compile(jit_compile=False)

    counts = []
    history = pipeline.fit(
        cross_validation=cv,
        epochs=2,
        validation_steps=validation_steps,
        callbacks=[PerFoldFactory(lambda: _CountBatches(counts))],
        verbose=0,
    )
    assert counts == [{"train": 2, "validation": validation_steps or 1}] * 2
    assert len(history["val_loss"]) == 2 and np.isfinite(history["val_loss"]).all()
    scores = history["val_final_foreground_dice"]
    np.testing.assert_allclose(
        history["val_foreground_dice_ema"], [scores[0], 0.9 * scores[0] + 0.1 * scores[1]]
    )
    assert sum(1 for _ in pipeline.dataset(cross_validation=cv)) == 2
    assert sum(1 for _ in pipeline.dataset(split="validation", cross_validation=cv)) == 1


@pytest.mark.integration
@pytest.mark.parametrize("width", [None, 12], ids=["default-trainer", "custom-bottleneck"])
def test_resume_restores_epoch_optimizer_and_schedule(tmp_path, monkeypatch, width):
    pytest.importorskip("grain")
    factory = None
    if width is not None:
        factory = partial(_BottleneckTrainer, width)
        monkeypatch.setattr(
            pipeline_module,
            "TrainingConfig",
            partial(pipeline_module.TrainingConfig, save_every_n_epochs=2),
        )
    open_pipeline, _, cv = _fixture_pipeline(tmp_path, "binary", "2d", monkeypatch, factory)
    pipeline = open_pipeline()
    pipeline.compile(jit_compile=False)
    before, after = {}, {}
    fit = dict(cross_validation=cv, epochs=2, resume=True, validation_steps=1, verbose=0)
    with pytest.raises(_InterruptedTraining, match="simulated interruption"):
        pipeline.fit(
            **fit,
            callbacks=[PerFoldFactory(lambda: _ObserveTraining(before, interrupt=True))],
        )

    backups = list(pipeline.output_path.rglob("training_backup"))
    assert len(backups) == 1 and any(backups[0].iterdir())
    assert before["epochs"] == [0]
    assert int(before["optimizer"][0]) == 2
    state_path = backups[0].parent / "best_checkpoint.json"
    assert not state_path.with_name("checkpoint_latest.weights.h5").exists()
    assert not state_path.with_name("final_model.weights.h5").exists()
    previous_best = json.loads(state_path.read_text())
    assert previous_best["epoch"] == 0
    assert previous_best["ema"] == previous_best["best"]

    pipeline = open_pipeline()
    pipeline.compile(jit_compile=False)
    with pytest.raises(ValueError, match="training settings differ"):
        pipeline.fit(
            **{**fit, "epochs": 3},
            callbacks=[PerFoldFactory(lambda: _ObserveTraining(after))],
        )
    history = pipeline.fit(**fit, callbacks=[PerFoldFactory(lambda: _ObserveTraining(after))])
    assert after["epochs"] == [1]
    assert int(after["optimizer"][0]) == 4
    assert len(before["optimizer"]) == len(after["restored_optimizer"])
    for saved, restored in zip(before["optimizer"], after["restored_optimizer"], strict=True):
        np.testing.assert_array_equal(saved, restored)
    for saved, restored in zip(before["weights"], after["restored_weights"], strict=True):
        np.testing.assert_array_equal(saved, restored)
    np.testing.assert_allclose(before["learning_rates"], [0.01], rtol=1e-6)
    np.testing.assert_allclose(after["learning_rates"], [0.01 * 0.5**0.9], rtol=1e-6)
    assert len(history["val_loss"]) == 1 and np.isfinite(history["val_loss"]).all()
    assert not backups[0].exists()
    resumed_state = json.loads(state_path.read_text())
    assert resumed_state["epoch"] == 1
    np.testing.assert_allclose(
        resumed_state["ema"],
        0.9 * previous_best["ema"] + 0.1 * history["val_final_foreground_dice"][0],
    )
    assert resumed_state["best"] == max(previous_best["best"], resumed_state["ema"])

    if width is not None:
        snapshot = open_pipeline()
        sample, _ = next(iter(snapshot.dataset(split="validation", cross_validation=cv)))
        sample = sample[:1]
        for name in ("best", "latest", "final"):
            model = snapshot.load_model(checkpoint=name)
            assert model.max_filters == width
            prediction = keras.ops.convert_to_numpy(model(sample, training=False)["final"])
            assert prediction.shape == (*sample.shape[:-1], 2)
            assert np.isfinite(prediction).all()
        expected = pipeline._compiled_trainer.model(sample, training=False)["final"]
        np.testing.assert_allclose(prediction, keras.ops.convert_to_numpy(expected), atol=1e-6)
        wrong_recipe = nnUNetPipeline(
            snapshot.input_path, output_path=snapshot.output_path, trainer=_BottleneckTrainer(16)
        )
        with pytest.raises(ValueError, match="Checkpoint provenance is incompatible"):
            wrong_recipe.load_model(checkpoint="final")


@pytest.mark.integration
def test_resume_matches_uninterrupted_builtin_stream(tmp_path, monkeypatch):
    pytest.importorskip("grain")
    open_pipeline, _, cv = _fixture_pipeline(tmp_path, "binary", "2d", monkeypatch)
    fit = dict(cross_validation=cv, epochs=2, resume=True, validation_steps=1, verbose=0)

    keras.utils.set_random_seed(19)
    full = open_pipeline(output_path=tmp_path / "uninterrupted")
    full.compile(jit_compile=False)
    expected, stopped, resumed = {}, {}, {}
    full_history = full.fit(**fit, callbacks=[PerFoldFactory(lambda: _ObserveTraining(expected))])

    keras.utils.set_random_seed(19)
    interrupted = open_pipeline()
    interrupted.compile(jit_compile=False)
    with pytest.raises(_InterruptedTraining):
        interrupted.fit(
            **fit, callbacks=[PerFoldFactory(lambda: _ObserveTraining(stopped, interrupt=True))]
        )

    for raw in tmp_path.glob("case_*.npy"):
        raw.rename(raw.with_suffix(".offline"))
    (run_path,) = interrupted.output_path.rglob("training_run.json")
    backup = json.loads(run_path.read_text(encoding="utf-8"))
    validation_sources = backup["run_metadata"].pop("validation_sources")
    run_path.write_text(json.dumps(backup), encoding="utf-8")
    continued = open_pipeline()
    continued.compile(jit_compile=False)
    resumed_history = continued.fit(
        **fit, callbacks=[PerFoldFactory(lambda: _ObserveTraining(resumed))]
    )
    recovered = json.loads(run_path.read_text(encoding="utf-8"))
    assert recovered["run_metadata"]["validation_sources"] == validation_sources
    assert expected["epochs"] == [0, 1] and resumed["epochs"] == [1]
    assert int(resumed["optimizer"][0]) == int(expected["optimizer"][0]) == 4
    for key in ("weights", "optimizer"):
        for value, reference in zip(resumed[key], expected[key], strict=True):
            np.testing.assert_allclose(value, reference, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(resumed_history["val_loss"], full_history["val_loss"][1:], atol=1e-6)
    name = "val_dice_object"
    np.testing.assert_allclose(resumed_history[name], full_history[name][1:], atol=1e-6)
    (log_path,) = continued.output_path.rglob("training_log.csv")
    with log_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["epoch"]) for row in rows] == [0, 1]
    np.testing.assert_allclose([float(row[name]) for row in rows], full_history[name], atol=1e-6)


@pytest.mark.integration
def test_refit_uses_all_cases_and_resumes_without_validation(tmp_path, monkeypatch):
    pytest.importorskip("grain")
    monkeypatch.setattr(
        pipeline_module,
        "TrainingConfig",
        partial(pipeline_module.TrainingConfig, save_every_n_epochs=1),
    )
    open_pipeline, _, _ = _fixture_pipeline(tmp_path, "binary", "2d", monkeypatch)
    fit = dict(fold="all", epochs=2, resume=True, verbose=0)
    pipeline = open_pipeline()
    pipeline.compile(jit_compile=False)
    with pytest.raises(_InterruptedTraining):
        pipeline.fit(
            **fit, callbacks=[PerFoldFactory(lambda: _ObserveTraining({}, interrupt=True))]
        )
    (run_path,) = pipeline.output_path.rglob("training_run.json")
    folder = run_path.parent
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    plan = pipeline_module.nnUNetPlan.from_json(pipeline.plan_path)
    saved = json.loads(run_path.read_text(encoding="utf-8"))
    assert saved["fold"] == "all" and folder.name == "fold_all"
    assert saved["run_metadata"]["fold_train_cases"] == [case.id for case in manifest.cases]
    assert saved["run_metadata"]["fold_validation_cases"] == []
    assert saved["run_metadata"]["n_folds"] is None
    assert not (pipeline.plan_path.parent / plan.splits_file).exists()
    assert (folder / "checkpoint_latest.weights.h5").is_file()
    assert not (folder / "final_model.weights.h5").exists()

    pipeline = open_pipeline()
    pipeline.compile(jit_compile=False)
    observations = {}
    history = pipeline.fit(
        **fit, callbacks=[PerFoldFactory(lambda: _ObserveTraining(observations))]
    )
    assert observations["epochs"] == [1]
    assert int(observations["restored_optimizer"][0]) == 2
    assert (
        int(keras.ops.convert_to_numpy(pipeline._compiled_trainer.model.optimizer.iterations)) == 4
    )
    assert np.isfinite(history["loss"]).all()
    assert not any(key.startswith("val_") for key in history)
    assert not (folder / "best_model.weights.h5").exists()
    assert not (folder / "training_backup").exists()

    # Numbered-fold discovery never includes the final-refit weights.
    numbered = folder.with_name("fold_0")
    numbered.mkdir()
    (numbered / "final_model.weights.h5").touch()
    assert resolve_predict_folds("all", "final", folder.parent) == (0,)

    pipeline = open_pipeline()
    model = pipeline.load_model(fold="all")
    assert model.nnunet_output_spec["fold"] == "all"
    destination = tmp_path / "refit.npy"
    archive = tmp_path / "refit.npz"
    source = tmp_path / "unseen.npy"
    image = np.random.default_rng(20).uniform(0.5, 1.5, (16, 16, 16)).astype(np.float32)
    np.save(source, image)
    pipeline.predict(
        source, destination, folds="refit", probabilities_path=archive, input_layout="DHW", tta=[]
    )
    assert np.load(destination).shape == image.shape
    with np.load(archive) as saved_prediction:
        assert saved_prediction["folds"].tolist() == ["all"]
    with pytest.raises(ValueError, match="no held-out"):
        pipeline.evaluate(fold="all")


@pytest.mark.integration
def test_refit_can_use_an_explicit_external_validation_batch(tmp_path, monkeypatch):
    pytest.importorskip("grain")
    open_pipeline, config, _ = _fixture_pipeline(tmp_path, "multi_class", "2d", monkeypatch)
    pipeline = open_pipeline()
    pipeline.compile(jit_compile=False)
    spec = pipeline._compiled_trainer.output_spec
    image = np.ones((1, *config.patch_size, 1), dtype=np.float32)
    targets = {
        name: np.ones(
            (1, *(round(size * scale) for size, scale in zip(config.patch_size, scales)), 1),
            dtype=np.int32,
        )
        for name, scales in spec.scales.items()
    }
    history = pipeline.fit(fold="all", epochs=1, validation_data=(image, targets), verbose=0)
    assert np.isfinite(history["val_loss"]).all()
    assert list(pipeline.output_path.rglob("fold_all/best_model.weights.h5"))


@pytest.mark.integration
def test_resume_rejects_changed_cached_data_and_manifest(tmp_path, monkeypatch):
    pytest.importorskip("grain")
    open_pipeline, _, cv = _fixture_pipeline(
        tmp_path, "binary", "2d", monkeypatch, properties_dirname="case_properties"
    )
    fit = dict(cross_validation=cv, epochs=2, resume=True, validation_steps=1, verbose=0)
    pipeline = open_pipeline()
    pipeline.compile(jit_compile=False)
    with pytest.raises(_InterruptedTraining):
        pipeline.fit(
            **fit, callbacks=[PerFoldFactory(lambda: _ObserveTraining({}, interrupt=True))]
        )

    (run_path,) = pipeline.output_path.rglob("training_run.json")
    original_run = run_path.read_bytes()
    metadata = json.loads(original_run)["run_metadata"]
    train_id = metadata["fold_train_cases"][0]
    val_id = metadata["fold_validation_cases"][0]
    cache_dir = pipeline.preprocessed_dir / "2d"
    properties = cache_dir / "case_properties" / f"{train_id}.json"

    def try_resume(message):
        reopened = open_pipeline()
        reopened.compile(jit_compile=False)
        with pytest.raises(ValueError, match=message):
            reopened.fit(**fit, callbacks=[PerFoldFactory(lambda: _ObserveTraining({}))])
        assert run_path.read_bytes() == original_run

    for case_id in (train_id, val_id):
        cache = cache_dir / f"{case_id}.npz"
        original_cache = cache.read_bytes()
        with np.load(cache, allow_pickle=False) as archive:
            arrays = dict(archive)
        arrays["image"] = arrays["image"] + 1
        np.savez_compressed(cache, **arrays)
        try_resume(rf"preprocessed data changed.*{case_id}")
        cache.write_bytes(original_cache)

    original_properties = properties.read_bytes()
    changed = json.loads(original_properties)
    changed["class_locations"] = {}
    properties.write_text(json.dumps(changed), encoding="utf-8")
    try_resume(rf"preprocessed data changed.*{train_id}")
    properties.write_bytes(original_properties)

    manifest = json.loads(pipeline.manifest_file.read_text(encoding="utf-8"))
    manifest["cases"][0]["spacing"] = [1.0, 1.0, 2.0]
    pipeline.manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    try_resume("dataset manifest changed")


def test_resume_requires_recorded_training_data():
    from medicai.trainers.nnunet.training.provenance import require_same_training_inputs

    with pytest.raises(ValueError, match="saved run does not identify its preprocessed data"):
        require_same_training_inputs(None, {"manifest_sha256": "fixture", "cases": {}})


@pytest.mark.parametrize("state", [{}, {"epoch": 3, "batch": 0}, {"epoch": 1, "batch": 2}])
def test_resume_rejects_invalid_backup_epoch(tmp_path, state):
    (tmp_path / "latest.weights.h5").touch()
    (tmp_path / "training_metadata.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot recover the saved training epoch"):
        read_backup_epoch(tmp_path, n_epochs=2)
