import json
from types import SimpleNamespace

import keras
import numpy as np
import pytest

from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    PerFoldFactory,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.training.distribution import resolve_training_batch
from medicai.trainers.nnunet.utils.config import nnUNetPlan


class InterruptFit(RuntimeError):
    pass


class ObserveFit(keras.callbacks.Callback):
    def __init__(self, observations, interrupt=False):
        super().__init__()
        self.observations = observations
        self.interrupt = interrupt

    def on_train_begin(self, logs=None):
        self.observations["initial"] = self.state()

    def on_epoch_end(self, epoch, logs=None):
        self.observations["epochs"].append(epoch)
        self.observations["final"] = self.state()
        if self.interrupt:
            raise InterruptFit("stop after the epoch backup")

    def state(self):
        return [
            np.asarray(variable).copy()
            for variable in [*self.model.weights, *self.model.optimizer.variables]
        ]


def make_pipeline(root, monkeypatch):
    monkeypatch.setattr(pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", 1)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_VALIDATION_STEPS", 1)
    cases = []
    rng = np.random.default_rng(17)
    for index in range(3):
        mask = np.zeros((24, 28), dtype=np.int16)
        mask[5:15, 4 + index : 13 + index] = 1
        mask[: 4 + index, :6] = 2
        image_path, label_path = root / f"image_{index}.npy", root / f"label_{index}.npy"
        np.save(image_path, rng.normal(size=mask.shape).astype(np.float32) + mask)
        np.save(label_path, mask)
        cases.append(CaseRecord(f"case_{index}", image_path, label_path))
    pipeline = nnUNetPipeline(root)
    DatasetManifest(
        TaskSpec("binary", ["MRI"], {"background": 0, "object": 1}, ignore_class_ids=[2]),
        cases,
        spatial_dims=2,
        input_layout="HW",
    ).to_json(pipeline.manifest_file)
    plan = pipeline.plan()
    plan.plan_2d.base_filters = 4
    plan.plan_2d.max_filters = 8
    plan.plan_2d.batch_size = 2
    plan.to_json(pipeline.plan_path)
    pipeline.preprocess(num_workers=1)
    return pipeline


@pytest.mark.unit
@pytest.mark.parametrize("policy", ["per_device", "invalid"])
def test_batch_policy_requires_an_active_mesh_or_global_default(tmp_path, policy):
    with pytest.raises(ValueError, match="batch_policy"):
        nnUNetPipeline(tmp_path).fit(batch_policy=policy)


@pytest.mark.unit
def test_global_and_per_device_batches_use_equal_shards():
    mesh = SimpleNamespace(device_mesh=SimpleNamespace(devices=["gpu:0", "gpu:1"]))
    batch, metadata = resolve_training_batch(12, "global", mesh)
    assert batch == 12 and metadata["per_device_batch_size"] == 6
    batch, metadata = resolve_training_batch(12, "per_device", mesh)
    assert batch == 24 and metadata["per_device_batch_size"] == 12
    with pytest.raises(ValueError, match="must be divisible"):
        resolve_training_batch(13, "global", mesh)


@pytest.mark.integration
def test_single_host_data_parallel_fit_and_resume(tmp_path, monkeypatch):
    if keras.config.backend() != "jax":
        pytest.skip("nnU-Net data-parallel training currently requires JAX.")
    devices = keras.distribution.list_devices()
    if len(devices) < 2:
        pytest.skip("Two JAX devices are required, including virtual CPU devices.")
    pytest.importorskip("grain")
    pipeline = make_pipeline(tmp_path, monkeypatch)
    cv = CrossValidationConfig(n_folds=3)
    fit = dict(cross_validation=cv, epochs=2, resume=True, verbose=0)
    distribution = keras.distribution.DataParallel(devices=devices[:2])
    builder = pipeline_module.build_pygrain_dataset
    batch_sizes = []

    def record_stream(dataset, **kwargs):
        batch_sizes.append(dataset.batch_size)
        assert keras.distribution.distribution() is None
        return builder(dataset, **kwargs)

    monkeypatch.setattr(pipeline_module, "build_pygrain_dataset", record_stream)
    before, after = {"epochs": []}, {"epochs": []}
    with distribution.scope():
        with pytest.raises(ValueError, match="built-in"):
            pipeline.fit(x=object())
        with pytest.raises(InterruptFit, match="epoch backup"):
            pipeline.fit(
                **fit,
                batch_policy="per_device",
                callbacks=[PerFoldFactory(lambda: ObserveFit(before, interrupt=True))],
            )
    assert batch_sizes == [4, 4]
    (signature_path,) = pipeline.output_path.rglob("training_run.json")
    metadata = json.loads(signature_path.read_text())["run_metadata"]
    assert metadata["batch_size"] == 4
    assert metadata["distribution"]["per_device_batch_size"] == 2
    assert metadata["distribution"]["devices"] == devices[:2]
    assert nnUNetPlan.from_json(pipeline.plan_path).plan_2d.batch_size == 2

    reopened = nnUNetPipeline(tmp_path)
    with distribution.scope():
        with pytest.raises(ValueError, match="training settings differ"):
            reopened.fit(**fit, callbacks=[PerFoldFactory(lambda: ObserveFit(after))])
        history = reopened.fit(
            **fit,
            batch_policy="per_device",
            callbacks=[PerFoldFactory(lambda: ObserveFit(after))],
        )
    assert batch_sizes == [4, 4, 2, 2, 4, 4, 4]
    assert before["epochs"] == [0] and after["epochs"] == [1]
    for saved, restored in zip(before["final"], after["initial"], strict=True):
        np.testing.assert_array_equal(saved, restored)
    assert np.isfinite(history["val_loss"]).all()
    assert int(np.asarray(reopened._compiled_trainer.model.optimizer.iterations)) == 2

    assert keras.distribution.distribution() is None
    images, _ = next(iter(reopened.dataset(split="validation", cross_validation=cv)))
    assert len(images) == 2
    selected = reopened.load_model(checkpoint="final")
    assert selected(images[:1], training=False)["final"].shape == images[:1].shape
