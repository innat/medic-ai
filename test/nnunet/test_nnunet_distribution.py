import json
from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_atomic_recovery import (
    AtomicEpochBackup,
    read_atomic_epoch,
)
from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    PerFoldFactory,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.training import trainer as trainer_module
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
        self.observations["lr"].append(float(logs["learning_rate"]))
        self.observations["final"] = self.state()
        if self.interrupt:
            raise InterruptFit("stop after the epoch backup")

    def state(self):
        return [
            np.asarray(variable).copy()
            for variable in [*self.model.weights, *self.model.optimizer.variables]
        ]


def make_pipeline(root, monkeypatch, spatial_dims):
    monkeypatch.setattr(pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", 1)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_VALIDATION_STEPS", 1)
    cases = []
    rng = np.random.default_rng(17)
    configuration = "2d" if spatial_dims == 2 else "3d_fullres"
    layout = "HW" if spatial_dims == 2 else "DHW"
    for index in range(3):
        shape = (24, 28) if spatial_dims == 2 else (16, 16, 16)
        mask = np.zeros(shape, dtype=np.int16)
        mask[..., 5:15, 4 + index : 13 + index] = 1
        mask[..., : 4 + index, :6] = 2
        if spatial_dims == 3:
            mask[:2] = 0
            mask[-2:] = 0
        image_path, label_path = root / f"image_{index}.npy", root / f"label_{index}.npy"
        np.save(image_path, rng.normal(size=mask.shape).astype(np.float32) + mask)
        np.save(label_path, mask)
        cases.append(
            CaseRecord(f"case_{index}", image_path, label_path, spacing=(1.0,) * spatial_dims)
        )
    pipeline = nnUNetPipeline(root)
    DatasetManifest(
        TaskSpec(["MRI"], {"background": 0, "object": 1}, ignore_class_ids=[2]),
        cases,
        spatial_dims=spatial_dims,
        input_layout=layout,
    ).to_json(pipeline.manifest_file)
    plan = pipeline.plan()
    network = plan.get_configuration(configuration)
    network.base_filters = 4
    network.max_filters = 8
    network.batch_size = 2
    plan.selected_configuration = configuration
    plan.to_json(pipeline.plan_path)
    pipeline.preprocess(configurations=configuration, num_workers=1)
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
    batch, metadata = resolve_training_batch(13, None, mesh)
    assert batch == 26 and metadata["per_device_batch_size"] == 13
    assert metadata["batch_policy"] == "per_device"
    assert resolve_training_batch(13, None, None) == (13, None)
    with pytest.raises(ValueError, match="must be divisible"):
        resolve_training_batch(13, "global", mesh)


@pytest.mark.integration
@pytest.mark.parametrize("spatial_dims", [2, 3], ids=["native-2d", "native-3d"])
@pytest.mark.parametrize("atomic", [False, True], ids=["stock-backup", "atomic-prototype"])
def test_single_host_data_parallel_fit_and_resume(tmp_path, monkeypatch, spatial_dims, atomic):
    if keras.config.backend() != "jax":
        pytest.skip("nnU-Net data-parallel training currently requires JAX.")
    devices = keras.distribution.list_devices()
    if len(devices) < 2:
        pytest.skip("Two JAX devices are required, including virtual CPU devices.")
    pytest.importorskip("grain")
    if atomic:
        monkeypatch.setattr(keras.callbacks, "BackupAndRestore", AtomicEpochBackup)
        monkeypatch.setattr(trainer_module, "read_backup_epoch", read_atomic_epoch)
    pipeline = make_pipeline(tmp_path, monkeypatch, spatial_dims)
    cv = CrossValidationConfig(n_folds=3)
    fit = dict(cross_validation=cv, epochs=2, resume=True, verbose=0)
    distribution = keras.distribution.DataParallel(devices=devices[:2])
    builder = pipeline_module.build_pygrain_dataset
    batch_sizes = []
    stream_start_epochs = []

    def record_stream(dataset, **kwargs):
        batch_sizes.append(dataset.batch_size)
        stream_start_epochs.append(kwargs["start_epoch"])
        assert keras.distribution.distribution() is None
        return builder(dataset, **kwargs)

    monkeypatch.setattr(pipeline_module, "build_pygrain_dataset", record_stream)
    before, after = {"epochs": [], "lr": []}, {"epochs": [], "lr": []}
    with distribution.scope():
        with pytest.raises(ValueError, match="built-in"):
            pipeline.fit(x=object())
        with pytest.raises(InterruptFit, match="epoch backup"):
            pipeline.fit(
                **fit,
                callbacks=[PerFoldFactory(lambda: ObserveFit(before, interrupt=True))],
            )
    assert batch_sizes == [4, 4]
    (signature_path,) = pipeline.output_path.rglob("training_run.json")
    metadata = json.loads(signature_path.read_text())["run_metadata"]
    assert metadata["batch_size"] == 4
    assert metadata["distribution"]["batch_policy"] == "per_device"
    assert metadata["distribution"]["per_device_batch_size"] == 2
    assert metadata["distribution"]["devices"] == devices[:2]
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    assert plan.get_configuration(plan.selected_configuration).batch_size == 2

    reopened = nnUNetPipeline(tmp_path)
    with distribution.scope():
        with pytest.raises(ValueError, match="training settings differ"):
            reopened.fit(
                **fit,
                batch_policy="global",
                callbacks=[PerFoldFactory(lambda: ObserveFit(after))],
            )
        history = reopened.fit(
            **fit,
            batch_policy="per_device",
            callbacks=[PerFoldFactory(lambda: ObserveFit(after))],
        )
    assert batch_sizes == [4, 4, 2, 2, 4, 4, 4]
    assert stream_start_epochs == [0, 0, 0, 0, 0, 0, 1]
    assert before["epochs"] == [0] and after["epochs"] == [1]
    assert before["lr"] + after["lr"] == pytest.approx([0.01, 0.01 * 0.5**0.9])
    for saved, restored in zip(before["final"], after["initial"], strict=True):
        np.testing.assert_array_equal(saved, restored)
    assert np.isfinite(history["val_loss"]).all()
    assert int(np.asarray(reopened._compiled_trainer.model.optimizer.iterations)) == 2

    assert keras.distribution.distribution() is None
    images, _ = next(iter(reopened.dataset(split="validation", cross_validation=cv)))
    assert len(images) == 2
    selected = reopened.load_model(checkpoint="final")
    assert selected(images[:1], training=False)["final"].shape == (*images[:1].shape[:-1], 2)
