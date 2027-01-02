import os

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import _array_digest
from benchmarks.trainer_benchmark.nnunet.training.nnunet_backend_training import (
    _environment,
    _replay_builder,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _write_json

pytestmark = pytest.mark.unit


def test_nightly_torch_uses_a_separate_keras_install(tmp_path):
    base = {"PYTHONPATH": "base", "KERAS_BACKEND": "jax"}
    stable = _environment("torch_stable_live", tmp_path, base)
    nightly = _environment("torch_nightly_live", tmp_path, base)
    tf = _environment("tensorflow_replay", tmp_path, base)
    assert stable["KERAS_BACKEND"] == nightly["KERAS_BACKEND"] == "torch"
    assert tf["KERAS_BACKEND"] == "tensorflow"
    assert stable["PYTHONPATH"] == tf["PYTHONPATH"] == "base"
    assert nightly["PYTHONPATH"].split(os.pathsep) == [str(tmp_path), "base"]
    assert base["KERAS_BACKEND"] == "jax"


def test_replay_repeats_in_order_without_mixing_training_and_validation(tmp_path):
    pytest.importorskip("grain")
    manifest = {}
    for split, offset in (("train", 0), ("validation", 2)):
        manifest[split] = []
        for i in range(2):
            batch = {"image": np.array([offset + i]), "target_final": np.array([i])}
            np.savez(tmp_path / f"{split}-{i}.npz", **batch)
            manifest[split].append({name: _array_digest(value) for name, value in batch.items()})
    _write_json(tmp_path / "digests.json", manifest)

    class PatchDataset:
        def __init__(self, augment):
            self.augment = augment

        def __len__(self):
            return 3

    build, digests = _replay_builder(tmp_path)
    assert digests == manifest
    train = build(PatchDataset(True), num_epochs=2, num_threads=1)
    val = build(PatchDataset(False), num_threads=1)
    assert [int(image[0]) for image, _ in train] == [0, 1, 0, 1, 0, 1]
    assert [int(image[0]) for image, _ in val] == [2, 3, 2]

    np.savez(tmp_path / "train-0.npz", image=np.array([-1]), target_final=np.array([0]))
    with pytest.raises(ValueError, match="Corrupted train replay batch 0"):
        _replay_builder(tmp_path)
