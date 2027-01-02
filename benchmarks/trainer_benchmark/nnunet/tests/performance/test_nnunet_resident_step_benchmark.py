from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_resident_step import (
    _compare,
    _jax_calls,
    _jax_gradient_probes,
    _make_torch_targets,
    _measure,
    _read_batches,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _write_json

pytestmark = pytest.mark.unit


def test_resident_step_counts_only_updates_after_warmup():
    indices, synced = [], []

    def step(index):
        indices.append(index)
        return 0.25

    result = _measure(
        step, synced.append, batches=2, warmup=2, steps=5, updates=lambda: len(indices)
    )
    assert indices == [0, 1, 0, 1, 0, 1, 0]
    assert result["timed_optimizer_updates"] == 5
    assert result["timed_calls"] == len(result["samples_seconds"]) == 5
    assert synced == [0.25] * 7


def test_resident_step_requires_identical_base_image_and_target(tmp_path):
    image = np.zeros((1, 2, 3, 4, 4), dtype=np.float32)
    label = np.zeros((*image.shape[:-1], 3), dtype=np.float32)
    np.savez(tmp_path / "batch_0.npz", image=image, final=label)
    _, inputs = _read_batches(tmp_path, 1)
    timing = {"warmup_calls": 1, "timed_calls": 2}
    arm = {
        "inputs": inputs,
        "effective_geometry": {"patch_size": [2, 3, 4]},
        "precision": "mixed_float16",
        "fold": 3,
        "gpu": {"name": "test", "total_bytes": 100},
        "training_step": timing,
        "forward_only": timing,
    }
    for name in ("medicai", "upstream"):
        _write_json(tmp_path / f"{name}.json", arm)
    assert _compare(tmp_path)["arms"]["medicai"]["inputs"] == inputs
    label[0, 0, 0, 0, 1] = 1
    np.savez(tmp_path / "batch_0.npz", image=image, final=label)
    _, changed = _read_batches(tmp_path, 1)
    _write_json(tmp_path / "medicai.json", {**arm, "inputs": changed})
    with pytest.raises(ValueError, match="do not match inputs"):
        _compare(tmp_path)


def test_keras_resident_step_updates_native_jax_state():
    if keras.config.backend() != "jax":
        pytest.skip("The resident benchmark uses the Keras JAX training step.")
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        image = np.ones((2, 3), dtype=np.float32)
        target = np.ones((2, 1), dtype=np.float32)
        batches = jax.device_put([(image, target), (image * 2, target)])
        model = keras.Sequential([keras.Input((3,)), keras.layers.Dense(1)])
        model.compile(optimizer="sgd", loss="mse", jit_compile=True)
        train, ready, updates, forward, _ = _jax_calls(model, batches)
        result = _measure(train, ready, batches=2, warmup=1, steps=2, updates=updates)
        result_forward = _measure(forward, jax.block_until_ready, batches=2, warmup=1, steps=2)
    assert updates() == 3 and result["timed_optimizer_updates"] == 2
    assert len(result_forward["samples_seconds"]) == 2


def test_jax_gradient_probes_do_not_apply_optimizer_updates():
    if keras.config.backend() != "jax":
        pytest.skip("The resident benchmark uses JAX gradients.")
    import jax

    class LogitModel(keras.Model):
        def __init__(self):
            super().__init__()
            self.head = keras.layers.Dense(1)

        def call(self, image, training=False, return_logits=False):
            logits = self.head(image)
            return logits if return_logits else keras.ops.sigmoid(logits)

    with jax.default_device(jax.devices("cpu")[0]):
        image = np.ones((2, 3), dtype=np.float32)
        targets = np.zeros((2, 1), dtype=np.float32)
        batches = jax.device_put([(image, targets)])
        model = LogitModel()
        model(batches[0][0])
        model.compile(loss="binary_crossentropy", optimizer="sgd", jit_compile=True)
        train, ready, updates, _, state = _jax_calls(model, batches)
        ready(train(0))
        result = _jax_gradient_probes(model, batches, state(), SimpleNamespace(warmup=1, steps=2))

    assert updates() == 1
    assert set(result) == {"native_loss_gradient", "common_logits_gradient"}
    assert all(row["gradient_tensors"] == 2 and row["timed_calls"] == 2 for row in result.values())


def test_upstream_targets_keep_region_channels_and_use_nearest_exact_centers():
    torch = pytest.importorskip("torch")
    final = torch.arange(64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    final = torch.cat((final, final + 100), dim=1)
    full, coarse = _make_torch_targets(final, [(1, 1, 1), (0.5, 0.5, 1)])
    assert full is final
    assert torch.equal(coarse, final[:, :, 1::2, 1::2])
