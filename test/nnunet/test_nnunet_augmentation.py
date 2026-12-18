import keras
import numpy as np
import pytest
from keras import ops

from medicai.trainers.nnunet.data.augmentation.transforms import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.transforms import RandomAffine, RandomChoice

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("jax", True), ("tensorflow", False), ("torch", False)],
)
def test_nnunet_augmentation_defaults_to_jit_only_on_jax(monkeypatch, backend, expected):
    monkeypatch.setattr(keras.config, "backend", lambda: backend)
    augment = AugmentationPipeline(patch_size=(8, 10), seed=12)
    assert augment.transform.jit_compile is expected


@pytest.mark.parametrize("patch", [(8, 10), (4, 8, 10)], ids=["2d", "3d"])
@pytest.mark.parametrize("apply_affine", [False, True], ids=["skip", "apply"])
def test_paired_affine_runs_only_when_the_patch_gate_is_on(monkeypatch, patch, apply_affine):
    config = AugmentationConfig(p_rotation=0.2, p_scale=0.2, p_mirror=0, label_fill_value=7)
    augment = AugmentationPipeline(config, patch_size=patch, seed=12, jit_compile=False)
    monkeypatch.setattr(
        RandomChoice, "sample_should_apply", lambda self: ops.convert_to_tensor(apply_affine)
    )
    calls = []
    original = RandomAffine._apply_tensor

    def track(self, tensor, key, matrix):
        calls.append((key, ops.convert_to_numpy(matrix)))
        return original(self, tensor, key, matrix)

    monkeypatch.setattr(RandomAffine, "_apply_tensor", track)
    label = np.arange(np.prod(augment.initial_patch_size), dtype=np.int32)
    label = ((label % 2) * 4).reshape(augment.initial_patch_size)
    image = label[..., None].astype(np.float32)
    image_out, label_out = (ops.convert_to_numpy(x) for x in augment(image, label))

    assert image_out.shape == (*patch, 1)
    assert label_out.shape == patch
    assert label_out.dtype == np.int32
    if apply_affine:
        assert [key for key, _ in calls] == ["image", "label"]
        np.testing.assert_array_equal(calls[0][1], calls[1][1])
        assert set(np.unique(label_out)) <= {0, 4, 7}
    else:
        assert calls == []
        crop = tuple(
            slice((size - target) // 2, (size - target) // 2 + target)
            for size, target in zip(label.shape, patch, strict=True)
        )
        np.testing.assert_array_equal(label_out, label[crop])
        np.testing.assert_array_equal(image_out[..., 0], label[crop])


@pytest.mark.parametrize("patch", [(8, 10), (4, 8, 10)], ids=["2d", "3d"])
def test_default_jax_augmentation_compiles_with_implicit_seed(patch):
    if keras.config.backend() != "jax":
        pytest.skip("Only JAX compiles nnU-Net augmentation by default.")
    augment = AugmentationPipeline(patch_size=patch)
    assert augment.transform.jit_compile
    label = np.zeros((*augment.initial_patch_size, 2), dtype=np.float32)
    label[(slice(1, -1),) * len(patch) + (0,)] = 1
    image = label[..., :1]
    for _ in range(2):
        image_out, label_out = augment(image, label, label_is_regions=True)
        assert image_out.shape == (*patch, 1)
        assert label_out.shape == (*patch, 2)
        assert set(np.unique(ops.convert_to_numpy(label_out))) <= {0.0, 1.0}


def test_jax_augmentation_keeps_rng_on_the_patch_device():
    if keras.config.backend() != "jax":
        pytest.skip("Only JAX compiles nnU-Net augmentation by default.")
    import jax

    cpu = jax.devices("cpu")[0]
    other = next((device for device in jax.devices() if device != cpu), None)
    if other is None:
        pytest.skip("Requires one other device to check RNG placement.")
    with jax.default_device(other):
        augment = AugmentationPipeline(patch_size=(8, 10), seed=12)
    gate, *flips = augment.transform.transforms
    for transform in (gate, *gate.transforms, *flips):
        assert transform.seed_generator.state.value.device == cpu
