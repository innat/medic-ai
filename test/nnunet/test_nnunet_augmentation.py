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
@pytest.mark.parametrize(
    ("choice", "rotates", "scales"),
    [(None, False, False), (0, True, False), (1, False, True), (2, True, True)],
    ids=["skip", "rotation", "scale", "both"],
)
def test_independent_affine_outcomes_warp_each_input_at_most_once(
    monkeypatch, patch, choice, rotates, scales
):
    config = AugmentationConfig(p_rotation=0.2, p_scale=0.4, p_mirror=0, label_fill_value=7)
    cascade = len(patch) == 3
    augment = AugmentationPipeline(
        config, patch_size=patch, seed=12, jit_compile=False, cascade=cascade
    )
    (gate,) = augment.transform.transforms
    assert gate.prob == pytest.approx(0.52)
    assert gate.weights == pytest.approx((0.12, 0.32, 0.08))
    monkeypatch.setattr(
        RandomChoice, "sample_should_apply", lambda self: ops.convert_to_tensor(choice is not None)
    )
    monkeypatch.setattr(RandomChoice, "_sample_indices", lambda self, count: [choice])
    calls = []
    original = RandomAffine._apply_tensor

    def track(self, tensor, key, matrix):
        assert any(low != 0 or high != 0 for low, high in self.rotation_ranges.values()) == rotates
        assert any(low != 0 or high != 0 for low, high in self.scale_ranges.values()) == scales
        calls.append((key, ops.convert_to_numpy(matrix)))
        return original(self, tensor, key, matrix)

    monkeypatch.setattr(RandomAffine, "_apply_tensor", track)
    label = np.arange(np.prod(augment.initial_patch_size), dtype=np.int32)
    label = ((label % 2) * 4).reshape(augment.initial_patch_size)
    image = label[..., None].astype(np.float32)
    image_out, label_out, *prior = map(
        ops.convert_to_numpy, augment(image, label, previous_stage=label if cascade else None)
    )

    assert image_out.shape == (*patch, 1)
    assert label_out.shape == patch
    assert label_out.dtype == np.int32
    if choice is not None:
        assert [key for key, _ in calls] == ["image", "label"] + (
            ["previous_stage"] if cascade else []
        )
        for _, matrix in calls[1:]:
            np.testing.assert_array_equal(calls[0][1], matrix)
        assert set(np.unique(label_out)) <= {0, 4, 7}
    else:
        assert calls == []
        crop = tuple(
            slice((size - target) // 2, (size - target) // 2 + target)
            for size, target in zip(label.shape, patch, strict=True)
        )
        np.testing.assert_array_equal(label_out, label[crop])
        np.testing.assert_array_equal(image_out[..., 0], label[crop])
    if cascade:
        (prior_out,) = prior
        np.testing.assert_array_equal(prior_out, np.where(label_out == 7, 0, label_out))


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
