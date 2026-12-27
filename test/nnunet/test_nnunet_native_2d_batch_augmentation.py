from types import SimpleNamespace

import keras
import numpy as np
import pytest

from medicai.trainers.nnunet.sampling.dataset import build_pygrain_dataset, nnUNetDataset
from medicai.trainers.nnunet.transforms.augmentation import AugmentationConfig, AugmentationPipeline
from medicai.trainers.nnunet.utils.config import TrainingConfig

pytestmark = pytest.mark.unit
requires_jax = pytest.mark.skipif(
    keras.config.backend() != "jax", reason="Native 2D batching requires JAX"
)


def make_dataset(tmp_path, *, intensity=False, volume=False, task_type="region_based", jit=None):
    shape = (3, 18, 20) if volume else (18, 20)
    image = np.random.default_rng(7).uniform(0.0, 1.0, (*shape, 2)).astype(np.float32)
    label = np.zeros(shape, dtype=np.int32)
    label[..., 4:12, 4:10] = 1
    label[..., 9:15, 7:12] = 4
    label[..., 8:11, 8] = 9
    case = tmp_path / "case.npz"
    np.savez(case, image=image, label=label, normalization_mask=label > 0)
    config = AugmentationConfig(
        prob_rotation=0.4,
        prob_scale=0.4,
        intensity_augmentation=intensity,
        label_fill_value=-1,
    )
    augmentor = AugmentationPipeline(
        config,
        patch_size=(16, 16),
        seed=41,
        jit_compile=jit,
        label_ids=(0, 1, 4, 9),
        normalization_mask_channels=(0,),
    )
    return nnUNetDataset(
        [case],
        batch_size=3,
        patch_size=augmentor.initial_patch_size,
        final_patch_size=augmentor.patch_size,
        augmentor=augmentor,
        train_cfg=TrainingConfig(iters_per_epoch=3),
        net_cfg=SimpleNamespace(deep_supervision=True, n_pooling=2),
        task_type=task_type,
        regions=((1, 4), (4,)) if task_type == "region_based" else (),
        ignore_class_ids=(9,),
        source_spatial_dims=len(shape),
    )


@pytest.mark.parametrize("intensity", [False, True], ids=["spatial", "full-intensity"])
@pytest.mark.parametrize("task_type", ["multi_class", "region_based"])
@requires_jax
def test_native_2d_batched_augmentation_preserves_keyed_patches(tmp_path, intensity, task_type):
    kwargs = dict(intensity=intensity, task_type=task_type)
    baseline = make_dataset(tmp_path, **kwargs)
    baseline._batch_augmentor = None
    batched = make_dataset(tmp_path, **kwargs)
    assert batched._batch_augmentor is not None
    for index in range(3):
        expected_image, expected_targets = baseline[index]
        image, targets = batched[index]
        assert image.shape == (3, 16, 16, 2)
        np.testing.assert_allclose(image, expected_image, atol=2e-6, rtol=2e-6)
        assert set(targets) == {"final", "aux_0"}
        assert targets["aux_0"].shape[1:3] == (8, 8)
        for key in targets:
            np.testing.assert_array_equal(targets[key], expected_targets[key])


@requires_jax
def test_native_2d_batched_augmentation_keeps_grain_reproducibility(tmp_path):
    pytest.importorskip("grain")
    dataset = make_dataset(tmp_path)
    settings = dict(shuffle=True, seed=27, num_epochs=2, prefetch_buffer_size=2)
    baseline = list(build_pygrain_dataset(dataset, num_threads=1, **settings))
    replay = list(build_pygrain_dataset(dataset, num_threads=2, start_epoch=1, **settings))
    for (image, targets), (expected_image, expected_targets) in zip(
        replay, baseline[len(dataset) :], strict=True
    ):
        np.testing.assert_array_equal(image, expected_image)
        np.testing.assert_array_equal(targets["final"], expected_targets["final"])


def test_native_2d_batch_augmentation_is_not_selected_for_volumetric_sources(tmp_path):
    dataset = make_dataset(tmp_path, volume=True)
    assert dataset._batch_augmentor is None


@pytest.mark.parametrize("jit", [None, False], ids=["backend-default", "eager"])
def test_native_2d_batch_augmentation_requires_jax_jit(tmp_path, jit):
    dataset = make_dataset(tmp_path, jit=jit)
    expected = jit is None and keras.config.backend() == "jax"
    assert (dataset._batch_augmentor is not None) == expected
    images, targets = dataset[0]
    assert images.shape == (3, 16, 16, 2)
    assert targets["final"].shape == (3, 16, 16, 3)
