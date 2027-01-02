from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_spatial_warp import (
    _capture_patch,
    _center_kernels,
    _kernels,
    _profile,
    _verify,
    _verify_center,
    center_window,
)
from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)

pytestmark = pytest.mark.unit


def test_capture_keeps_only_the_requested_oversized_patch():
    source = object()
    images = np.arange(2 * 6 * 8 * 10).reshape(2, 6, 8, 10, 1)
    labels = np.zeros(images.shape[:-1], dtype=np.int16)
    masks = np.ones_like(labels, dtype=bool)
    dataset = SimpleNamespace(augmentor=source)

    def sample(index, *, seed):
        assert (index, seed) == (6, 19)
        for image, label, mask in zip(images, labels, masks, strict=True):
            cropped, cropped_label = dataset.augmentor(
                image, label, patch_size=(4, 6, 8), normalization_mask=mask
            )
            assert cropped.shape == (4, 6, 8, 1)
            assert cropped_label.shape == (4, 6, 8)

    dataset._sample_batch = sample
    raw = _capture_patch(dataset, 6, 19, slot=1)
    assert dataset.augmentor is source
    assert np.array_equal(raw["image"], images[1])
    assert np.array_equal(raw["label"], labels[1])
    assert np.array_equal(raw["normalization_mask"], masks[1])


def test_spatial_probe_checks_separate_kernels_against_the_joint_warp():
    if keras.config.backend() != "jax":
        pytest.skip("The timing probe requires JAX.")
    import jax

    with keras.device("cpu"), jax.default_device(jax.devices("cpu")[0]):
        augmentor = AugmentationPipeline(
            AugmentationConfig(intensity_augmentation=True, label_fill_value=-1),
            patch_size=(4, 6, 8),
            spacing=(1, 1, 1),
            seed=19,
            label_ids=(0, 1, 2, 4),
            normalization_mask_channels=(0,),
        )
        affine = augmentor.transform.transforms[0].transforms[-1]
        keys = tuple(affine.keys)
        shape = augmentor.initial_patch_size
        rng = np.random.default_rng(19)
        inputs = {
            "image": jax.device_put(rng.normal(size=(*shape, 4)).astype(np.float32)),
            "label": jax.device_put(rng.choice([0, 1, 2, 4], size=(*shape, 1)).astype(np.float32)),
            "normalization_mask": jax.device_put(np.ones((*shape, 1), dtype=np.float32)),
        }
        with augmentor._patch_random_state((19, 6, 1)):
            _, matrix, _ = affine._matrices(shape, 1)
        kernels = _kernels(affine, keys)
        timings = _profile(kernels, inputs, matrix, workers=[1, 2], repeats=1)
        result = _verify(kernels, inputs, matrix, affine._categorical_ids["label"])
    assert result["joint_matches_isolated"]
    assert result["nearest_disagreement_voxels"] > 0
    assert timings.keys() == {
        "image_trilinear",
        "categorical_vote",
        "categorical_nearest_control",
        "joint",
        "normalization_mask_nearest",
    }
    for timing in timings.values():
        assert timing["warm"]["2"]["warps_per_second"] > 0


@pytest.mark.parametrize("matrix_type", ["sampled", "half_voxel_boundary"], ids=["affine", "tie"])
def test_center_output_preserves_full_grid_votes_and_image_coordinates(matrix_type):
    if keras.config.backend() != "jax":
        pytest.skip("The timing probe requires JAX.")
    import jax

    source, target = (9, 10, 11), (6, 7, 8)
    window = center_window(source, target)
    # nnU-Net subtracts the integer half-width from the integer source center.
    assert [(axis.start, axis.stop) for axis in window] == [(1, 7), (2, 9), (1, 9)]
    with keras.device("cpu"), jax.default_device(jax.devices("cpu")[0]):
        augmentor = AugmentationPipeline(
            AugmentationConfig(intensity_augmentation=True, label_fill_value=-1),
            patch_size=target,
            spacing=(1, 1, 1),
            seed=19,
            label_ids=(0, 1, 2, 4),
            normalization_mask_channels=(0,),
        )
        affine = augmentor.transform.transforms[0].transforms[-1]
        rng = np.random.default_rng(19)
        inputs = {
            "image": jax.device_put(rng.normal(size=(*source, 4)).astype(np.float32)),
            "label": jax.device_put(
                rng.choice([-1, 0, 1, 2, 4], size=(*source, 1)).astype(np.float32)
            ),
            "normalization_mask": jax.device_put(
                rng.integers(2, size=(*source, 1)).astype(np.float32)
            ),
        }
        if matrix_type == "sampled":
            with augmentor._patch_random_state((19, 6, 1)):
                _, matrix, _ = affine._matrices(source, 1)
        else:
            transform = np.eye(4, dtype=np.float32)
            transform[:3, 3] = [-2.5, 1.5, 0.5]
            matrix = jax.device_put(transform[None])
        cropped, direct = _center_kernels(affine, tuple(affine.keys), source, target)
        result = _verify_center(cropped, direct, inputs, matrix)
        actual = direct["joint"](inputs, matrix)
    assert result["matches_warp_then_crop"]
    assert result["max_absolute_errors"]["label"] == 0
    assert result["max_absolute_errors"]["normalization_mask"] == 0
    assert actual["image"].shape == (*target, 4)
    if matrix_type == "half_voxel_boundary":
        assert np.all(np.asarray(actual["image"])[0] == 0.0)
        assert np.all(np.asarray(actual["label"])[0] == -1)
