import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_kernels import (
    _build_probes,
    _check_outputs,
    _profile_patch,
)
from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)

pytestmark = pytest.mark.unit


def test_keyed_profile_matches_live_center_output_and_patch_chain():
    if keras.config.backend() != "jax":
        pytest.skip("The kernel profile requires JAX CPU.")
    import jax

    with keras.device("cpu"), jax.default_device(jax.devices("cpu")[0]):
        augmentor = AugmentationPipeline(
            AugmentationConfig(intensity_augmentation=True, label_fill_value=-1),
            patch_size=(6, 8, 8),
            spacing=(1, 1, 1),
            seed=19,
            normalization_mask_channels=(0,),
            label_ids=(0, 1, 2, 4),
            center_output=True,
        )
        shape = augmentor.initial_patch_size
        rng = np.random.default_rng(19)
        captured = {
            "image": rng.standard_normal((*shape, 4), dtype=np.float32),
            "label": rng.choice([0, 1, 2, 4], size=shape).astype(np.int32),
            "normalization_mask": rng.random(shape) > 0.2,
        }
        probes = _build_probes(augmentor)
        report = _profile_patch(augmentor, probes, captured, (19, 36, 0), [1, 2], 1)

    assert report["sampler_key"] == [19, 36, 0]
    assert report["forced_combined_affine"].keys() == {
        "image_trilinear",
        "categorical_vote",
        "normalization_mask_nearest",
        "joint",
    }
    stages = report["isolated_intensity_and_flips"]
    assert tuple(stages)[-3:] == ("flip_axis_0", "flip_axis_1", "flip_axis_2")
    assert len(stages) == 10
    assert stages["low_resolution"]["warm"]["2"]["calls_per_second"] > 0
    assert report["max_image_errors"]["split_patch_chain"] < 5e-5


def test_kernel_parity_requires_exact_categorical_labels():
    values = {"image": np.zeros((2, 2, 1)), "label": np.zeros((2, 2, 1))}
    with pytest.raises(AssertionError):
        _check_outputs(values, {**values, "label": np.ones((2, 2, 1))})
