import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_categorical_vote import (
    profile_vote_kernels,
    vote_kernels,
)
from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.transforms.spatial.affine import center_window

pytestmark = pytest.mark.unit


@pytest.fixture
def jax_cpu():
    if keras.config.backend() != "jax":
        pytest.skip("The shared-neighbor prototype requires JAX CPU.")
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        yield jax


def test_vote_profile_checks_joint_and_isolated_outputs(jax_cpu):
    jax = jax_cpu
    augmentor = AugmentationPipeline(
        AugmentationConfig(intensity_augmentation=True, label_fill_value=-1),
        patch_size=(4, 6, 8),
        spacing=(1, 1, 1),
        seed=19,
        label_ids=(0, 1, 2, 4),
        center_output=True,
    )
    affine = augmentor.transform.transforms[0].transforms[-1]
    shape = augmentor.initial_patch_size
    rng = np.random.default_rng(19)
    inputs = {
        "image": jax.device_put(rng.standard_normal((*shape, 4), dtype=np.float32)),
        "label": jax.device_put(rng.choice([-1, 0, 1, 2, 4], size=(*shape, 1)).astype(np.float32)),
    }
    with augmentor._patch_random_state((19, 6, 1)):
        _, matrix, _ = affine._matrices(shape, 1)
    kernels = vote_kernels(affine, center_window(shape, augmentor.patch_size))
    result = profile_vote_kernels(kernels, inputs, matrix, [1, 2], 1, reverse=True)
    assert result["labels_match_exactly"]
    assert result["timings"].keys() == kernels.keys()
    assert result["timings"]["shared_neighbor_joint"]["warm"]["2"]["calls_per_second"] > 0
