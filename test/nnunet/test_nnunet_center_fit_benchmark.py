import keras
import numpy as np
import pytest
from keras import ops

from benchmarks.nnunet_center_fit import _configure_center_output
from medicai.trainers.nnunet.data.augmentation.transforms import (
    AugmentationConfig,
    AugmentationPipeline,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("selection", [None, 0, 1, 2], ids=["skip", "rotate", "scale", "both"])
def test_center_output_affine_choice_preserves_keyed_augmentation(selection, monkeypatch):
    if keras.config.backend() != "jax":
        pytest.skip("The experimental center-output choice uses JAX graph selection.")
    import jax

    config = AugmentationConfig(intensity_augmentation=True, label_fill_value=-1)
    with keras.device("cpu"), jax.default_device(jax.devices("cpu")[0]):

        def create():
            result = AugmentationPipeline(
                config,
                patch_size=(6, 8, 10),
                spacing=(1, 1, 1),
                seed=19,
                label_ids=(0, 1, 2, 4),
                normalization_mask_channels=(0,),
            )
            (choice,) = result.transform.transforms
            monkeypatch.setattr(
                choice, "sample_should_apply", lambda: ops.convert_to_tensor(selection is not None)
            )
            order = [selection or 0, *[i for i in range(3) if i != (selection or 0)]]
            monkeypatch.setattr(
                choice, "_sample_permutation_graph", lambda: ops.convert_to_tensor(order)
            )
            return result

        baseline, direct = create(), _configure_center_output(create())
        source = baseline.initial_patch_size
        rng = np.random.default_rng(19)
        image = rng.normal(size=(*source, 4)).astype(np.float32)
        label = rng.choice([-1, 0, 1, 2, 4], size=source).astype(np.int32)
        mask = rng.integers(2, size=source).astype(bool)
        kwargs = {"normalization_mask": mask, "patch_key": (19, 6, 1)}
        expected_image, expected_label = baseline(image, label, **kwargs)
        actual_image, actual_label = direct(image, label, **kwargs)
    np.testing.assert_array_equal(actual_label, expected_label)
    np.testing.assert_allclose(actual_image, expected_image, rtol=2e-5, atol=2e-5)
    assert actual_image.shape == (6, 8, 10, 4)


def test_center_output_prototype_does_not_silently_replace_2d():
    augmentor = AugmentationPipeline(
        AugmentationConfig(intensity_augmentation=True), patch_size=(8, 10), seed=19
    )
    with pytest.raises(ValueError, match="full-3D"):
        _configure_center_output(augmentor)
