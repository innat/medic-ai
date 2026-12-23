import keras
import numpy as np
import pytest
from keras import ops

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

        def create(center_output):
            result = AugmentationPipeline(
                config,
                patch_size=(6, 8, 10),
                spacing=(1, 1, 1),
                seed=19,
                label_ids=(0, 1, 2, 4),
                normalization_mask_channels=(0,),
                center_output=center_output,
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

        baseline, direct = create(False), create(True)
        assert not baseline._uses_center_output
        assert direct._uses_center_output
        assert direct.intensity_recipe["spatial_output"] == "center_window"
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


@pytest.mark.parametrize(
    ("patch", "overrides", "backend"),
    [
        ((8, 10), {}, "jax"),
        ((3, 20, 20), {}, "jax"),
        ((20, 3, 20), {"spacing": (1, 4, 1)}, "jax"),
        ((6, 8, 10), {"cascade": True, "previous_stage_ids": (0, 1)}, "jax"),
        ((6, 8, 10), {"jit_compile": False}, "jax"),
        ((6, 8, 10), {}, "tensorflow"),
        ((6, 8, 10), {}, "torch"),
    ],
    ids=["2d", "dummy-2d", "nonleading-dummy-2d", "cascade", "eager-jax", "tf", "torch"],
)
def test_center_output_requested_on_unverified_path_keeps_full_grid(
    patch, overrides, backend, monkeypatch
):
    monkeypatch.setattr(keras.config, "backend", lambda: backend)
    augmentor = AugmentationPipeline(
        AugmentationConfig(intensity_augmentation=True),
        patch_size=patch,
        seed=19,
        label_ids=(0, 1, 2, 4),
        center_output=True,
        **overrides,
    )
    assert not augmentor._uses_center_output
    assert "spatial_output" not in augmentor.intensity_recipe
