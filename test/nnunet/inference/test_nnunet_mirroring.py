from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from keras import ops

from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor
from medicai.trainers.nnunet.inference.tta import TTAConfig
from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)


def _asymmetric_prediction(x):
    width_ramp = np.linspace(0.5, 1.5, x.shape[-2], dtype=np.float32).reshape(-1, 1)
    return x * width_ramp + x[..., :1] ** 2


class _TrackingModel:
    nnunet_output_spec = {"names": ("aux_0", "final")}

    def __init__(self):
        self.calls = []

    def __call__(self, x, training=False):
        assert not training
        array = ops.convert_to_numpy(x)
        self.calls.append(array.copy())
        return (np.zeros((1,), dtype=np.float32), _asymmetric_prediction(array))


@pytest.mark.parametrize(
    "shape, mirror_axes",
    [((2, 3, 4, 2), ()), ((2, 3, 4, 2), (0, 1)), ((2, 3, 4, 5, 2), (0, 1, 2))],
    ids=["off", "2d", "3d"],
)
def test_predictor_unflips_and_averages_every_spatial_variant(shape, mirror_axes):
    image = np.linspace(0.05, 0.45, np.prod(shape), dtype=np.float32).reshape(shape)
    model = _TrackingModel()
    policy = TTAConfig.resolve(
        ["mirror"],
        SimpleNamespace(spatial_dims=len(shape) - 2),
        {"run_metadata": {"inference_mirror_axes": mirror_axes}},
    )
    actual = FinalOutputPredictor(model, tta=policy).predict(image)

    # Only patch spatial axes can move; neither the batch nor channels are mirrored.
    tensor_axes = tuple(axis + 1 for axis in mirror_axes)
    variants = [
        axes for size in range(len(tensor_axes) + 1) for axes in combinations(tensor_axes, size)
    ]
    expected = []
    for axes, seen in zip(variants, model.calls, strict=True):
        transformed = np.flip(image, axis=axes)
        np.testing.assert_array_equal(seen, transformed)
        expected.append(np.flip(_asymmetric_prediction(transformed), axis=axes))

    assert len(model.calls) == 2 ** len(mirror_axes)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, np.mean(expected, axis=0), atol=1e-7)


@pytest.mark.parametrize("axes", [(-1,), (2,), (0, 0), (True,)])
def test_mirroring_rejects_axes_outside_the_patch_contract(axes):
    provenance = {"run_metadata": {"inference_mirror_axes": list(axes)}}
    with pytest.raises(ValueError, match="mirror axes"):
        TTAConfig.resolve(["mirror"], SimpleNamespace(spatial_dims=2), provenance)


def test_mirroring_never_guesses_unrecorded_axes():
    network = SimpleNamespace(spatial_dims=2)
    assert len(TTAConfig.resolve(["mirror"], network, {}).views) == 1
    provenance = {"run_metadata": {"inference_mirror_axes": [0, 1]}}
    assert len(TTAConfig.resolve([], network, provenance).views) == 1
    assert len(TTAConfig.resolve(["mirror"], network, provenance).views) == 4


def test_augmentation_uses_its_declared_mirror_axes():
    config = AugmentationConfig(prob_rotation=0, prob_scale=0, prob_mirror=1, mirror_axes=(1,))
    augmentor = AugmentationPipeline(config, patch_size=(4, 5))
    image = np.arange(20, dtype=np.float32).reshape(4, 5, 1)
    label = image.astype(np.int32)[..., 0]
    augmented_image, augmented_label = augmentor(image, label)
    assert augmentor.mirror_axes == (1,)
    np.testing.assert_array_equal(augmented_image, np.flip(image, axis=1))
    np.testing.assert_array_equal(augmented_label, np.flip(label, axis=1))
