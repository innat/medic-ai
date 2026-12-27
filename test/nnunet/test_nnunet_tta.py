from types import SimpleNamespace

import keras
import numpy as np
import pytest
from keras import ops

from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor
from medicai.trainers.nnunet.inference.tta import TTAConfig


def _resolve(names, rank, mirror_axes=(), spacing=None, patch=None):
    network = SimpleNamespace(
        spatial_dims=rank,
        patch_size=patch or (4,) * rank,
        target_spacing=spacing or (1.0,) * rank,
    )
    provenance = {"run_metadata": {"inference_mirror_axes": mirror_axes}}
    return TTAConfig.resolve(names, network, provenance)


@pytest.mark.unit
@pytest.mark.parametrize(("rank", "count"), [(2, 8), (3, 16)])
def test_combined_tta_has_unique_exactly_invertible_views(rank, count):
    policy = _resolve(["rot90", "mirror"], rank, tuple(range(rank)))
    image = np.arange(2 * 4**rank).reshape(1, *(4,) * rank, 2)
    moved = [ops.convert_to_numpy(view.apply(image)) for view in policy.views]

    assert policy.names == ("mirror", "rot90")
    assert len(moved) == len({view.tobytes() for view in moved}) == count
    np.testing.assert_array_equal(moved[0], image)
    for view, transformed in zip(policy.views, moved, strict=True):
        np.testing.assert_array_equal(ops.convert_to_numpy(view.inverse(transformed)), image)


@pytest.mark.unit
def test_rot90_matches_the_existing_spatial_transform_and_inverse():
    from medicai.transforms import Rotate90

    policy = _resolve(["rot90"], 3)
    image = np.arange(64).reshape(1, 4, 4, 4, 1)
    for k, view in enumerate(policy.views):
        transform = Rotate90(keys=["image"], k=k, input_layout="BDHWC")
        transformed = transform({"image": image})
        np.testing.assert_array_equal(ops.convert_to_numpy(view.apply(image)), transformed["image"])
        restored = transform.inverse(transformed)
        np.testing.assert_array_equal(
            ops.convert_to_numpy(view.inverse(view.apply(image))), restored["image"]
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("patch", "spacing", "message"),
    [((4, 8), (1, 1), "square"), ((4, 4), (1, 2), "spacing")],
)
def test_rot90_rejects_incompatible_planned_geometry(patch, spacing, message):
    with pytest.raises(ValueError, match=message):
        _resolve(["rot90"], 2, spacing=spacing, patch=patch)


@pytest.mark.unit
@pytest.mark.parametrize("names", ["mirror", ["rotation"], [1]])
def test_invalid_tta_names_are_rejected(names):
    with pytest.raises(ValueError, match="tta"):
        _resolve(names, 2)


@pytest.mark.unit
@pytest.mark.parametrize("rank", [2, 3])
def test_averaging_aligns_scores_on_the_original_grid(rank):
    shape = (*(4,) * rank, 1)
    inputs = keras.Input(shape)
    conv = keras.layers.Conv2D if rank == 2 else keras.layers.Conv3D
    outputs = conv(1, 2, padding="same", kernel_initializer="ones")(inputs)
    model = keras.Model(inputs, {"final": outputs})
    policy = _resolve(["mirror", "rot90"], rank, tuple(range(rank)))
    image = np.arange(4**rank, dtype=np.float32).reshape(1, *shape)
    actual = FinalOutputPredictor(model, tta=policy).predict(image)
    reference = np.mean(
        [
            ops.convert_to_numpy(view.inverse(model(view.apply(image))["final"]))
            for view in policy.views
        ],
        axis=0,
    )
    np.testing.assert_allclose(actual, reference)
