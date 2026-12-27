import keras
import numpy as np
import pytest
from keras import ops

from medicai.transforms import CenterCrop, Compose, TensorBundle

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("layout", "shape", "size", "window"),
    [
        ("HWC", (8, 7, 2), (3, 4), np.s_[2:5, 1:5]),
        ("DHWC", (6, 8, 7, 2), (3, 3, 4), np.s_[1:4, 2:5, 1:5]),
        ("BHWC", (2, 8, 7, 2), (3, 4), np.s_[:, 2:5, 1:5]),
        ("BDHWC", (2, 6, 8, 7, 2), (3, 3, 4), np.s_[:, 1:4, 2:5, 1:5]),
    ],
    ids=["2d", "3d", "batch-2d", "batch-3d"],
)
def test_center_crop_preserves_layout_and_alignment(layout, shape, size, window):
    image = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    label = image[..., :1].astype(np.int32)
    transform = CenterCrop(keys=["image", "label"], crop_size=size, input_layout=layout)

    cropped = transform({"image": image, "label": label})

    np.testing.assert_array_equal(ops.convert_to_numpy(cropped["image"]), image[window])
    np.testing.assert_array_equal(ops.convert_to_numpy(cropped["label"]), label[window])
    assert ops.convert_to_numpy(cropped["label"]).dtype == np.int32


def test_center_crop_clips_oversized_dimensions_and_accepts_full_extent():
    image = np.arange(6 * 8 * 7, dtype=np.float32).reshape(6, 8, 7, 1)
    transform = CenterCrop(keys=["image"], crop_size=(9, 0, 3), input_layout="DHWC")

    cropped = transform({"image": image})

    np.testing.assert_array_equal(ops.convert_to_numpy(cropped["image"]), image[:, :, 2:5])


def test_center_crop_inverse_places_prediction_in_original_canvas():
    image = np.ones((2, 8, 7, 1), dtype=np.float32)
    transform = CenterCrop(
        keys=["image", "label"], crop_size=3, input_layout="BHWC", allow_missing_keys=True
    )
    cropped = transform(TensorBundle({"image": image, "label": image}))
    trace = cropped.get_applied_transforms()[-1]
    assert trace["name"] == "CenterCrop"

    prediction = TensorBundle({"label": ops.ones_like(cropped["label"])}, cropped.meta)
    restored = transform.inverse(prediction)
    expected = np.zeros_like(image)
    expected[:, 2:5, 2:5] = 1
    np.testing.assert_array_equal(ops.convert_to_numpy(restored["label"]), expected)


def test_center_crop_rejects_mismatched_crop_rank():
    with pytest.raises(ValueError, match="crop_size.*length 2"):
        CenterCrop(keys=["image"], crop_size=(2, 2, 2), input_layout="HWC")(
            {"image": np.zeros((8, 8, 1), dtype=np.float32)}
        )


@pytest.mark.skipif(keras.config.backend() != "jax", reason="Tests JAX JIT on fixed shapes.")
def test_center_crop_inside_compiled_compose():
    image = np.arange(2 * 8 * 7, dtype=np.float32).reshape(2, 8, 7, 1)
    transform = Compose([CenterCrop(["image"], (3, 4), input_layout="BHWC")], jit_compile=True)

    cropped = transform({"image": image})

    np.testing.assert_array_equal(ops.convert_to_numpy(cropped["image"]), image[:, 2:5, 1:5])


@pytest.mark.skipif(keras.config.backend() != "tensorflow", reason="Tests symbolic TF shapes.")
def test_center_crop_with_dynamic_spatial_shape():
    import tensorflow as tf

    transform = CenterCrop(["image"], (3, 4), input_layout="HWC")

    @tf.function(input_signature=[tf.TensorSpec((None, None, 1), tf.float32)])
    def crop(image):
        return transform({"image": image})["image"]

    image = np.arange(8 * 7, dtype=np.float32).reshape(8, 7, 1)
    np.testing.assert_array_equal(crop(image).numpy(), image[2:5, 1:5])
