import keras
import numpy as np
import pytest
from keras import ops

from medicai.transforms import Compose, KeyedTransform, RandomTransform, TensorBundle
from medicai.transforms.intensity import ScaleIntensity
from medicai.transforms.random import RandomScaleIntensity

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "layout, shape",
    [
        ("HWC", (3, 4, 2)),
        ("DHWC", (2, 3, 4, 2)),
        ("BHWC", (2, 3, 4, 2)),
        ("BDHWC", (2, 2, 3, 4, 2)),
    ],
)
def test_fixed_and_random_scaling_keep_sign_shape_and_dtype(layout, shape):
    image = np.random.default_rng(19).normal(size=shape).astype("float16")
    label = (image[..., :1] > 0).astype("int32")
    fixed = ScaleIntensity("image", factor=1.5, input_layout=layout)
    random_scale = RandomScaleIntensity("image", factor_range=1.5, prob=1, input_layout=layout)
    for transform in (fixed, random_scale):
        bundle = TensorBundle({"image": image, "label": label}, meta={"case": "image"})
        result = transform(bundle)
        actual = ops.convert_to_numpy(result["image"])
        assert actual.shape == shape and actual.dtype == image.dtype
        np.testing.assert_array_equal(actual, (image.astype("float32") * 1.5).astype("float16"))
        np.testing.assert_array_equal(ops.convert_to_numpy(result["label"]), label)
        assert result.meta["case"] == "image"


def test_fixed_scaling_applies_one_factor_per_channel():
    image = np.array([[[-2.0, 5.0], [0.0, -2.0]]], dtype="float32")
    transform = ScaleIntensity("image", (0.5, 2.0), input_layout="HWC")
    actual = ops.convert_to_numpy(transform({"image": image})["image"])
    np.testing.assert_array_equal(actual, [[[-1, 10], [0, -4]]])
    with pytest.raises(ValueError, match="channel"):
        ScaleIntensity("image", (0.5, 1.0, 2.0), input_layout="HWC")({"image": image})


@pytest.mark.parametrize("channel_wise", [False, True], ids=["shared", "independent"])
def test_random_scale_balances_brightness_above_and_below_one(channel_wise):
    image = np.ones((4096, 1, 1, 2), dtype="float32")
    transform = RandomScaleIntensity(
        "image",
        (0.9, 2.0),
        prob=1,
        channel_wise=channel_wise,
        sampling="balanced",
        input_layout="BHWC",
        seed=7,
    )
    factors = ops.convert_to_numpy(transform({"image": image})["image"])[:, 0, 0]
    assert 0.46 < (factors < 1).mean() < 0.54
    assert factors.min() >= 0.9 and factors.max() <= 2.0
    if channel_wise:
        assert not np.array_equal(factors[:, 0], factors[:, 1])
    else:
        np.testing.assert_array_equal(factors[:, 0], factors[:, 1])


@pytest.mark.parametrize("options", [{"prob": 0}, {"prob": 1, "channel_prob": 0}])
def test_random_scale_probability_zero_is_identity(options):
    image = np.arange(6, dtype="float32").reshape(2, 3, 1) - 3
    transform = RandomScaleIntensity("image", 2.0, input_layout="HWC", **options)
    result = transform({"image": image})
    np.testing.assert_array_equal(ops.convert_to_numpy(result["image"]), image)
    assert result.get_applied_transforms()[-1]["applied"] is False


def test_random_scale_sample_gate_shared_across_selected_keys():
    image = np.ones((32, 2, 3, 2), dtype="float32")
    transform = RandomScaleIntensity(
        ["first", "second"], 2.0, prob=0.5, input_layout="BHWC", seed=27
    )
    result = transform({"first": image, "second": image})
    first = ops.convert_to_numpy(result["first"])
    changed = np.any(first != image, axis=(1, 2, 3))
    assert changed.any() and not changed.all()
    np.testing.assert_array_equal(first, ops.convert_to_numpy(result["second"]))


def test_validation_and_missing_keys():
    assert ScaleIntensity.__bases__ == (KeyedTransform,)
    assert RandomScaleIntensity.__bases__ == (RandomTransform,)
    with pytest.raises(ValueError, match="factor"):
        ScaleIntensity("image", 0, input_layout="HWC")
    with pytest.raises(ValueError, match="factor_range"):
        RandomScaleIntensity("image", (1.5, 0.5), input_layout="HWC")
    with pytest.raises(ValueError, match="sampling"):
        RandomScaleIntensity("image", 1.5, sampling="normal", input_layout="HWC")
    with pytest.raises(ValueError, match="channel_prob"):
        RandomScaleIntensity("image", 1.5, channel_prob=1.1, input_layout="HWC")
    with pytest.raises(KeyError, match="image"):
        RandomScaleIntensity("image", 1.5, input_layout="HWC")({})
    permissive = RandomScaleIntensity("image", 1.5, input_layout="HWC", allow_missing_keys=True)
    assert "image" not in permissive({}).data


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_seeded_compose_advances_and_replays(jit):
    if jit and keras.config.backend() != "jax":
        pytest.skip("The compiled transform is verified on JAX.")

    def make_compose():
        return Compose(
            [
                ScaleIntensity("image", (1.1, 0.9), input_layout="BDHWC"),
                RandomScaleIntensity(
                    "image", (0.75, 1.25), prob=1, channel_wise=True, input_layout="BDHWC", seed=17
                ),
            ],
            jit_compile=jit,
        )

    sample = {"image": np.ones((2, 3, 4, 5, 2), dtype="float32")}
    first, second = make_compose(), make_compose()
    a = ops.convert_to_numpy(first(sample)["image"])
    b = ops.convert_to_numpy(first(sample)["image"])
    np.testing.assert_array_equal(a, ops.convert_to_numpy(second(sample)["image"]))
    np.testing.assert_array_equal(b, ops.convert_to_numpy(second(sample)["image"]))
    assert not np.array_equal(a, b)
