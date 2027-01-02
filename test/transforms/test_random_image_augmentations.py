import keras
import numpy as np
import pytest
from keras import ops
from scipy.ndimage import gaussian_filter

from medicai.transforms import (
    Compose,
    KeyedTransform,
    RandomGamma,
    RandomGaussianBlur,
    RandomTransform,
    TensorBundle,
)
from medicai.transforms.intensity import GaussianNoise

pytestmark = pytest.mark.unit

_TRANSFORMS = [(GaussianNoise, 0.25), (RandomGamma, 2.0), (RandomGaussianBlur, 0.8)]
_RANDOM_TRANSFORMS = _TRANSFORMS[1:]


@pytest.mark.parametrize("transform, strength", _TRANSFORMS, ids=["noise", "gamma", "blur"])
@pytest.mark.parametrize(
    "layout, shape",
    [
        ("HWC", (7, 8, 2)),
        ("DHWC", (3, 7, 8, 2)),
        ("BHWC", (2, 7, 8, 2)),
        ("BDHWC", (2, 3, 7, 8, 2)),
    ],
)
def test_image_only_layout_and_dtype(transform, strength, layout, shape):
    image = np.random.default_rng(0).normal(size=shape).astype("float16")
    label = np.ones((*shape[:-1], 1), dtype="int32")
    options = {} if transform is GaussianNoise else {"prob": 1}
    aug = transform(["image"], strength, input_layout=layout, seed=5, **options)
    result = aug(TensorBundle({"image": image, "label": label}, meta={"case": "example"}))
    assert ops.dtype(result["image"]) == "float16"
    actual = ops.convert_to_numpy(result["image"])
    assert actual.shape == shape and np.isfinite(actual).all()
    assert not np.array_equal(actual, image)
    np.testing.assert_array_equal(ops.convert_to_numpy(result["label"]), label)
    assert result.meta["case"] == "example"


@pytest.mark.parametrize("transform, strength", _RANDOM_TRANSFORMS, ids=["gamma", "blur"])
@pytest.mark.parametrize("gates", [{"prob": 0}, {"prob": 1, "channel_prob": 0}])
def test_probability_endpoints(transform, strength, gates):
    image = np.arange(24, dtype="float32").reshape(3, 4, 2)
    aug = transform(["image"], strength, input_layout="HWC", seed=5, **gates)
    result = aug({"image": image})
    np.testing.assert_array_equal(ops.convert_to_numpy(result["image"]), image)
    assert not bool(ops.convert_to_numpy(result.get_applied_transforms()[-1]["applied"]))


@pytest.mark.parametrize("transform, strength", _TRANSFORMS, ids=["noise", "gamma", "blur"])
def test_invalid_ranges_and_missing_keys(transform, strength):
    with pytest.raises(ValueError):
        transform(["image"], (-0.2, 0.5), input_layout="HWC")
    if transform is not GaussianNoise:
        with pytest.raises(ValueError, match="channel_prob"):
            transform(["image"], strength, input_layout="HWC", channel_prob=1.2)
    aug = transform(["image"], strength, input_layout="HWC")
    with pytest.raises(KeyError, match="image"):
        aug({"label": np.zeros((2, 2, 1))})
    permissive = transform(["image"], strength, input_layout="HWC", allow_missing_keys=True)
    assert "image" not in permissive({"label": np.zeros((2, 2, 1))}).data


@pytest.mark.parametrize("shape", [(2, 7, 8, 2), (2, 1, 7, 8, 2)])
def test_blur_matches_scipy_mirror_filter(shape):
    image = np.random.default_rng(14).normal(size=shape).astype("float32")
    layout = "BHWC" if len(shape) == 4 else "BDHWC"
    aug = RandomGaussianBlur(["image"], 0.85, prob=1, input_layout=layout)
    actual = ops.convert_to_numpy(aug({"image": image})["image"])
    expected = gaussian_filter(image, (0, *([0.85] * (len(shape) - 2)), 0), mode="mirror")
    np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=4e-6)


def test_noise_strength_is_not_variance_or_shared_voxel_noise():
    image = np.zeros((2, 80, 80, 2), dtype="float32")
    aug = GaussianNoise(["image"], stddev=0.2, input_layout="BHWC", seed=17)
    actual = ops.convert_to_numpy(aug({"image": image})["image"])
    np.testing.assert_allclose(actual.std(axis=(1, 2)), 0.2, atol=0.008)
    np.testing.assert_allclose(actual.mean(axis=(1, 2)), 0, atol=0.009)
    assert not np.array_equal(actual[..., 0], actual[..., 1])
    assert not np.array_equal(actual[0], actual[1])


def test_transform_class_conventions_and_fixed_zero_noise():
    assert RandomGamma.__bases__ == (RandomTransform,)
    assert RandomGaussianBlur.__bases__ == (RandomTransform,)
    assert GaussianNoise.__bases__ == (KeyedTransform,)
    image = np.ones((3, 4, 1), dtype="float32")
    result = GaussianNoise("image", stddev=0, input_layout="HWC")({"image": image})
    np.testing.assert_array_equal(ops.convert_to_numpy(result["image"]), image)
    assert result.get_applied_transforms()[-1]["applied"] is False


def test_sample_gate_is_shared_across_keys_but_independent_across_batch():
    image = np.broadcast_to(np.arange(6, dtype="float32").reshape(2, 3, 1), (32, 2, 3, 2))
    aug = RandomGamma(["first", "second"], 2, prob=0.5, input_layout="BHWC", seed=27)
    result = aug({"first": image, "second": image})
    first = ops.convert_to_numpy(result["first"])
    changed = np.any(first != image, axis=(1, 2, 3))
    assert changed.any() and not changed.all()
    np.testing.assert_array_equal(first, ops.convert_to_numpy(result["second"]))


def test_channel_probability_is_independent_with_shared_strength():
    image = np.broadcast_to(np.arange(6, dtype="float32").reshape(2, 3, 1), (16, 2, 3, 4))
    aug = RandomGamma("image", 2, prob=1, channel_prob=0.5, input_layout="BHWC", seed=27)
    result = ops.convert_to_numpy(aug({"image": image})["image"])
    changed_channels = np.any(result != image, axis=(1, 2))
    assert np.any((changed_channels.sum(axis=-1) > 0) & (changed_channels.sum(axis=-1) < 4))


@pytest.mark.parametrize("invert", [False, True])
def test_gamma_uses_channel_range_on_signed_values(invert):
    image = np.array([[[-2.0, 1.0], [0.0, 1.0], [2.0, 1.0]]], dtype="float32")
    aug = RandomGamma(["image"], 2.0, prob=1, input_layout="HWC", invert_image=invert)
    expected = image.copy()
    expected[0, 1, 0] = 1.0 if invert else -1.0
    np.testing.assert_allclose(ops.convert_to_numpy(aug({"image": image})["image"]), expected)


def test_gamma_retains_statistics_per_sample_and_channel():
    image = np.random.default_rng(27).normal(size=(2, 3, 4, 7, 2)).astype("float32")
    image[0, ..., 0] = -3
    aug = RandomGamma(["image"], 2.3, prob=1, input_layout="BDHWC", retain_stats=True)
    result = ops.convert_to_numpy(aug({"image": image})["image"])
    for statistic in (np.mean, np.std):
        np.testing.assert_allclose(
            statistic(result, axis=(1, 2, 3)), statistic(image, axis=(1, 2, 3)), atol=2e-6
        )
    assert not np.array_equal(result[1], image[1])


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_seeded_compose_replays_and_advances(jit):
    if jit and keras.config.backend() != "jax":
        pytest.skip("This compiled transform chain is verified on JAX.")

    def make_pipeline():
        options = {"input_layout": "BDHWC", "prob": 1, "channel_wise": True, "channel_prob": 0.75}
        return Compose(
            [
                GaussianNoise(["image"], stddev=0.1, input_layout="BDHWC", seed=17),
                RandomGaussianBlur(["image"], (0.5, 0.9), axis_wise=True, seed=19, **options),
                RandomGamma(["image"], (0.7, 1.5), sampling="balanced", seed=21, **options),
            ],
            jit_compile=jit,
        )

    batch = {"image": np.random.default_rng(22).normal(size=(3, 2, 4, 5, 2)).astype("float32")}
    first, second = make_pipeline(), make_pipeline()
    output_1 = ops.convert_to_numpy(first(batch)["image"])
    output_2 = ops.convert_to_numpy(first(batch)["image"])
    np.testing.assert_array_equal(output_1, ops.convert_to_numpy(second(batch)["image"]))
    np.testing.assert_array_equal(output_2, ops.convert_to_numpy(second(batch)["image"]))
    assert not np.array_equal(output_1, output_2)
