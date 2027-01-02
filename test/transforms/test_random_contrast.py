import keras
import numpy as np
import pytest
from keras import ops

from medicai.transforms import Compose, RandomContrast, RandomTransform, TensorBundle

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "layout, shape",
    [
        ("HWC", (5, 7, 3)),
        ("DHWC", (3, 5, 7, 3)),
        ("BHWC", (2, 5, 7, 3)),
        ("BDHWC", (2, 3, 5, 7, 3)),
    ],
)
@pytest.mark.parametrize("preserve_range", [True, False], ids=["clipped", "unclipped"])
def test_matches_channelwise_reference(layout, shape, preserve_range):
    image = np.random.default_rng(11).normal(size=shape).astype("float32")
    image[..., 1] = image[..., 1] * 40 - 700
    image[..., 2] = 13.75
    if layout.startswith("B"):
        image[1] += 20
    label = (image[..., :1] > 0).astype("int32")
    contrast = RandomContrast(
        "image", 1.5, prob=1, input_layout=layout, preserve_range=preserve_range
    )
    result = contrast(TensorBundle({"image": image, "label": label}, meta={"case_id": "scan"}))
    spatial = tuple(range(int(layout.startswith("B")), image.ndim - 1))
    mean = image.astype("float64").mean(axis=spatial, keepdims=True)
    expected = mean + 1.5 * (image - mean)
    if preserve_range:
        expected = np.clip(
            expected, image.min(axis=spatial, keepdims=True), image.max(axis=spatial, keepdims=True)
        )
    actual = ops.convert_to_numpy(result["image"])
    assert actual.shape == image.shape and actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(actual[..., 2], image[..., 2])
    np.testing.assert_array_equal(ops.convert_to_numpy(result["label"]), label)
    assert result.meta["case_id"] == "scan"


def test_zero_factor_flattens_each_channel_without_changing_dtype():
    image = np.array([[[-4.0, 2.0], [0.0, 3.0], [1.0, 10.0]]], dtype="float16")
    result = RandomContrast("image", 0, prob=1, input_layout="HWC")({"image": image})["image"]
    actual = ops.convert_to_numpy(result)
    assert actual.dtype == np.float16
    np.testing.assert_array_equal(actual, np.broadcast_to(image.mean(axis=(0, 1)), image.shape))


@pytest.mark.parametrize("channel_wise", [False, True], ids=["shared", "independent"])
def test_balanced_sampling_and_channel_sharing(channel_wise):
    sample = np.array([-1.0, 0.0, 1.0], dtype="float32").reshape(1, 1, 3, 1)
    image = np.broadcast_to(sample, (4096, 1, 3, 2)).copy()
    result = RandomContrast(
        "image",
        (0.9, 2.0),
        prob=1,
        channel_wise=channel_wise,
        preserve_range=False,
        sampling="balanced",
        input_layout="BHWC",
        seed=7,
    )({"image": image})["image"]
    factors = ops.convert_to_numpy(result)[:, 0, 2]
    assert 0.46 < (factors < 1).mean() < 0.54
    assert factors.min() >= 0.9 and factors.max() <= 2.0
    if channel_wise:
        assert not np.array_equal(factors[:, 0], factors[:, 1])
    else:
        np.testing.assert_array_equal(factors[:, 0], factors[:, 1])


@pytest.mark.parametrize(
    "factor, options", [(1, {"prob": 1}), (2, {"prob": 0}), (2, {"prob": 1, "channel_prob": 0})]
)
def test_identity_and_probability_endpoints(factor, options):
    image = np.arange(24, dtype="float32").reshape(3, 4, 2)
    result = RandomContrast("image", factor, input_layout="HWC", **options)({"image": image})
    np.testing.assert_array_equal(ops.convert_to_numpy(result["image"]), image)
    assert result.get_applied_transforms()[-1]["applied"] is False


def test_sample_gate_is_independent_and_shared_across_selected_keys():
    image = np.broadcast_to(np.arange(6, dtype="float32").reshape(2, 3, 1), (32, 2, 3, 2))
    contrast = RandomContrast(["first", "second"], 0.5, prob=0.5, input_layout="BHWC", seed=27)
    result = contrast({"first": image, "second": image})
    first = ops.convert_to_numpy(result["first"])
    changed = np.any(first != image, axis=(1, 2, 3))
    assert changed.any() and not changed.all()
    np.testing.assert_array_equal(first, ops.convert_to_numpy(result["second"]))


def test_validation_and_missing_keys():
    assert RandomContrast.__bases__ == (RandomTransform,)
    for invalid in (-1, (1.2, 0.8), np.inf):
        with pytest.raises(ValueError, match="factor_range"):
            RandomContrast("image", invalid, input_layout="HWC")
    with pytest.raises(ValueError, match="sampling"):
        RandomContrast("image", 2, sampling="normal", input_layout="HWC")
    with pytest.raises(ValueError, match="channel_prob"):
        RandomContrast("image", 2, channel_prob=1.1, input_layout="HWC")
    contrast = RandomContrast("image", 2, prob=1, input_layout="HWC")
    with pytest.raises(TypeError, match="floating-point"):
        contrast({"image": np.ones((2, 3, 1), dtype="int32")})
    with pytest.raises(KeyError, match="image"):
        contrast({})
    permissive = RandomContrast("image", 2, input_layout="HWC", allow_missing_keys=True)
    assert "image" not in permissive({}).data


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_seeded_compose_replays_and_advances(jit):
    if jit and keras.config.backend() != "jax":
        pytest.skip("The compiled transform is verified on JAX.")

    def make_compose():
        return Compose(
            [
                RandomContrast(
                    "image",
                    (0.75, 1.25),
                    prob=0.8,
                    channel_wise=True,
                    channel_prob=0.7,
                    input_layout="BDHWC",
                    seed=11,
                )
            ],
            jit_compile=jit,
        )

    first, second = make_compose(), make_compose()
    sample = {"image": np.random.default_rng(15).normal(size=(4, 3, 5, 6, 3)).astype("float32")}
    a = ops.convert_to_numpy(first(sample)["image"])
    b = ops.convert_to_numpy(first(sample)["image"])
    np.testing.assert_array_equal(a, ops.convert_to_numpy(second(sample)["image"]))
    np.testing.assert_array_equal(b, ops.convert_to_numpy(second(sample)["image"]))
    assert not np.array_equal(a, b)
