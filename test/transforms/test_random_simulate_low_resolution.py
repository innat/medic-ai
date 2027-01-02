import keras
import numpy as np
import pytest
from keras import ops

from medicai.transforms import Compose, RandomSimulateLowResolution, RandomTransform, TensorBundle
from medicai.transforms.random.random_simulate_low_resolution import _round_scaled_size

pytestmark = pytest.mark.unit


def test_size_rounding_matches_upstream_around_half_integer_boundaries():
    sizes = np.array([5, 7, 13, 63, 127, 128, 155, 256, 320, 511, 512, 1024], dtype="int32")
    sizes = np.repeat(sizes, sizes)
    centers = np.concatenate([np.arange(size) + 0.5 for size in np.unique(sizes)])
    cuts = (centers / sizes).astype("float32")
    scales = np.stack([np.nextafter(cuts, np.float32(0)), cuts, np.nextafter(cuts, np.float32(1))])
    expected = np.clip(np.rint(scales.astype("float64") * sizes), 1, sizes).astype("int32")
    actual = _round_scaled_size(ops.convert_to_tensor(scales), ops.convert_to_tensor(sizes))
    np.testing.assert_array_equal(ops.convert_to_numpy(actual), expected)


def _reference(channel, scales):
    """Materialize the smaller image, then linearly upsample each spatial axis."""
    shape = channel.shape
    sizes = [max(1, round(n * float(np.float32(s)))) for n, s in zip(shape, scales, strict=True)]
    result = channel
    for axis, (size, reduced) in enumerate(zip(shape, sizes, strict=True)):
        centers = np.arange(reduced, dtype=np.float32) + np.float32(0.5)
        indices = np.floor(centers * np.float32(size / reduced)).astype(np.int32)
        result = np.take(result, np.minimum(indices, size - 1), axis=axis)
    for axis, (size, reduced) in enumerate(zip(shape, sizes, strict=True)):
        centers = np.arange(size, dtype=np.float32) + np.float32(0.5)
        points = np.clip(centers * np.float32(reduced / size) - 0.5, 0, reduced - 1)
        lo = np.floor(points).astype(np.int32)
        weight_shape = [1] * result.ndim
        weight_shape[axis] = size
        fraction = (points - lo).reshape(weight_shape)
        lo_values = np.take(result, lo, axis=axis)
        hi_values = np.take(result, np.minimum(lo + 1, reduced - 1), axis=axis)
        result = (1 - fraction) * lo_values + fraction * hi_values
    return result.astype(channel.dtype)


@pytest.mark.parametrize(
    "layout, shape, scale",
    [
        ("HWC", (5, 7, 2), 0.7),  # float32 0.7 on length five rounds to three upstream
        ("DHWC", (9, 7, 5, 2), 0.5),  # ties to even
        ("BHWC", (3, 8, 9, 2), 0.63),
        ("BDHWC", (2, 1, 7, 6, 2), 0.1),  # singleton and minimum size guard
    ],
)
def test_shapes_signed_intensities_and_label_passthrough(layout, shape, scale):
    image = np.random.default_rng(12).normal(size=shape).astype("float32")
    label = (image[..., :1] > 0).astype("int32")
    transform = RandomSimulateLowResolution(
        "image", scale, prob=1, channel_prob=1, input_layout=layout
    )
    result = transform(TensorBundle({"image": image, "label": label}, meta={"case": "scan"}))
    actual = ops.convert_to_numpy(result["image"])
    batched = image if layout.startswith("B") else image[None]
    scales = (scale,) * (batched.ndim - 2)
    expected = np.stack(
        [
            np.stack([_reference(case[..., c], scales) for c in range(shape[-1])], axis=-1)
            for case in batched
        ]
    )
    np.testing.assert_allclose(
        actual, expected if layout.startswith("B") else expected[0], rtol=4e-6, atol=4e-6
    )
    assert actual.shape == image.shape and actual.dtype == image.dtype
    np.testing.assert_array_equal(ops.convert_to_numpy(result["label"]), label)
    assert result.meta["case"] == "scan"


@pytest.mark.parametrize(
    "shape, ignored", [((5, 7), ()), ((7, 9, 11), ()), ((5, 7, 9), (0,)), ((31, 32, 65), ())]
)
@pytest.mark.parametrize("scale", [0.5, 0.7, 0.81])
def test_matches_upstream_pytorch_interpolation(shape, ignored, scale):
    torch = pytest.importorskip("torch")
    image = np.random.default_rng(18).normal(size=(*shape, 2)).astype("float32")
    layout = "HWC" if len(shape) == 2 else "DHWC"
    transform = RandomSimulateLowResolution(
        "image",
        scale,
        prob=1,
        channel_prob=1,
        ignore_axes=ignored,
        input_layout=layout,
    )
    mode = "bilinear" if len(shape) == 2 else "trilinear"
    reference_input = torch.from_numpy(np.moveaxis(image, -1, 0).copy())[None]
    sizes = [
        round(n * float(np.float32(scale))) if axis not in ignored else n
        for axis, n in enumerate(shape)
    ]
    down = torch.nn.functional.interpolate(reference_input, size=sizes, mode="nearest-exact")
    up = torch.nn.functional.interpolate(down, size=shape, mode=mode, align_corners=False)
    expected = np.moveaxis(up[0].numpy(), 0, -1)
    actual = ops.convert_to_numpy(transform({"image": image})["image"])
    # Separable Keras blends and PyTorch's multidimensional kernels round differently.
    np.testing.assert_allclose(actual, expected, rtol=5e-6, atol=1.5e-5)


def test_different_axis_scales_per_channel_and_sample(monkeypatch):
    image = np.random.default_rng(25).normal(size=(2, 5, 7, 3)).astype("float32")
    transform = RandomSimulateLowResolution(
        "image",
        (0.5, 0.9),
        prob=1,
        channel_prob=1,
        axis_wise=True,
        allowed_channels=(0, 2),
        input_layout="BHWC",
    )
    scales = np.array(
        [[[0.7, 0.5], [0.65, 0.8], [0.8, 0.6]], [[0.8, 0.9], [0.5, 0.7], [0.6, 0.5]]],
        dtype="float32",
    )
    monkeypatch.setattr(transform, "_sample_scales", lambda _: ops.convert_to_tensor(scales))
    actual = ops.convert_to_numpy(transform({"image": image})["image"])
    expected = image.copy()
    for batch in range(2):
        for channel in (0, 2):
            expected[batch, ..., channel] = _reference(
                image[batch, ..., channel], scales[batch, channel]
            )
    np.testing.assert_allclose(actual, expected, atol=4e-6, rtol=4e-6)
    np.testing.assert_array_equal(actual[..., 1], image[..., 1])


@pytest.mark.parametrize(
    "options",
    [
        {"scale_range": 1},
        {"prob": 0},
        {"channel_prob": 0},
        {"ignore_axes": (0, 1)},
        {"allowed_channels": ()},
    ],
)
def test_noop_preserves_float16_exactly(options):
    image = np.arange(24, dtype="float16").reshape(3, 4, 2) - 8
    config = {"scale_range": 0.5, "prob": 1, "channel_prob": 1, **options}
    result = RandomSimulateLowResolution("image", input_layout="HWC", **config)({"image": image})
    actual = ops.convert_to_numpy(result["image"])
    assert actual.dtype == image.dtype
    np.testing.assert_array_equal(actual, image)


def test_invalid_arguments():
    assert RandomSimulateLowResolution.__bases__ == (RandomTransform,)
    for options, match in [
        ({"scale_range": 1.2}, "scale_range"),
        ({"scale_range": 0}, "scale_range"),
        ({"ignore_axes": (2,)}, "ignore_axes"),
        ({"ignore_axes": (0, 0)}, "ignore_axes"),
        ({"channel_prob": 1.1}, "channel_prob"),
    ]:
        with pytest.raises(ValueError, match=match):
            RandomSimulateLowResolution("image", input_layout="HWC", **options)
    transform = RandomSimulateLowResolution(
        "image",
        0.5,
        prob=1,
        channel_prob=1,
        allowed_channels=(2,),
        input_layout="HWC",
    )
    with pytest.raises(ValueError, match="allowed_channels"):
        transform({"image": np.ones((4, 4, 2), dtype="float32")})


@pytest.mark.parametrize("jit", [False, True])
def test_seeded_compose_replays_different_grids(jit):
    if jit and keras.config.backend() != "jax":
        pytest.skip("Compiled transform is verified on JAX.")

    def make_compose():
        return Compose(
            [
                RandomSimulateLowResolution(
                    "image",
                    (0.5, 0.95),
                    prob=1,
                    channel_prob=0.75,
                    ignore_axes=(0,),
                    input_layout="BDHWC",
                    seed=17,
                )
            ],
            jit_compile=jit,
        )

    batch = {"image": np.random.default_rng(31).normal(size=(3, 2, 8, 9, 3)).astype("float32")}
    first, second = make_compose(), make_compose()
    a = ops.convert_to_numpy(first(batch)["image"])
    b = ops.convert_to_numpy(first(batch)["image"])
    np.testing.assert_array_equal(a, ops.convert_to_numpy(second(batch)["image"]))
    np.testing.assert_array_equal(b, ops.convert_to_numpy(second(batch)["image"]))
    assert not np.array_equal(a, b)
