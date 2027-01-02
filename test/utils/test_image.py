import json
from pathlib import Path

import numpy as np
import pytest
from keras import config, device
from keras import ops
from scipy.interpolate import BSpline
from scipy.ndimage import zoom

from medicai.utils import image as image_utils
from medicai.utils.image import resample_displacement_field, resize_volumes

_VTK_CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "tricubic_vtk.json").read_text(encoding="utf-8")
)["cases"]


def as_tensor(array, dtype=None):
    return ops.convert_to_tensor(np.asarray(array), dtype=dtype)


def require_torch():
    try:
        import torch
    except ImportError:
        pytest.skip("Torch is required for the reference comparison.")
    return torch


def scipy_bspline_reference(field, target_shape):
    """Evaluate the same uniform cubic B-spline control-point convention."""
    field = np.asarray(field)
    rank = len(target_shape)
    input_shape = field.shape[1 : rank + 1]
    basis = BSpline.basis_element(np.arange(-2, 3, dtype=np.float64))
    output = np.zeros((field.shape[0], *target_shape, field.shape[-1]), dtype=field.dtype)

    for batch in range(field.shape[0]):
        for output_index in np.ndindex(*target_shape):
            neighbors = []
            for axis, output_position in enumerate(output_index):
                scale = max(input_shape[axis] - 1, 0) / max(target_shape[axis] - 1, 1)
                coordinate = output_position * scale
                base = int(np.floor(coordinate))
                fraction = coordinate - base
                axis_neighbors = []
                for offset in (-1, 0, 1, 2):
                    index = np.clip(base + offset, 0, input_shape[axis] - 1)
                    weight = float(basis(fraction - offset))
                    axis_neighbors.append((index, weight))
                neighbors.append(axis_neighbors)

            for choices in np.ndindex(*(4,) * rank):
                source = tuple(neighbors[axis][choice][0] for axis, choice in enumerate(choices))
                weight = np.prod(
                    [neighbors[axis][choice][1] for axis, choice in enumerate(choices)]
                )
                output[(batch, *output_index)] += field[(batch, *source)] * weight
    return output


def numpy_tricubic_reference(volumes, target_shape, align_corners=False):
    """Evaluate the tensor product of the Keys distance kernel directly."""

    def weight(distance):
        t = abs(distance)
        if t <= 1:
            return 1.5 * t**3 - 2.5 * t**2 + 1
        if t < 2:
            return -0.5 * t**3 + 2.5 * t**2 - 4 * t + 2
        return 0.0

    output = np.empty((volumes.shape[0], *target_shape, volumes.shape[-1]))
    for position in np.ndindex(*target_shape):
        axes = []
        for index, source, target in zip(position, volumes.shape[1:4], target_shape, strict=True):
            if align_corners:
                center = index * (source - 1) / max(target - 1, 1)
            else:
                center = (index + 0.5) * source / target - 0.5
            base = int(np.floor(center))
            axes.append(
                [
                    (min(max(i, 0), source - 1), weight(center - i))
                    for i in range(base - 1, base + 3)
                ]
            )
        output[(slice(None), *position)] = sum(
            wz * wy * wx * volumes[:, z, y, x].astype(np.float64)
            for z, wz in axes[0]
            for y, wy in axes[1]
            for x, wx in axes[2]
        )
    return output


def scipy_image_spline_reference(images, shape):
    scale = tuple(new / old for old, new in zip(images.shape[1:-1], shape, strict=True))
    return np.stack(
        [
            np.stack(
                [
                    zoom(image[..., channel], scale, order=3, mode="nearest", grid_mode=True)
                    for channel in range(image.shape[-1])
                ],
                axis=-1,
            )
            for image in images
        ]
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("spatial_shape", "target"),
    [((5, 7), (11, 4)), ((4, 3, 7), (5, 6, 3)), ((1, 4, 5), (3, 1, 8))],
    ids=["2d", "3d", "singleton-axes"],
)
def test_cubic_image_spline_matches_prefiltered_scipy(spatial_shape, target):
    images = np.random.default_rng(7).normal(size=(2, *spatial_shape, 2)).astype(np.float32)
    actual = image_utils._resize_cubic_spline(as_tensor(images), target)
    expected = scipy_image_spline_reference(images, target)
    np.testing.assert_allclose(ops.convert_to_numpy(actual), expected, atol=4e-6, rtol=4e-6)
    assert actual.dtype == as_tensor(images).dtype


@pytest.mark.unit
def test_cubic_image_spline_preserves_edge_impulse_and_constant():
    images = np.full((1, 5, 6, 2), -2, dtype=np.float32)
    images[0, 0, 0, 0] = 3
    target = (11, 13)
    actual = ops.convert_to_numpy(image_utils._resize_cubic_spline(as_tensor(images), target))
    expected = scipy_image_spline_reference(images, target)
    np.testing.assert_allclose(actual, expected, atol=4e-6, rtol=4e-6)
    np.testing.assert_allclose(actual[..., 1], -2, atol=1e-6)


@pytest.mark.unit
def test_cubic_image_spline_jax_jit_matches_scipy():
    if config.backend() != "jax":
        pytest.skip("This test verifies JAX compilation.")
    import jax

    data = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4, 1)
    target = (4, 5, 3)
    resize_spline = jax.jit(lambda x: image_utils._resize_cubic_spline(x, target))
    actual = ops.convert_to_numpy(resize_spline(as_tensor(data)))
    np.testing.assert_allclose(
        actual, scipy_image_spline_reference(data, target), atol=4e-6, rtol=4e-6
    )


@pytest.mark.gpu
def test_cubic_image_spline_matches_scipy_on_gpu():
    data = np.random.default_rng(7).normal(size=(1, 5, 8, 7, 2)).astype(np.float32)
    target = (7, 11, 4)
    with device("gpu:0"):
        output = image_utils._resize_cubic_spline(as_tensor(data), target)
    assert any(name in str(output.device).lower() for name in ("cuda", "gpu"))
    np.testing.assert_allclose(
        ops.convert_to_numpy(output),
        scipy_image_spline_reference(data, target),
        atol=5e-6,
        rtol=5e-6,
    )


@pytest.mark.unit
@pytest.mark.parametrize("align_corners", (False, True), ids=["half-pixel", "align-corners"])
@pytest.mark.parametrize(
    ("spatial_shape", "target"),
    [((4, 3, 5), (3, 7, 8)), ((1, 4, 5), (3, 1, 8))],
    ids=["mixed-up-down", "singleton-axes"],
)
def test_tricubic_volume_matches_numpy(spatial_shape, target, align_corners):
    data = np.random.default_rng(7).normal(size=(2, *spatial_shape, 2)).astype(np.float32)
    output = resize_volumes(
        as_tensor(data), *target, method="tricubic", align_corners=align_corners
    )
    expected = numpy_tricubic_reference(data, target, align_corners=align_corners)
    np.testing.assert_allclose(ops.convert_to_numpy(output), expected, atol=2e-6, rtol=2e-6)


@pytest.mark.unit
@pytest.mark.parametrize("case", _VTK_CASES, ids=lambda case: case["id"])
def test_tricubic_volume_matches_vtk_fixture(case):
    shape = case["input_shape"]
    target = case["output_shape"]
    data = np.asarray(case["input"], dtype=np.float32).reshape(1, *shape)
    expected = np.asarray(case["expected"]).reshape(1, *target, shape[-1])
    output = resize_volumes(
        as_tensor(data), *target, method="tricubic", align_corners=case["align_corners"]
    )
    # VTK quantizes fractional voxel coordinates; do not require bitwise agreement.
    np.testing.assert_allclose(ops.convert_to_numpy(output), expected, atol=4e-5, rtol=1e-6)


@pytest.mark.unit
def test_tricubic_preserves_samples_at_unchanged_size_and_float16_output():
    data = np.arange(3 * 4 * 5, dtype=np.float16).reshape(1, 3, 4, 5, 1)
    output = resize_volumes(as_tensor(data), 3, 4, 5, method="tricubic")
    assert ops.convert_to_numpy(output).dtype == np.float16
    np.testing.assert_array_equal(ops.convert_to_numpy(output), data)
    constant = resize_volumes(as_tensor(np.full_like(data, -3)), 6, 7, 2, method="tricubic")
    np.testing.assert_array_equal(ops.convert_to_numpy(constant), np.full((1, 6, 7, 2, 1), -3))


@pytest.mark.unit
def test_tricubic_requires_floating_intensities():
    with pytest.raises(ValueError, match="floating-point"):
        resize_volumes(ops.ones((1, 2, 2, 2, 1), dtype="int32"), 3, 4, 5, method="tricubic")


@pytest.mark.gpu
def test_tricubic_gpu_matches_numpy():
    data = np.random.default_rng(7).normal(size=(2, 3, 4, 5, 2)).astype(np.float32)
    target = (4, 5, 3)
    with device("gpu:0"):
        output = resize_volumes(as_tensor(data), *target, method="tricubic")
    assert any(name in str(output.device).lower() for name in ("cuda", "gpu"))
    np.testing.assert_allclose(
        ops.convert_to_numpy(output), numpy_tricubic_reference(data, target), atol=2e-6, rtol=2e-6
    )


@pytest.mark.unit
def test_resize_volumes_trilinear_shape_and_dtype():
    volumes = as_tensor(np.random.default_rng(7).random((2, 4, 6, 8, 1), dtype=np.float32))
    out = resize_volumes(volumes, depth=2, height=3, width=4, method="trilinear")

    assert out.shape == (2, 2, 3, 4, 1)
    assert out.dtype == volumes.dtype


@pytest.mark.unit
def test_resize_volumes_nearest_shape_and_dtype():
    volumes = as_tensor(np.random.default_rng(7).integers(0, 10, (1, 5, 5, 5, 2), dtype=np.int32))
    out = resize_volumes(volumes, depth=3, height=4, width=2, method="nearest")

    assert out.shape == (1, 3, 4, 2, 2)
    assert out.dtype == volumes.dtype


@pytest.mark.unit
@pytest.mark.parametrize("method", ["trilinear", "nearest"])
def test_resize_volumes_matches_torch_3d_reference(method):
    torch = require_torch()
    torch_input = torch.from_numpy(
        # Torch uses (N, C, D, H, W); the utility uses (N, D, H, W, C).
        np.random.default_rng(7).random((2, 2, 3, 4, 5), dtype=np.float32)
    )
    # Integer upscaling keeps the nearest-neighbor coordinate mapping identical
    # between this utility and ``torch.nn.functional.interpolate``.
    target_shape = (6, 8, 10)

    torch_kwargs = {"size": target_shape, "mode": method}
    if method == "trilinear":
        torch_kwargs["align_corners"] = False
    torch_output = torch.nn.functional.interpolate(torch_input, **torch_kwargs)

    keras_input = as_tensor(torch_input.numpy().transpose(0, 2, 3, 4, 1))
    output = resize_volumes(
        keras_input,
        depth=target_shape[0],
        height=target_shape[1],
        width=target_shape[2],
        method=method,
        align_corners=False,
    )
    output_np = ops.convert_to_numpy(output)
    reference_np = torch_output.numpy().transpose(0, 2, 3, 4, 1)

    np.testing.assert_allclose(output_np, reference_np, atol=1e-6, rtol=1e-6)


@pytest.mark.unit
def test_resize_volumes_unsupported_method_raises():
    volumes = ops.ones((1, 2, 2, 2, 1), dtype="float32")
    with pytest.raises(ValueError, match="Unsupported resize method"):
        resize_volumes(volumes, depth=2, height=2, width=2, method="bicubic")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("input_shape", "target_shape"),
    [((1, 4, 5, 2), (6, 8)), ((1, 4, 5, 6, 3), (6, 8, 9))],
    ids=["2d", "3d"],
)
def test_resample_displacement_field_bspline_matches_scipy(input_shape, target_shape):
    field_np = np.random.default_rng(7).normal(size=input_shape).astype(np.float32)
    expected = scipy_bspline_reference(field_np, target_shape)

    actual = ops.convert_to_numpy(
        resample_displacement_field(
            as_tensor(field_np),
            target_shape=target_shape,
            interpolation="bspline",
        )
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.unit
def test_resample_displacement_field_bilinear_supports_2d_fields():
    field = as_tensor(np.zeros((2, 4, 5, 2), dtype=np.float32))

    output = resample_displacement_field(
        field,
        target_shape=(7, 8),
        interpolation="bilinear",
    )

    assert tuple(ops.shape(output)) == (2, 7, 8, 2)
    assert output.dtype == field.dtype
