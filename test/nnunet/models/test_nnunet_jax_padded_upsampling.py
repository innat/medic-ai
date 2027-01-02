from types import SimpleNamespace
from unittest.mock import patch

import keras
import numpy as np
import pytest

from medicai.trainers.nnunet.models.jax_upsampling import (
    padded_conv3d_transpose,
    shuffle_conv3d_transpose,
)
from medicai.trainers.nnunet.models.unet import UNet

pytestmark = pytest.mark.unit


def _network(enabled=False, pool=None, spatial_dims=3):
    return UNet(
        spatial_dims=spatial_dims,
        n_pooling=2,
        base_filters=4,
        max_filters=16,
        pool_op_kernel_sizes=pool,
        jax_padded_upsampling=enabled,
    )


def test_padding_selection_does_not_change_highest_resolution_or_2d():
    assert not any(block.jax_padded_upsampling for block in _network().decoder_blocks)
    assert [block.jax_padded_upsampling for block in _network(True).decoder_blocks] == [True, False]
    anisotropic = _network(True, pool=((2, 2, 2), (1, 2, 2)))
    assert not any(block.jax_padded_upsampling for block in anisotropic.decoder_blocks)
    assert not any(
        block.jax_padded_upsampling for block in _network(True, spatial_dims=2).decoder_blocks
    )
    assert UNet.from_config(_network(True).get_config()).jax_padded_upsampling


def test_workaround_uses_same_weights_and_preserves_inference():
    from medicai.trainers.nnunet.models import blocks

    image = np.random.default_rng(19).normal(size=(1, 8, 8, 8, 1)).astype("float32")
    reference = _network()
    reference(image, training=False)
    candidate = _network(True)
    with patch.object(
        blocks, "padded_conv3d_transpose", wraps=blocks.padded_conv3d_transpose
    ) as spy:
        # Build directly in training mode, as the pipeline's symbolic probe does.
        candidate(keras.Input(shape=image.shape[1:]), training=True)
        candidate.set_weights(reference.get_weights())
        spy.reset_mock()
        baseline = reference(image, training=True)
        actual = candidate(image, training=True)
        assert spy.call_count == int(keras.config.backend() == "jax")
        assert tuple(actual) == tuple(baseline)
        for key in actual:
            np.testing.assert_allclose(
                keras.ops.convert_to_numpy(actual[key]),
                keras.ops.convert_to_numpy(baseline[key]),
                atol=2e-5,
                rtol=2e-5,
            )
        spy.reset_mock()
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(candidate.predict_logits(image)),
            keras.ops.convert_to_numpy(reference.predict_logits(image)),
        )
        spy.assert_not_called()


def _native_upsample(image, kernel, bias):
    dtype = image.dtype
    return keras.ops.conv_transpose(
        image, keras.ops.cast(kernel, dtype), strides=2, padding="same", data_format="channels_last"
    ) + keras.ops.cast(bias, dtype)


@pytest.mark.parametrize("upsample", [padded_conv3d_transpose, shuffle_conv3d_transpose])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_upsampling_ops_match_native_with_batch_and_singleton_depth(upsample, dtype):
    rng = np.random.default_rng(41)
    image = keras.ops.convert_to_tensor(rng.normal(size=(2, 1, 3, 4, 3)), dtype=dtype)
    kernel = keras.ops.convert_to_tensor(rng.normal(size=(2, 2, 2, 5, 3)), dtype="float32")
    bias = keras.ops.convert_to_tensor(rng.normal(size=(5,)), dtype="float32")
    actual = upsample(image, kernel, bias)
    assert actual.shape == (2, 2, 6, 8, 5)
    assert keras.ops.dtype(actual) == dtype
    tolerance = 2e-3 if dtype == "float16" else 2e-5
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(actual),
        keras.ops.convert_to_numpy(_native_upsample(image, kernel, bias)),
        atol=tolerance,
        rtol=tolerance,
    )


@pytest.mark.parametrize("upsample", [padded_conv3d_transpose, shuffle_conv3d_transpose])
def test_upsampling_ops_match_native_values_and_pullback(upsample):
    if keras.config.backend() != "jax":
        pytest.skip("Requires the JAX backend.")
    import jax

    rng = np.random.default_rng(27)
    args = tuple(
        keras.ops.convert_to_tensor(rng.normal(size=shape), dtype="float32")
        for shape in (
            (1, 2, 3, 4, 3),
            (2, 2, 2, 5, 3),
            (5,),
        )
    )
    cotangent = keras.ops.convert_to_tensor(rng.normal(size=(1, 4, 6, 8, 5)), dtype="float32")

    expected, expected_pullback = jax.vjp(jax.jit(_native_upsample), *args)
    actual, pullback = jax.vjp(jax.jit(upsample), *args)
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    for gradient, reference in zip(pullback(cotangent), expected_pullback(cotangent), strict=True):
        np.testing.assert_allclose(gradient, reference, atol=2e-5, rtol=2e-5)
