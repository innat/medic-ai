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


@pytest.mark.parametrize("difference, passes", [(0.001, True), (0.5, False)])
def test_training_comparison_measures_inference_drift(tmp_path, difference, passes):
    from benchmarks.trainer_benchmark.nnunet.nnunet_fit_batches import _array_digest
    from benchmarks.trainer_benchmark.nnunet.nnunet_jax_padded_fit import _compare
    from benchmarks.trainer_benchmark.nnunet.nnunet_paired_brats import _write_json

    metadata = {
        key: "same"
        for key in (
            "inputs",
            "targets",
            "weight_digests",
            "model_parameters",
            "geometry",
            "precision",
            "device",
            "runtime",
        )
    }
    for name, offset, stages in (("native", 0, []), ("padded", difference, [0])):
        logits = np.array([1.0 + offset, 2.0], dtype=np.float16)
        _write_json(
            tmp_path / f"padded_fit_{name}.json",
            {
                **metadata,
                "inference_digest": _array_digest(logits),
                "padded_decoder_stages": stages,
                "training_step": {
                    "timed_calls": 2,
                    "warmup_calls": 1,
                    "timed_optimizer_updates": 2,
                    "final_loss": 1.0,
                },
            },
        )
        np.savez(tmp_path / f"{name}_audit.npz", logits=np.ones(2), grad_0=np.ones(2))
        np.save(tmp_path / f"{name}_inference.npy", logits, allow_pickle=False)

    result = _compare(tmp_path)
    assert not result["inference_exact_match"]
    assert result["inference_relative_l2"] > 0
    assert result["inference_max_abs"] == pytest.approx(float(np.float16(1 + difference)) - 1)
    assert result["inference_matches"] is passes
    assert result["passes"] is passes


def test_padded_workaround_runs_compiled_native_training_step(tmp_path):
    if keras.config.backend() != "jax":
        pytest.skip("Requires the JAX backend.")
    from benchmarks.trainer_benchmark.nnunet.nnunet_jax_padded_fit import (
        _compare,
        _compiled_model,
        _run_arm,
    )
    from benchmarks.trainer_benchmark.nnunet.nnunet_matched_backend import _freeze
    from benchmarks.trainer_benchmark.nnunet.nnunet_paired_brats import _write_json
    from benchmarks.trainer_benchmark.nnunet.nnunet_resident_step import _read_batches
    from medicai.trainers.nnunet.utils.config import NetworkConfig, nnUNetPlan

    source = tmp_path / "source"
    source.mkdir()
    config = NetworkConfig(
        spatial_dims=3,
        patch_size=[4, 4, 4],
        n_pooling=2,
        base_filters=2,
        max_filters=8,
        pool_op_kernel_sizes=[[2, 2, 2], [2, 2, 2]],
        deep_supervision=True,
        n_classes=3,
        n_modalities=1,
        output_activation="sigmoid",
    )
    nnUNetPlan(
        task_type="region_based",
        plan_3d_fullres=config,
        output_channels=3,
        selected_configuration="3d_fullres",
        regions={"whole": [1, 2, 4], "core": [1, 4], "enhancing": [4]},
        regions_class_order=[2, 1, 4],
    ).to_json(source / "nnunet_plans.json")
    rng = np.random.default_rng(19)
    image = rng.standard_normal((1, 4, 4, 4, 1), dtype=np.float32)
    mask = (rng.random((1, 4, 4, 4, 3)) > 0.8).astype(np.float32)
    np.savez(tmp_path / "batch_0.npz", image=image, final=mask, aux_0=mask[:, ::2, ::2, ::2])
    _, digests = _read_batches(tmp_path, 1)
    _write_json(
        tmp_path / "prepared.json",
        {"inputs": digests, "effective_geometry": {"patch_size": [4, 4, 4]}},
    )
    keras.backend.clear_session()
    _freeze(tmp_path, build_model=_compiled_model)
    for stage in ("native", "padded"):
        keras.backend.clear_session()
        _run_arm(SimpleNamespace(stage=stage, device="cpu", batches=1, warmup=1, steps=2), tmp_path)
    report = _compare(tmp_path)
    assert report["passes"]
    assert report["inference_matches"]
    assert report["arms"]["padded"]["padded_decoder_stages"] == [0]
    assert report["arms"]["padded"]["training_step"]["timed_optimizer_updates"] == 2

    keras.backend.clear_session()
    _run_arm(
        SimpleNamespace(
            stage="shuffle", device="cpu", batches=1, warmup=1, steps=2, training_only=True
        ),
        tmp_path,
    )
    training_report = _compare(tmp_path, candidate="shuffle", training_only=True)
    assert training_report["passes"]
    assert "inference_matches" not in training_report
    assert not (tmp_path / "shuffle_inference.npy").exists()
    assert training_report["arms"]["shuffle"]["training_step"]["timed_optimizer_updates"] == 2

    keras.backend.clear_session()
    _run_arm(
        SimpleNamespace(
            stage="shuffle_all", device="cpu", batches=1, warmup=1, steps=2, training_only=True
        ),
        tmp_path,
    )
    incremental = _compare(
        tmp_path, baseline="shuffle", candidate="shuffle_all", training_only=True
    )
    assert incremental["passes"]
    assert incremental["arms"]["shuffle_all"]["padded_decoder_stages"] == [0, 1]
    assert incremental["arms"]["shuffle_all"]["training_step"]["timed_optimizer_updates"] == 2
    assert not (tmp_path / "shuffle_all_inference.npy").exists()

    candidate = incremental["arms"]["shuffle_all"]
    candidate["padded_decoder_stages"] = [1]
    _write_json(tmp_path / "padded_fit_shuffle_all.json", candidate)
    with pytest.raises(ValueError, match="must be the only added shuffle stage"):
        _compare(tmp_path, baseline="shuffle", candidate="shuffle_all", training_only=True)
