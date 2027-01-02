from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_operator_profile import (
    _cases,
    _compare,
    _decoder_cases,
    _fixtures,
    _profile,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _write_json

pytestmark = pytest.mark.unit


def test_operator_fixtures_are_channel_last_and_replayable():
    cases = _cases(batch=2, spatial=8)
    assert [case.name for case in cases] == ["conv3d", "conv_transpose3d", "instance_norm"]
    assert cases[1].input_shape == (2, 4, 4, 4, 128)
    assert all(case.output_shape == (2, 8, 8, 8, 64) for case in cases)
    for case in cases:
        image, cotangent = _fixtures(case, "float16")
        assert image.shape == case.input_shape
        assert cotangent.shape == case.output_shape
        assert cotangent.dtype == image.dtype == np.float16
        np.testing.assert_array_equal(cotangent, _fixtures(case, "float16")[1])
        assert cotangent.min() < 0 < cotangent.max()


def test_decoder_sweep_includes_v94_and_adjacent_stages():
    cases = _decoder_cases(batch=2, spatial=64)
    assert [case.input_shape for case in cases] == [
        (2, 16, 16, 16, 256),
        (2, 32, 32, 32, 128),
        (2, 64, 64, 64, 64),
    ]
    assert cases[1] == _cases(batch=2, spatial=64)[1]
    assert len({case.name for case in cases}) == 3


def test_operator_report_checks_controls_and_each_gradient(tmp_path):
    timing = {"warmup_calls": 2, "timed_calls": 3, "median_seconds": 1.0}
    trial = {
        "controls": {"image_digest": "same", "cotangent_digest": "same"},
        **dict.fromkeys(("forward", "backward", "forward_backward"), timing),
    }
    report = {
        "device": "cpu",
        "precision": "float32",
        "keras_version": "3.16.0",
        "operators": {"conv3d": trial},
    }
    arrays = {"output": np.ones(2), "input_gradient": np.ones(2), "weight_gradient_0": np.ones(2)}
    for backend in ("jax", "torch", "tensorflow"):
        _write_json(tmp_path / f"operators_{backend}.json", report)
        np.savez(tmp_path / f"{backend}_conv3d.npz", **arrays)

    assert _compare(tmp_path)["passes"]
    multi = _compare(tmp_path, ("jax", "torch", "tensorflow"))
    assert multi["passes"]
    assert set(multi["audits"]) == {"torch", "tensorflow"}
    _write_json(tmp_path / "operators_tensorflow.json", {**report, "keras_version": "nightly"})
    with pytest.raises(ValueError, match="keras_version"):
        _compare(tmp_path, ("jax", "torch", "tensorflow"))
    np.savez(tmp_path / "torch_conv3d.npz", **{**arrays, "weight_gradient_0": np.zeros(2)})
    assert not _compare(tmp_path)["passes"]

    trial["controls"] = {**trial["controls"], "cotangent_digest": "different"}
    _write_json(tmp_path / "operators_torch.json", report)
    with pytest.raises(ValueError, match="controls"):
        _compare(tmp_path)


def test_tensorflow_probe_fences_each_timed_call(tmp_path, monkeypatch):
    if keras.config.backend() != "tensorflow":
        pytest.skip("Requires the TensorFlow backend.")
    tf = pytest.importorskip("tensorflow")
    fences = []

    def synchronize():
        fences.append(True)

    monkeypatch.setattr(tf.test.experimental, "sync_devices", synchronize)
    args = SimpleNamespace(stage="tensorflow", warmup=1, steps=2, decoder_sweep=True)
    with keras.device("cpu"):
        _profile(
            args,
            _cases(1, 4)[1],
            tmp_path,
            tf.DeviceSpec(device_type="CPU", device_index=0),
            "float32",
        )
    # Three regular phases and three selected VJPs, plus setup and audit fences.
    assert len(fences) >= 6 * (args.warmup + args.steps)


@pytest.mark.parametrize("split_gradients", [False, True])
def test_operator_vjp_respects_mixed_precision(tmp_path, split_gradients):
    backend = keras.config.backend()
    if backend == "jax":
        jax = pytest.importorskip("jax")
        device = jax.devices("cpu")[0]
    elif backend == "torch":
        torch = pytest.importorskip("torch")
        device = torch.device("cpu")
    elif backend == "tensorflow":
        tf = pytest.importorskip("tensorflow")
        device = tf.DeviceSpec(device_type="CPU", device_index=0)
    else:
        pytest.skip("The operator probe supports JAX, Torch, and TensorFlow only.")

    previous = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        with keras.device("cpu"):
            cases = _decoder_cases(1, 4) if split_gradients else _cases(1, 4)
            for case in cases:
                args = SimpleNamespace(
                    stage=backend, warmup=1, steps=1, decoder_sweep=split_gradients
                )
                profile = _profile(args, case, tmp_path, device, "float16")
                if split_gradients:
                    assert set(profile["selected_backward"]) == {"input", "kernel", "bias"}
                    assert max(profile["selected_backward_relative_l2"].values()) <= 0.05
                with np.load(tmp_path / f"{backend}_{case.name}.npz") as audit:
                    assert audit["output"].dtype == np.float16
                    assert audit["input_gradient"].dtype == np.float16
    finally:
        keras.mixed_precision.set_global_policy(previous)
