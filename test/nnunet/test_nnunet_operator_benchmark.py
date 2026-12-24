from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks.nnunet_operator_profile import _cases, _compare, _fixtures, _profile
from benchmarks.nnunet_paired_brats import _write_json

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


def test_operator_report_checks_controls_and_each_gradient(tmp_path):
    timing = {"warmup_calls": 2, "timed_calls": 3, "median_seconds": 1.0}
    trial = {
        "controls": {"image_digest": "same", "cotangent_digest": "same"},
        **dict.fromkeys(("forward", "backward", "forward_backward"), timing),
    }
    report = {"device": "cpu", "precision": "float32", "operators": {"conv3d": trial}}
    arrays = {"output": np.ones(2), "input_gradient": np.ones(2), "weight_gradient_0": np.ones(2)}
    for backend in ("jax", "torch"):
        _write_json(tmp_path / f"operators_{backend}.json", report)
        np.savez(tmp_path / f"{backend}_conv3d.npz", **arrays)

    assert _compare(tmp_path)["passes"]
    np.savez(tmp_path / "torch_conv3d.npz", **{**arrays, "weight_gradient_0": np.zeros(2)})
    assert not _compare(tmp_path)["passes"]

    trial["controls"] = {**trial["controls"], "cotangent_digest": "different"}
    _write_json(tmp_path / "operators_torch.json", report)
    with pytest.raises(ValueError, match="controls"):
        _compare(tmp_path)


def test_operator_vjp_respects_mixed_precision(tmp_path):
    backend = keras.config.backend()
    if backend == "jax":
        jax = pytest.importorskip("jax")
        device = jax.devices("cpu")[0]
    elif backend == "torch":
        torch = pytest.importorskip("torch")
        device = torch.device("cpu")
    else:
        pytest.skip("The operator probe supports JAX and Torch only.")

    previous = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        with keras.device("cpu"):
            for case in _cases(batch=1, spatial=4):
                args = SimpleNamespace(stage=backend, warmup=1, steps=1)
                _profile(args, case, tmp_path, device, "float16")
                with np.load(tmp_path / f"{backend}_{case.name}.npz") as audit:
                    assert audit["output"].dtype == np.float16
                    assert audit["input_gradient"].dtype == np.float16
    finally:
        keras.mixed_precision.set_global_policy(previous)
