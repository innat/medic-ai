import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_matched_backend import _compare
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _write_json

pytestmark = pytest.mark.unit


def _report():
    measure = {"timed_calls": 8, "warmup_calls": 2}
    return {
        "inputs": [{"image": "identical"}],
        "weight_digests": ["same"],
        "model_parameters": 2,
        "device": "cpu",
        "precision": "mixed_float16",
        "forward": measure,
        "gradient": measure,
        "numerical_audit": {"logit_dtype": "float16"},
    }


def test_backend_comparison_audits_shared_weights_and_numerics(tmp_path):
    for name in ("jax", "torch"):
        _write_json(tmp_path / f"matched_{name}.json", _report())
        np.savez(
            tmp_path / f"{name}_audit.npz",
            logits=np.array([2.0, 4.0]),
            grad_0=np.array([4.0, 2.0]),
        )

    assert _compare(tmp_path)["numerical_audit"] == {
        "logit_relative_l2": 0,
        "gradient_relative_l2": 0,
        "passes": True,
    }
    np.savez(tmp_path / "torch_audit.npz", logits=np.array([2.0, 4.0]), grad_0=np.zeros(2))
    checked = _compare(tmp_path)["numerical_audit"]
    assert checked["gradient_relative_l2"] == 1
    assert not checked["passes"]

    _write_json(tmp_path / "matched_torch.json", {**_report(), "weight_digests": ["different"]})
    with pytest.raises(ValueError, match="weight_digests"):
        _compare(tmp_path)
