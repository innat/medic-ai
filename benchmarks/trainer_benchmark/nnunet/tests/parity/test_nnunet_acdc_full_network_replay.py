import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_full_network_replay import (
    error_stats,
    logits_objective,
    patch_dice,
    state_digest,
)


@pytest.mark.unit
def test_error_stats_distinguishes_zero_reference_from_nonfinite():
    zero = np.zeros((2,), dtype=np.float32)
    report = error_stats(np.ones_like(zero), zero)
    assert report["finite"]
    assert report["relative_l2"] is None
    assert report["max_abs"] == 1.0
    assert error_stats(zero, zero)["relative_l2"] == 0.0
    assert not error_stats(np.array([np.nan, 0]), zero)["finite"]
    with pytest.raises(ValueError, match="shape mismatch"):
        error_stats(zero, zero[None])


@pytest.mark.unit
def test_patch_dice_reports_absent_classes_separately():
    labels = np.array([1, 1, 2, 0]).reshape(1, 1, 2, 2, 1)
    logits = np.eye(4)[[1, 0, 2, 0]].reshape(1, 1, 2, 2, 4)
    assert patch_dice(logits, labels) == {"RV": 2 / 3, "MYO": 1.0, "LV": None}


@pytest.mark.unit
def test_amp_logit_comparison_accumulates_norm_in_float32():
    expected = np.full((1000,), 100, dtype=np.float16)
    report = error_stats(expected + np.float16(1), expected)
    assert report["relative_l2"] == pytest.approx(0.01)


@pytest.mark.unit
def test_shared_state_digest_includes_momentum():
    weights = np.array([1.0], dtype=np.float32)
    first = {"weight.kernel": weights, "momentum.kernel": np.zeros_like(weights)}
    later = {**first, "momentum.kernel": np.ones_like(weights)}
    assert state_digest(first, ["kernel"]) != state_digest(later, ["kernel"])


@pytest.mark.unit
def test_logits_objective_preserves_penalty_below_probability_floor():
    from keras import ops

    from medicai.trainers.nnunet.training.objectives import nnUNetDiceCELoss

    logits = ops.convert_to_tensor([[[[[-30.0, 0.0, 0.0, 0.0]]]]])
    labels = ops.zeros((1, 1, 1, 1, 1), dtype="int32")
    clipped = nnUNetDiceCELoss("multi_class", 4, batch_dice=False)
    delta = logits_objective(False)(labels, logits) - clipped(labels, ops.softmax(logits))
    assert float(ops.convert_to_numpy(delta)) == pytest.approx(30 + np.log(3e-7), abs=1e-5)
