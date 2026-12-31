import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_full_network_replay import (
    error_stats,
    patch_dice,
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
