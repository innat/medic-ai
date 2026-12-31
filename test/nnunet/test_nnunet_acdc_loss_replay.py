import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_loss_replay import (
    compare_head,
    floor_summary,
    weighted_comparison,
)


@pytest.mark.unit
def test_floor_summary_counts_only_the_true_class():
    probabilities = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    labels = np.array([[1], [3]], dtype=np.int32)
    report = floor_summary(probabilities, labels, 1e-7)
    assert report["clipped_voxels"] == 1
    assert report["clipped_by_class"] == {"background": 0, "RV": 0, "MYO": 0, "LV": 1}


@pytest.mark.unit
def test_weighted_comparison_uses_disjoint_head_gradients():
    def entry(delta, reference, relative):
        return {
            "native": {
                "value_error": delta,
                "gradient": {"finite": True, "reference_l2": reference, "relative_l2": relative},
            }
        }

    heads = {"final": entry(0.25, 4, 0.5), "aux_0": entry(-0.5, 2, 0.5)}
    report = weighted_comparison(heads, {"final": 2 / 3, "aux_0": 1 / 3}, "native")
    assert report["value_error"] == pytest.approx(0)
    assert report["gradient_relative_l2"] == pytest.approx(0.5)


@pytest.mark.unit
def test_shared_logits_detect_floor_and_keep_stable_gradient():
    pytest.importorskip("torch")
    pytest.importorskip("nnunetv2")
    logits = np.array([[[[[-30, 0, 0, 0], [0, 0, 1, 0]]]]], dtype=np.float32)
    labels = np.array([[[[[0], [2]]]]], dtype=np.int32)
    report = compare_head(logits, labels, batch_dice=False, jit=False)
    assert report["probability_floor"]["clipped_voxels"] == 1
    assert report["probability_ce"]["value_error"] < -7
    assert report["probability_ce"]["gradient"]["max_abs"] > 0.49
    assert report["logits_ce"]["gradient"]["max_abs"] < 1e-6
    assert report["candidate_compound"]["gradient"]["max_abs"] < 1e-6
