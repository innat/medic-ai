import keras
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_training_math import ATOL, compare_case


@pytest.mark.integration
@pytest.mark.skipif(keras.config.backend() != "torch", reason="Uses upstream PyTorch objectives.")
@pytest.mark.parametrize("task", ["binary", "multi_class", "region_based"])
@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("ignored", [False, True], ids=["annotated", "ignore"])
def test_fixed_training_math_matches_upstream(task, rank, ignored):
    pytest.importorskip("nnunetv2")
    report = compare_case(task, rank, ignored)
    assert report["max_head_loss_error_after_offset"] < ATOL
    assert report["max_logit_gradient_error"] < ATOL
    assert report["foreground_dice_error"] < ATOL
    assert report["max_active_sgd_update_error"] < ATOL
