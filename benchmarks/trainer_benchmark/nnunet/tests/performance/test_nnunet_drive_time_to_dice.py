from copy import deepcopy

import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_drive_time_to_dice import (
    MATCHED_FIT_FIELDS,
    compare_time_to_dice,
)


def make_reports():
    config = dict.fromkeys(MATCHED_FIT_FIELDS)
    config.update(batch_size=12, fold_validation_cases=["a", "b"])
    first = {
        "arm": "single",
        "devices": ["gpu:0"],
        "result": "complete",
        "fit_configuration": config,
        "keras": "3.16.0",
        "resume": True,
        "warmup_epochs": 1,
        "cache_sha256": "fixture",
        "epochs": [{"batches": 8, "elapsed_s": 2.0} for _ in range(4)],
        "held_out_curve": [
            {
                "epoch": epoch,
                "fit_seconds": seconds,
                "updates": epoch * 8,
                "case_ids": ["a", "b"],
                "foreground_mean": {"Dice": score},
            }
            for epoch, seconds, score in ((2, 10, 0.68), (4, 14, 0.73))
        ],
    }
    second = deepcopy(first)
    second.update(arm="global", devices=["gpu:0", "gpu:1"])
    second["held_out_curve"][0].update(fit_seconds=8, foreground_mean={"Dice": 0.71})
    second["held_out_curve"][1].update(fit_seconds=11)
    return first, second


@pytest.mark.unit
def test_time_to_dice_uses_measured_checkpoints_and_keeps_misses():
    reached, missed = compare_time_to_dice(*make_reports(), targets=(0.7, 0.74))["targets"]
    assert reached["one_device"]["epoch"] == 4
    assert reached["two_devices"]["epoch"] == 2
    assert reached["fit_seconds_saved"] == 6
    assert reached["two_devices"]["warm_epoch_seconds"] == 2
    assert missed["one_device"] is None and missed["two_devices"] is None
    assert "fit_seconds_saved" not in missed


@pytest.mark.unit
def test_time_to_dice_rejects_different_held_out_cases():
    first, second = make_reports()
    second["held_out_curve"][0]["case_ids"] = ["a", "c"]
    with pytest.raises(ValueError, match="held-out cases"):
        compare_time_to_dice(first, second)


@pytest.mark.unit
def test_time_to_dice_accepts_reordered_validation_cases():
    first, second = make_reports()
    second["fit_configuration"]["fold_validation_cases"] = ["b", "a"]
    assert compare_time_to_dice(first, second)["case_ids"] == ["a", "b"]


@pytest.mark.unit
def test_time_to_dice_rejects_mismatched_validation_config():
    first, second = make_reports()
    second["fit_configuration"]["fold_validation_cases"] = ["b", "c"]
    with pytest.raises(ValueError, match="held-out cases"):
        compare_time_to_dice(first, second)


@pytest.mark.unit
def test_time_to_dice_rejects_different_global_batch():
    first, second = make_reports()
    second["fit_configuration"]["batch_size"] = 24
    with pytest.raises(ValueError, match="global-batch-12"):
        compare_time_to_dice(first, second)
