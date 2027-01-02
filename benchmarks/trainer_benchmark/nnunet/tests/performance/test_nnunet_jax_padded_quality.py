from copy import deepcopy

import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_padded_quality import (
    _ARMS,
    _COHORTS,
    _EPOCHS,
    _TRAIN_STEPS,
    _VAL_STEPS,
    _compare,
    _compare_cohort,
    _write_json,
)

pytestmark = pytest.mark.unit


def _reports(fold):
    case_ids = [f"case-{fold}-a", f"case-{fold}-b"]
    return {
        arm: {
            "arm": arm,
            "fit": {
                "fold": fold,
                "split": {"train": ["training"], "val": case_ids},
                "configuration": "3d_fullres",
                "batch_size": 2,
                "epochs": _EPOCHS,
                "train_steps": _TRAIN_STEPS,
                "val_steps": _VAL_STEPS,
                "seed": _COHORTS[fold],
                "effective_geometry": {"patch_size": [128] * 3, "spacing": [1] * 3},
                "initial_weights_sha256": "shared",
                "precision": "mixed_float16",
                "backend_version": "jax-version",
                "keras_version": "keras-version",
                "model_parameters": 100,
                "architecture_audit": {"matches_model_count": True},
                "padded_decoder_stages": [0] if arm == "padded" else [],
                "gpu": {"name": "T4", "total_bytes": 16},
                "optimizer_updates": _EPOCHS * _TRAIN_STEPS - (arm == "native_b"),
                "batch_digests": {
                    "train": [{"image": "same"}] * (_EPOCHS * _TRAIN_STEPS),
                    "validation": [{"image": "holdout"}] * (_EPOCHS * _VAL_STEPS),
                },
                "fit_seconds": 10,
            },
            "validation": {
                "source_provenance": "verified",
                "score_space": "logits",
                "tta": [],
                "window_policy": {"overlap": 0.5},
            },
            "scores": {
                case: {
                    "reference_sha256": case,
                    "metrics": {
                        "whole_tumor": {"Dice": dice, "IoU": 0.5},
                        "tumor_core": {"Dice": 0.7, "IoU": 0.5},
                        "enhancing_tumor": {"Dice": None, "IoU": None},
                    },
                }
                for case, dice in zip(case_ids, (0.5 + offset, 0.7 + offset))
            },
        }
        for arm, offset in zip(_ARMS, (0.0, 0.01, -0.02))
    }


def test_quality_comparison_pools_unique_holdouts_and_keeps_native_baseline(tmp_path):
    for fold in _COHORTS:
        for arm, report in _reports(fold).items():
            _write_json(tmp_path / f"fold{fold}_{arm}.json", report)

    report = _compare(tmp_path)
    assert report["unique_holdouts"] == 4
    assert not report["cohorts"][0]["same_optimizer_updates"]
    assert report["cohorts"][1]["case_quality"]["case-1-a"]["whole_tumor"]["dice"]["padded"] == 0.48
    assert report["pooled_quality"]["whole_tumor"]["delta"] == pytest.approx(
        {
            "native_b_minus_native_a": 0.01,
            "padded_minus_native_a": -0.02,
            "padded_minus_native_b": -0.03,
        }
    )
    assert report["pooled_quality"]["enhancing_tumor"]["delta"]["padded_minus_native_a"] is None


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("initial_weights_sha256", "different", "initial_weights_sha256"),
        ("padded_decoder_stages", [], "decoder path"),
        ("batch_digests", {"train": [{"image": "different"}]}, "consumed train batches"),
    ],
)
def test_quality_comparison_refuses_unmatched_controls(field, value, message):
    reports = deepcopy(_reports(0))
    reports["padded"]["fit"][field] = value
    with pytest.raises(ValueError, match=message):
        _compare_cohort(reports, 0, _COHORTS[0])
