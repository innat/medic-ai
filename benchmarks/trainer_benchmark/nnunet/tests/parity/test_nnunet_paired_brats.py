import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.workflows import nnunet_paired_brats as paired
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _audit_plain_unet,
    _compare,
    _effective_patch,
    _find_cases,
    _FitTimings,
    _folds,
    _score_case,
    _summarize_study,
    _write_json,
)


def _volume(path, labels, affine=None):
    data = np.asarray(labels, dtype=np.uint8).reshape(1, 1, -1)
    nib.save(nib.Nifti1Image(data, np.eye(4) if affine is None else affine), path)
    return path


def test_paired_fold_uses_three_holdouts_and_partitions_all_cases():
    cases = [f"case-{i:02d}" for i in range(1, 13)]
    folds = _folds(cases)
    assert folds[0]["val"] == ["case-01", "case-05", "case-09"]
    assert sorted(case for split in folds for case in split["val"]) == cases
    for split in folds:
        assert not set(split["train"]) & set(split["val"])
        assert sorted(split["train"] + split["val"]) == cases


@pytest.mark.parametrize("override_buffer", [None, 16], ids=["default-buffer", "bounded-buffer"])
def test_training_grain_options_preserve_validation(override_buffer):
    grain = pytest.importorskip("grain.python")
    report = {}
    calls = []

    def build(dataset, **kwargs):
        calls.append(kwargs)
        return dataset

    wrapped = paired._with_training_grain_options(
        build, num_threads=2, prefetch_buffer_size=override_buffer, report=report
    )
    train = SimpleNamespace(augment=True)
    validation = SimpleNamespace(augment=False)
    assert wrapped(train, num_threads=4, seed=19) is train
    assert wrapped(validation, num_threads=4, seed=19) is validation
    train_options = {"num_threads": 2, "seed": 19}
    if override_buffer is not None:
        train_options["prefetch_buffer_size"] = override_buffer
    assert calls == [train_options, {"num_threads": 4, "seed": 19}]
    default_buffer = grain.ReadOptions(num_threads=4).prefetch_buffer_size
    assert report["grain_read_options"] == {
        "train": {"num_threads": 2, "prefetch_buffer_size": override_buffer or default_buffer},
        "validation": {"num_threads": 4, "prefetch_buffer_size": default_buffer},
    }


def test_paired_dataset_finds_both_nifti_extensions(tmp_path):
    root = tmp_path / "nested" / "training"
    for index in range(1, 5):
        case = f"BraTS20_Training_{index:03d}"
        folder = root / case
        folder.mkdir(parents=True)
        for modality in ("t1", "t1ce", "t2", "flair", "seg"):
            extension = ".nii.gz" if modality == "seg" else ".nii"
            (folder / f"{case}_{modality}{extension}").touch()
    cases = _find_cases(tmp_path, 4)
    case = cases["BraTS20_Training_001"]
    assert len(cases) == 4 and len(case["image"]) == 4
    assert case["image"][1].endswith("_t1ce.nii")
    assert case["label"].endswith("_seg.nii.gz")


def test_paired_scorer_handles_brats_label_mapping_and_spatial_geometry(tmp_path):
    truth = _volume(tmp_path / "reference.nii.gz", [0, 1, 2, 4, 0])
    upstream = _volume(tmp_path / "upstream.nii.gz", [0, 2, 1, 0, 0])
    medicai = _volume(tmp_path / "medicai.nii.gz", [0, 1, 2, 0, 0])
    expected = _score_case(str(truth), medicai, upstream=False)
    assert _score_case(str(truth), upstream, upstream=True) == expected
    assert expected["whole_tumor"] == {
        "Dice": 0.8,
        "IoU": 2 / 3,
        "reference_voxels": 3,
        "predicted_voxels": 2,
        "intersection_voxels": 2,
    }
    assert expected["tumor_core"]["Dice"] == 2 / 3
    assert expected["tumor_core"]["IoU"] == 0.5
    assert expected["enhancing_tumor"]["Dice"] == 0
    assert expected["enhancing_tumor"]["predicted_voxels"] == 0
    _volume(upstream, [0, 2, 1, 0, 0], np.diag([2, 1, 1, 1]))
    with pytest.raises(ValueError, match="geometry differs"):
        _score_case(str(truth), upstream, upstream=True)


def test_paired_comparison_detects_unmatched_budget_and_reports_skipped_updates(tmp_path):
    split = {"train": ["train"], "val": ["held"]}
    report = {
        "split": split,
        "fold": 0,
        "configuration": "3d_fullres",
        "batch_size": 2,
        "epochs": 2,
        "train_steps": 2,
        "val_steps": 1,
        "seed": 19,
        "precision": "mixed_float16",
        "mirroring": False,
        "gpu": {"name": "Tesla T4", "total_bytes": 16 * 2**30},
    }
    cases = {"held": {"label": str(_volume(tmp_path / "reference.nii.gz", [0, 1, 2]))}}
    for name, values, updates in (("upstream", [0, 2, 1], 3), ("medicai", [0, 1, 2], 4)):
        out = tmp_path / name / "predictions"
        out.mkdir(parents=True)
        _volume(out / "held.nii.gz", values)
        _write_json(out.parent / "fit.json", {**report, "optimizer_updates": updates})
    result = _compare(tmp_path, cases, split)
    assert not result["same_optimizer_updates"]
    assert result["same_effective_geometry"] is None
    for arm in result["arms"].values():
        assert arm["regional_mean"]["whole_tumor"] == {"Dice": 1, "IoU": 1}
        assert arm["regional_mean"]["enhancing_tumor"] == {"Dice": None, "IoU": None}
    with pytest.raises(ValueError, match="designated holdout"):
        _compare(tmp_path, cases, split, fold=1)
    _write_json(tmp_path / "medicai" / "fit.json", {**report, "batch_size": 3})
    with pytest.raises(ValueError, match="do not share batch_size"):
        _compare(tmp_path, cases, split)


def test_study_aggregates_unique_cases_not_fold_means_and_keeps_undefined_deltas():
    def case(score):
        counts = {
            "reference_voxels": 4,
            "predicted_voxels": 4,
            "intersection_voxels": int(4 * score),
        }
        return {
            "whole_tumor": {"Dice": score, "IoU": score, **counts},
            "tumor_core": {"Dice": score, "IoU": score, **counts},
            "enhancing_tumor": {"Dice": None, "IoU": None, **dict.fromkeys(counts, 0)},
        }

    first = {
        "same_optimizer_updates": True,
        "arms": {
            "upstream": {"source_scores": {"a": case(1)}},
            "medicai": {"source_scores": {"a": case(0.5)}},
        },
    }
    second = {
        "same_optimizer_updates": False,
        "arms": {
            "upstream": {"source_scores": {"b": case(0), "c": case(0)}},
            "medicai": {"source_scores": {"b": case(0), "c": case(0)}},
        },
    }
    summary = _summarize_study({"0": first, "1": second})
    assert summary["case_ids"] == ["a", "b", "c"]
    assert summary["arms"]["upstream"]["foreground_mean"]["Dice"] == pytest.approx(1 / 3)
    assert summary["medicai_minus_upstream_dice_by_case"]["a"]["tumor_core"] == -0.5
    assert summary["medicai_minus_upstream_dice_by_case"]["a"]["enhancing_tumor"] is None
    assert summary["arms"]["medicai"]["pooled_region_counts"]["tumor_core"] == {
        "reference_voxels": 12,
        "predicted_voxels": 12,
        "intersection_voxels": 2,
        "false_positive_voxels": 10,
        "false_negative_voxels": 10,
        "precision": pytest.approx(1 / 6),
        "recall": pytest.approx(1 / 6),
    }
    assert summary["arms"]["medicai"]["pooled_region_counts"]["enhancing_tumor"]["recall"] is None
    assert summary["paired_regional_dice"]["tumor_core"] == {
        "comparable_cases": 3,
        "medicai_higher": 0,
        "medicai_lower": 1,
        "tied": 2,
        "median_dice_delta": 0,
    }
    assert summary["paired_regional_dice"]["enhancing_tumor"]["median_dice_delta"] is None
    assert not summary["same_optimizer_updates_on_all_folds"]
    with pytest.raises(ValueError, match="disjoint"):
        _summarize_study({"0": first, "1": first})


def test_study_routes_both_implementations_to_each_fold(tmp_path, monkeypatch):
    args = SimpleNamespace(
        output=tmp_path / "results" / "paired.json",
        study_folds=[0, 1],
        dataset_root=tmp_path / "source",
        cases=12,
        epochs=6,
        train_steps=32,
        val_steps=4,
        batch_size=2,
        seed=19,
        patch_size=[128, 128, 128],
    )
    root = tmp_path / "work"
    calls = []

    def run(command, *, env, stdout, stderr, check):
        name = command[3]
        fold = command[command.index("--fold") + 1]
        assert command[command.index("--work-dir") + 1] == str(root / f"fold_{fold}")
        assert command[command.index("--epochs") + 1] == "6"
        if name == "medicai":
            assert env["JAX_COMPILATION_CACHE_DIR"] == str(root / "jax-cache")
        calls.append((fold, name))

    def compare(work, cases, split, *, fold):
        assert work.name == f"fold_{fold}"
        scores = {
            case: {
                region: {
                    "Dice": 1,
                    "IoU": 1,
                    "reference_voxels": 1,
                    "predicted_voxels": 1,
                    "intersection_voxels": 1,
                }
                for region in paired._REGIONS
            }
            for case in split["val"]
        }
        arm = {"source_scores": scores, "architecture_audit": {"matches_model_count": True}}
        return {"arms": {"upstream": arm, "medicai": arm}, "same_optimizer_updates": True}

    monkeypatch.setattr(paired.subprocess, "run", run)
    monkeypatch.setattr(paired, "_compare", compare)
    paired._run_study(args, root, {}, [{"val": ["a"]}, {"val": ["b"]}])
    assert calls == [("0", "upstream"), ("0", "medicai"), ("1", "upstream"), ("1", "medicai")]
    report = json.loads(args.output.read_text())
    assert report["summary"]["case_ids"] == ["a", "b"]
    assert report["settings"]["holdout_count"] == 2
    assert report["settings"]["scheduled_updates_per_fit"] == 192


def test_matched_geometry_checks_planned_strides():
    native = [128, 160, 112]
    strides = [(1, 1, 1), (2, 2, 2), (2, 2, 1)]
    assert _effective_patch(native, strides, None) == native
    assert _effective_patch(native, strides, [128, 128, 128]) == [128, 128, 128]
    with pytest.raises(ValueError, match="not divisible by planned strides"):
        _effective_patch(native, strides, [127, 128, 128])


def test_v77_parameter_gap_is_accounted_for_by_upsampling_and_affine_parameters():
    features = [32, 64, 128, 256, 320, 320]
    kernels = [[3, 3, 3]] * 6
    strides = [[1, 1, 1], *([[2, 2, 2]] * 5)]
    medicai = _audit_plain_unet(
        features, kernels, strides, 4, 3, conv_bias=False, affine_norm=False
    )
    upstream = _audit_plain_unet(
        features, kernels, [*strides[:-1], [2, 2, 1]], 4, 3, conv_bias=True, affine_norm=True
    )
    assert medicai["accounted_parameters"] == 31_187_471
    assert upstream["accounted_parameters"] == 30_789_391
    groups = upstream["parameter_groups"]
    assert (
        groups["upsampling_kernels"] + 409_600 == medicai["parameter_groups"]["upsampling_kernels"]
    )
    assert groups["normalized_conv_biases"] + groups["instance_norm_affine_parameters"] == 11_520


def test_paired_comparison_requires_effective_geometry_when_requested(tmp_path):
    split = {"train": ["train"], "val": ["held"]}
    report = {
        "split": split,
        "fold": 0,
        "configuration": "3d_fullres",
        "batch_size": 2,
        "epochs": 2,
        "train_steps": 2,
        "val_steps": 1,
        "seed": 19,
        "optimizer_updates": 4,
        "precision": "mixed_float16",
        "mirroring": False,
        "requested_patch_size": [128] * 3,
        "gpu": {"name": "Tesla T4", "total_bytes": 16 * 2**30},
    }
    for arm, spacing in (("upstream", [1, 1, 1]), ("medicai", [1.25, 1, 1])):
        _write_json(
            tmp_path / arm / "fit.json",
            {**report, "effective_geometry": {"patch_size": [128] * 3, "spacing": spacing}},
        )
    with pytest.raises(ValueError, match="same effective patch and spacing"):
        _compare(tmp_path, {}, split)


def test_fit_timing_keeps_cold_batch_separate_and_ignores_validation_between_epochs():
    now = 0
    timers = _FitTimings(clock=lambda: now)
    timers.start("before_first_epoch")
    now = 10
    timers.train_epoch_start()
    now = 20
    timers.next_batch("training_batch_interval")
    now = 22
    timers.next_batch("training_batch_interval")
    timers.validation_start()
    now = 34
    timers.next_batch("validation_batch_interval")
    timers.stop("validation_epoch")
    now = 50
    timers.train_epoch_start()
    now = 53
    timers.next_batch("training_batch_interval")

    report = timers.summary()
    assert report["before_first_epoch"]["first_seconds"] == 10
    assert report["training_batch_interval"] == {
        "count": 3,
        "total_seconds": 15,
        "first_seconds": 10,
        "median_after_first_seconds": 2.5,
    }
    assert report["validation_epoch"]["total_seconds"] == 12
    assert report["training_epoch_batches"] == [
        {"count": 2, "total_seconds": 12, "median_seconds": 6},
        {"count": 1, "total_seconds": 3, "median_seconds": 3},
    ]
