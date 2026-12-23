import nibabel as nib
import numpy as np
import pytest

from benchmarks.nnunet_paired_brats import _compare, _find_cases, _folds, _score_case, _write_json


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
    assert expected["whole_tumor"] == {"Dice": 0.8, "IoU": 2 / 3}
    assert expected["tumor_core"] == {"Dice": 2 / 3, "IoU": 0.5}
    assert expected["enhancing_tumor"] == {"Dice": 0, "IoU": 0}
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
    for arm in result["arms"].values():
        assert arm["regional_mean"]["whole_tumor"] == {"Dice": 1, "IoU": 1}
        assert arm["regional_mean"]["enhancing_tumor"] == {"Dice": None, "IoU": None}
    _write_json(tmp_path / "medicai" / "fit.json", {**report, "batch_size": 3})
    with pytest.raises(ValueError, match="do not share batch_size"):
        _compare(tmp_path, cases, split)
