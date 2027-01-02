from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    GROUPS,
    as_gzip,
    cohort,
    fingerprint_snapshot,
    nifti_file,
    score_exports,
    stage_cases,
    verify_simpleitk_geometry,
)


def write_acdc_case(root, number, group, *, nested=False):
    patient = f"patient{number:03d}"
    folder = root / patient
    folder.mkdir(parents=True)
    (folder / "Info.cfg").write_text(f"ED: 1\nES: 7\nGroup: {group}\n", encoding="utf-8")
    affine = np.diag([1.25, 1.25, 8.0, 1.0])
    labels = np.resize(np.arange(4, dtype=np.uint8), (8, 10, 3))
    for frame, suffix in ((1, ".nii"), (7, ".nii.gz")):
        name = f"{patient}_frame{frame:02d}"
        image_path, label_path = folder / (name + suffix), folder / (name + "_gt" + suffix)
        if nested:
            image_path.mkdir()
            label_path.mkdir()
            image_path /= "renamed_image.nii"
            label_path /= "renamed_mask.nii.gz"
        nib.save(nib.Nifti1Image(labels.astype(np.float32), affine), image_path)
        nib.save(nib.Nifti1Image(labels, affine), label_path)


@pytest.mark.unit
def test_acdc_cohort_uses_only_training_and_keeps_ed_es_together(tmp_path):
    for i, group in enumerate(GROUPS):
        for offset in range(3):
            write_acdc_case(tmp_path / "training", i * 3 + offset + 1, group, nested=(offset == 1))
    write_acdc_case(tmp_path / "testing", 101, GROUPS[0])
    cases, folds = cohort(tmp_path)
    assert len(cases) == 30
    assert all(c["patient"] != "patient101" for c in cases.values())
    assert all(c["spacing_xyz_mm"] == [1.25, 1.25, 8.0] for c in cases.values())
    assert sum(c["image"].endswith("renamed_image.nii") for c in cases.values()) == 10
    for fold in folds:
        validate = [cases[key] for key in fold["val"]]
        groups = {c["patient"] for c in validate}
        assert len(groups) == 5
        assert {c["group"] for c in validate} == set(GROUPS)
        assert {c["patient"] for c in validate if c["phase"] == "ED"} == groups
        assert {c["patient"] for c in validate if c["phase"] == "ES"} == groups
        assert not groups.intersection(cases[key]["patient"] for key in fold["train"])
    assert cohort(tmp_path) == (cases, folds)


@pytest.mark.unit
def test_acdc_shared_score_checks_source_space_and_uses_original_ids(tmp_path):
    write_acdc_case(tmp_path / "training", 1, GROUPS[0])
    original = tmp_path / "training" / "patient001" / "patient001_frame01_gt.nii"
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    as_gzip(original, predictions / "case.nii.gz")
    report = score_exports(
        predictions, {"case": {"group": GROUPS[0], "phase": "ED", "label": str(original)}}, ["case"]
    )
    assert report["mean_by_class"] == {"RV": 1.0, "MYO": 1.0, "LV": 1.0}
    bad_affine = np.eye(4)
    nib.save(
        nib.Nifti1Image(np.zeros((8, 10, 3), dtype=np.uint8), bad_affine),
        predictions / "case.nii.gz",
    )
    with pytest.raises(AssertionError):
        score_exports(predictions, {"case": {"label": str(original)}}, ["case"])


@pytest.mark.unit
def test_acdc_nifti_named_directory_requires_one_unambiguous_file(tmp_path):
    (folder := tmp_path / "frame01.nii").mkdir()
    (folder / "README.txt").touch()
    with pytest.raises(ValueError, match="exactly one NIfTI"):
        nifti_file(tmp_path, "frame01")
    (folder / "0.nii").touch()
    assert nifti_file(tmp_path, "frame01") == folder / "0.nii"
    (folder / "1.nii.gz").touch()
    with pytest.raises(ValueError, match="exactly one NIfTI"):
        nifti_file(tmp_path, "frame01")


def write_conflicting_pair(tmp_path, *, mask_zoom=8.0, coded_qform=False):
    raw = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine[:3, 3] = [1, 2, 3]
    paths = {}
    for name, data, spacing, scale in (
        ("image", raw, 8.0, (0.125, -2)),
        ("label", (raw % 4).astype(np.uint8), mask_zoom, (1, 0)),
    ):
        image = nib.Nifti1Image(data, affine)
        image.header.set_zooms((1.25, 1.5, spacing))
        if coded_qform:
            image.set_qform(np.diag([-1.25, -1.5, spacing, 1.0]), code=2)
        image.header.set_slope_inter(*scale)
        paths[name] = str(tmp_path / f"{name}.nii")
        nib.save(image, paths[name])
    return {"case": paths}


@pytest.mark.unit
def test_acdc_staging_reconciles_unit_sform_without_changing_voxels(tmp_path):
    cases = write_conflicting_pair(tmp_path)
    original = {key: Path(path).read_bytes() for key, path in cases["case"].items()}
    staged = stage_cases(cases, tmp_path / "fixture")["case"]
    second = stage_cases(cases, tmp_path / "second")["case"]
    affine = np.diag([-1.25, -1.5, 8.0, 1.0])
    affine[:3, 3] = [1, 2, 3]
    for key, path in cases["case"].items():
        source, fixed = nib.load(path), nib.load(staged[key])
        np.testing.assert_array_equal(fixed.dataobj.get_unscaled(), source.dataobj.get_unscaled())
        np.testing.assert_array_equal(np.asarray(fixed.dataobj), np.asarray(source.dataobj))
        np.testing.assert_array_equal(fixed.get_qform(), affine)
        np.testing.assert_array_equal(fixed.get_sform(), affine)
        assert Path(path).read_bytes() == original[key]
        assert staged[f"{key}_sha256"] == second[f"{key}_sha256"]
    assert staged["reconciled"] == ["image", "label"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mask_zoom": 11.0}, "image/label geometry"),
        ({"coded_qform": True}, "qform and sform disagree"),
    ],
)
def test_acdc_staging_rejects_ambiguous_geometry(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        stage_cases(write_conflicting_pair(tmp_path, **kwargs), tmp_path / "fixture")


@pytest.mark.unit
def test_acdc_repaired_voxel_grid_agrees_in_both_readers(tmp_path):
    pytest.importorskip("SimpleITK")
    cases = write_conflicting_pair(tmp_path)
    with pytest.raises(ValueError, match="disagree on the staged grid"):
        verify_simpleitk_geometry(cases)
    verify_simpleitk_geometry(stage_cases(cases, tmp_path / "fixture"))


@pytest.mark.unit
def test_acdc_fingerprint_snapshot_aligns_case_ids_and_geometry():
    cases = {"b": {"shape_xyz": [4, 5, 6]}, "a": {"shape_xyz": [7, 8, 9]}}
    spacing = [[10, 1.2, 1.2], [12, 1.4, 1.4]]
    cropped = [[9, 6, 7], [6, 5, 4]]
    stats = {"mean": 3.25}
    medicai = {"spacings": spacing, "sizes": cropped, "intensity_stats": {"cineMRI": stats}}
    upstream = {
        "spacings": spacing,
        "shapes_after_crop": cropped,
        "foreground_intensity_properties_per_channel": {"0": stats},
    }
    left = fingerprint_snapshot("medicai", cases, medicai)
    right = fingerprint_snapshot("upstream", cases, upstream)
    left.pop("raw")
    right.pop("raw")
    assert left == right
    assert left["cases"]["a"]["cropped_shape_dhw"] == [9, 6, 7]
    assert left["cases"]["a"]["retained_fraction"] == pytest.approx(0.75)
    assert left["cases"]["b"]["retained_fraction"] == 1.0
