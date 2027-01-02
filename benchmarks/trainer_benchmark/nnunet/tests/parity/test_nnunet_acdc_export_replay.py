import nibabel as nib
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_export_replay import (
    LABELS,
    component_choices,
    partition_by_patient,
    replay_class_rules,
)
from medicai.trainers.nnunet import CaseRecord
from medicai.trainers.nnunet.inference.postprocessing import keep_largest


def test_cleanup_replay_keeps_acdc_ed_and_es_together():
    cases = {f"{p}_{f}": {"patient": p} for p in "abcd" for f in ("ED", "ES")}
    split = {"train": ["a_ED", "a_ES"], "val": [key for key in cases if not key.startswith("a")]}
    assert partition_by_patient(cases, split) == (
        ["b_ED", "b_ES"],
        ["c_ED", "c_ES", "d_ED", "d_ES"],
    )
    with pytest.raises(ValueError, match="disjoint"):
        partition_by_patient(cases, {**split, "train": ["b_ED"]})


def test_explicit_classwise_cleanup_changes_each_class_without_moving_grid(tmp_path):
    pytest.importorskip("nnunetv2")
    held_out = tmp_path / "held_out"
    held_out.mkdir()
    labels = np.zeros((16, 16, 8), dtype=np.uint8)
    for index in range(3):
        labels[1 + index * 4 : 4 + index * 4, 2:5, 2:4] = index + 1
        labels[15, 3 + index, 6] = index + 1
    raw = held_out / "case.nii.gz"
    nib.save(nib.Nifti1Image(labels, np.diag([1.0, 1.0, 5.0, 1.0])), raw)
    results = replay_class_rules(
        held_out,
        [CaseRecord("case", raw, raw)],
        {"image_reader_writer": "SimpleITKIO"},
        {"labels": LABELS, "file_ending": ".nii.gz"},
        tmp_path / "audit",
    )
    assert results["case"]["matches"]
    assert results["case"]["removed_voxels_by_class"] == {"RV": 1, "MYO": 1, "LV": 1}


@pytest.mark.parametrize("rank", [2, 3], ids=["2d", "3d"])
def test_largest_component_cleanup_retains_all_equal_largest_components(rank):
    mask = np.zeros((12,) * rank, dtype=np.uint8)
    plane = mask if rank == 2 else mask[..., 4]
    plane[1:3, 1] = plane[6:8, 7] = plane[10, 2] = 1
    plane[8, 2] = 2  # The RV cleanup must leave another class alone.
    expected = mask.copy()
    expected[(10, 2) if rank == 2 else (10, 2, 4)] = 0

    np.testing.assert_array_equal(keep_largest(mask, [1]), expected)
    audit = component_choices(mask == 1, expected == 1, keep_largest(mask, [1]) == 1)
    assert audit["largest_tie_count"] == 2
    assert audit["different_voxels"] == 0
    assert audit["previous_single_winner_different_voxels"] == 2
