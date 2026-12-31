import nibabel as nib
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_paired_heart import (
    DATASET,
    score_holdout,
    write_report,
)


def test_heart_holdout_uses_source_geometry_and_scores_only_validation(tmp_path):
    labels = tmp_path / "upstream/raw" / DATASET / "labelsTr"
    labels.mkdir(parents=True)
    split = tmp_path / "upstream/cache" / DATASET / "splits_final.json"
    write_report(split, [{"train": ["case_0001"], "val": ["case_0002"]}])
    prediction = tmp_path / "predictions"
    prediction.mkdir()
    name = "case_0002.nii.gz"
    mask = np.zeros((8, 10, 12), dtype=np.uint8)
    mask[2:6, 3:5, 4:8] = 1
    affine = np.diag([1.3, 1.4, 2.2, 1])
    nib.save(nib.Nifti1Image(mask, affine), labels / name)
    nib.save(nib.Nifti1Image(mask, affine), prediction / name)
    assert score_holdout(tmp_path, prediction) == {"per_case": {"case_0002": 1.0}, "mean": 1.0}

    affine[0, 3] = 1
    nib.save(nib.Nifti1Image(mask, affine), prediction / name)
    with pytest.raises(AssertionError):
        score_holdout(tmp_path, prediction)
