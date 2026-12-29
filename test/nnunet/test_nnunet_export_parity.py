from contextlib import nullcontext
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_logit_precision import integer_grid_candidate
from benchmarks.trainer_benchmark.nnunet.nnunet_export_parity import compare_export
from medicai.trainers.nnunet.inference import predictor


@pytest.mark.integration
@pytest.mark.parametrize("candidate_grid", [False, True], ids=["production-grid", "integer-grid"])
@pytest.mark.parametrize(
    ("labels", "order", "task", "head_count", "depth_spacing"),
    [
        ({"background": 0, "foreground": 1}, None, "binary", 2, 2.0),
        ({"background": 0, "first": 1, "second": 2}, None, "multi_class", 3, 2.0),
        (
            {"background": 0, "whole": [1, 2, 4], "core": [2, 4], "enhancing": 4},
            [1, 2, 4],
            "region_based",
            3,
            2.0,
        ),
        ({"background": 0, "foreground": 1}, None, "binary", 2, 4.0),
    ],
    ids=["binary", "multiclass", "regions", "anisotropic-binary"],
)
def test_shared_logits_restore_a_permuted_cropped_grid(
    tmp_path, labels, order, task, head_count, depth_spacing, candidate_grid
):
    pytest.importorskip("nnunetv2")
    affine = np.diag([-1.0, 1.5, depth_spacing, 1.0])
    affine[:3, 3] = [5, -9, 11]
    reference = tmp_path / "case.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((11, 9, 7), dtype=np.uint8), affine), reference)
    properties = {
        "spacing": [depth_spacing, 1.5, 1.0],
        "shape_before_cropping": [11, 7, 9],
        "bbox_used_for_cropping": [[2, 9], [1, 6], [2, 7]],
        "shape_after_cropping_and_before_resampling": [7, 5, 5],
        "nibabel_stuff": {"original_affine": affine},
    }
    plans = {
        "image_reader_writer": "NibabelIO",
        "transpose_forward": [2, 0, 1],
        "transpose_backward": [1, 2, 0],
        "configurations": {
            "3d_fullres": {
                "architecture": {},
                "spacing": [2.0, 2.0, 2.5],
                "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
                "resampling_fn_probabilities_kwargs": {
                    "is_seg": False,
                    "order": 1,
                    "order_z": 0,
                    "force_separate_z": None,
                },
            }
        },
    }
    dataset = {"file_ending": ".nii.gz", "labels": labels, "regions_class_order": order}
    profile = np.arange(36, dtype=np.float32).reshape(4, 3, 3) / 36
    if head_count == 2:
        logits = np.stack([np.full_like(profile, 0.54137), 0.1 + profile])
    elif task == "region_based":
        logits = np.stack([0.6 + profile, 0.40381 - profile, profile - 0.78143])
    else:
        logits = np.stack([0.22 + 0.2 * profile, 0.12139 + profile, 1.02617 - profile])
    grid = (
        patch.object(predictor, "resize_spatial", integer_grid_candidate)
        if candidate_grid
        else nullcontext()
    )
    with grid:
        result = compare_export(
            logits, properties, reference, plans, dataset, "3d_fullres", tmp_path / "run"
        )
    assert result["task_type"] == task
    assert result["mask"]["different_voxels"] == 0
    assert result["matches"]
    assert {0, 1} <= set(
        np.unique(np.asanyarray(nib.load(tmp_path / "run/medicai.nii.gz").dataobj))
    )
