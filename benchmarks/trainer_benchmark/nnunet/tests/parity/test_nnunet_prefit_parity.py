import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from benchmarks.trainer_benchmark.nnunet.common.nnunet_parity_inputs import stage_cohort
from benchmarks.trainer_benchmark.nnunet.planning import nnunet_prefit_parity
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_label_tie_replay import (
    exact_memberships,
    trace_disagreements,
)
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_prefit_parity import (
    compare_arrays,
    fingerprint_rows,
    first_difference,
    plan_comparison,
)
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_prefit_replay import label_disagreements

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("count", [10, 21, 20], ids=["too-few-patients", "unbalanced", "valid"])
def test_acdc_cli_checks_frame_count_before_staging(count, tmp_path, monkeypatch, capsys):
    path = str(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prefit", "acdc", "--root", path, "--work", path, "--output", path, "--cases", str(count)],
    )
    calls = []
    monkeypatch.setattr(
        nnunet_prefit_parity, "audit", lambda *args, **kwargs: calls.append((args, kwargs))
    )

    if count == 20:
        nnunet_prefit_parity.main()
        assert calls == [
            (("acdc", tmp_path, tmp_path, tmp_path, 20, 2), {"isolate_preprocessing": False})
        ]
    else:
        with pytest.raises(SystemExit) as exc:
            nnunet_prefit_parity.main()
        assert exc.value.code == 2
        assert "at least 20 frames" in capsys.readouterr().err
        assert calls == []


def test_prefit_fingerprint_aligns_case_ids_and_removes_dummy_depth():
    med = SimpleNamespace(spacings=[[1, 1], [1, 2]], sizes=[[10, 11], [12, 13]])
    upstream = {
        "spacings": [[999, 1, 2], [999, 1, 1]],
        "shapes_after_crop": [[1, 12, 13], [1, 10, 11]],
    }
    rows = fingerprint_rows(med, upstream, ["a", "b"], ["b", "a"], True)
    assert all(row["crop_shape_match"] and row["spacing_match"] for row in rows.values())


def test_prefit_comparison_only_cleans_synthetic_padding():
    image = np.zeros((2, 2, 1), np.float32)
    labels = np.array([[-1, 0], [1, 2]])
    cleaned = np.array([[0, 0], [1, 2]])
    report = compare_arrays(image, labels, image, cleaned)
    assert not report["labels_exact"] and report["labels_exact_after_padding_cleanup"]
    cleaned[1, 1] = 0
    assert not compare_arrays(image, labels, image, cleaned)["labels_exact_after_padding_cleanup"]


def test_label_replay_counts_changed_ids_without_mutating_cache():
    left = np.array([[-1, 2, 1, 1]])
    right = np.array([[0, 0, 2, 2]])
    report = label_disagreements(left, right)

    assert report["class_changes"] == {"1->2": 2, "2->0": 1}
    assert report["changed_voxels"] == 3
    assert left[0, 0] == -1


def test_label_replay_bounds_coordinates_but_counts_all_changes():
    left = np.array([[0, 1], [-1, 2]])
    right = np.array([[1, 0], [0, 1]])
    report = label_disagreements(left, right, coordinate_limit=2)
    assert report["changed_voxels"] == 3
    assert report["coordinates"] == [[0, 0], [0, 1]]


def test_tie_replay_keeps_padding_and_ignore_as_separate_memberships():
    cropped = np.array([[-1, 0], [1, 2]])
    result = exact_memberships(cropped, (1, 1), (0, 0))
    assert result["source_position"] == ["1/2", "1/2"]
    assert result["exact_scores"] == {-1: "1/4", 0: "1/4", 1: "1/4", 2: "1/4"}
    assert result["exact_nearest"] == result["exact_choice"] == 2


def test_tie_replay_does_not_explain_a_mismatch_its_scores_cannot_reproduce():
    pytest.importorskip("skimage")
    cropped = np.array([[0, 1], [0, 1]])
    report = trace_disagreements(cropped, np.array([[1]]), np.array([[0]]))
    row = report["trace"][0]
    assert row["upstream_scores"] == {0: 0.5, 1: 0.5}
    assert row["upstream_choice"] == 1
    assert report["causes"] == {"unresolved": 1}


def test_prefit_plan_compares_values_not_container_types():
    config = SimpleNamespace(
        target_spacing=(1.0, 1.0),
        patch_size=(16, 16),
        batch_size=2,
        pool_op_kernel_sizes=[(2, 2)],
        conv_kernel_sizes=[(3, 3), (3, 3)],
    )
    med = SimpleNamespace(
        transpose_forward=(0, 1),
        configurations={"2d": config},
        normalization_schemes=["z_score"],
    )
    other = {
        "spacing": (1.0, 1.0),
        "patch_size": (16, 16),
        "batch_size": 2,
        "architecture": {
            "arch_kwargs": {"strides": ((1, 1), (2, 2)), "kernel_sizes": ((3, 3), (3, 3))}
        },
        "use_mask_for_norm": (False,),
        "normalization_schemes": ["ZScoreNormalization"],
    }
    up = {"transpose_forward": (0, 1, 2), "configurations": {"2d": other}}

    def difference():
        return first_difference({"plan": plan_comparison(med, up, True, {"MR": False})})

    assert difference() is None
    other["patch_size"] = (16, 18)
    assert difference() == "plan.2d.patch"


def test_busi_uses_known_mask_union_and_grayscale_reader(tmp_path):
    root = tmp_path / "raw" / "Dataset_BUSI_with_GT"
    for group in ("benign", "malignant", "normal"):
        folder = root / group
        folder.mkdir(parents=True)
        Image.fromarray(np.full((8, 6), 80, np.uint8)).save(folder / "case.png")
        mask = np.zeros((8, 6), np.uint8)
        if group != "normal":
            mask[0, 0] = 255
        Image.fromarray(mask).save(folder / "case_mask.png")
        mask[0, 0], mask[-1, -1] = 0, 255 if group != "normal" else 0
        Image.fromarray(mask).save(folder / "case_mask_1.png")
    manifest, upstream, details = stage_cohort("busi", root.parent, tmp_path / "staged", 3)
    assert manifest.spatial_dims == 2 and details["mask_union"]
    assert upstream["overwrite_image_reader_writer"] == "NaturalImage2DIO"
    for case in manifest.cases:
        mask = np.load(case.label)
        np.testing.assert_array_equal(mask, Image.open(upstream["dataset"][case.id]["label"]))
        assert mask.sum() == (0 if "normal" in case.id else 2)

    selected, _, details = stage_cohort(
        "busi", root.parent, tmp_path / "multi", 1, busi_multi_mask=True
    )
    (case,) = selected.cases
    assert details["mask_counts"] == {case.id: 2}
    assert np.load(case.label).sum() == 2


def test_vesuvius_stages_ignore_ids_without_remapping(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    root = tmp_path / "raw"
    (root / "train_images").mkdir(parents=True)
    (root / "train_labels").mkdir()
    labels = np.array([[[0, 1, 2]]], dtype=np.uint8)
    for key in ("tile_0", "tile_1"):
        np.save(root / "train_images" / f"{key}.npy", np.ones(labels.shape, np.uint8))
        np.save(root / "train_labels" / f"{key}.npy", labels)
    manifest, upstream, details = stage_cohort("vesuvius", root, tmp_path / "staged", 2)
    assert manifest.task.ignore_class_ids == [2] and details["unit_spacing_assumed"]
    assert upstream["labels"]["ignore"] == 2
    np.testing.assert_array_equal(tifffile.imread(upstream["dataset"]["tile_0"]["label"]), labels)
