import json

import nibabel as nib
import numpy as np
import pytest

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline
from medicai.trainers.nnunet.preprocessing import hash_source_file


@pytest.mark.parametrize("task_type", ["binary", "multi_class", "region_based"])
def test_full_volume_metrics_mask_ignore_and_keep_false_positives(task_type):
    from medicai.trainers.nnunet.inference.evaluation import score_volume, summarize_scores

    labels = {"background": 0, "target": 1}
    if task_type != "binary":
        labels.update({"other": 2, "absent": 3})
    region_args = (
        {
            "regions": {"target": [1, 2], "other": [2], "absent": [3]},
            "regions_class_order": [1, 2, 3],
        }
        if task_type == "region_based"
        else {}
    )
    task = TaskSpec(task_type, ["T1"], labels, ignore_class_ids=[9], **region_args)
    ref = np.array([1, 1, 0, 9, 0]).reshape(1, 1, -1)
    pred = np.array([1, 0, 1, 1, 2 if task_type != "binary" else 0]).reshape(1, 1, -1)
    scores = score_volume(ref, pred, task)
    expected_fp = 2 if task_type == "region_based" else 1
    target = scores["target"]
    assert (target["TP"], target["FP"], target["FN"]) == (1, expected_fp, 1)
    assert target["Dice"] == pytest.approx(2 / (3 + expected_fp))
    assert target["IoU"] == pytest.approx(1 / (2 + expected_fp))
    if task_type != "binary":
        assert scores["other"]["Dice"] == 0
        assert scores["absent"]["Dice"] is None

    empty = score_volume(np.zeros_like(ref), np.zeros_like(pred), task)
    mean, foreground_mean = summarize_scores([scores, empty])
    assert mean["target"]["Dice"] == target["Dice"]
    assert foreground_mean["Dice"] == target["Dice"] / (1 if task_type == "binary" else 2)
    json.dumps({"mean": mean, "foreground_mean": foreground_mean}, allow_nan=False)


class _ConstantRegionModel:
    def __call__(self, x, training=False):
        assert not training
        # Class 2 wins the export. Its membership in 'whole' is used even
        # though the independently predicted 'whole' channel is below 0.5.
        return {"final": np.broadcast_to([0.3, 0.9], (*x.shape[:-1], 2)).astype(np.float32)}


@pytest.fixture
def evaluation_pipeline(tmp_path, monkeypatch):
    task = TaskSpec(
        "region_based",
        ["T1"],
        {"background": 0, "edema": 1, "core": 2},
        regions={"whole": [1, 2], "core": [2]},
        regions_class_order=[1, 2],
    )
    cases = []
    affine = np.diag([-1.5, 2.0, 3.0, 1.0])
    shape = (8, 9, 10)
    crop = (slice(1, 7), slice(2, 8), slice(3, 9))
    for case_id in ("training", "held_out"):
        image = np.zeros(shape, dtype=np.float32)
        labels = np.zeros(shape, dtype=np.int16)
        image[crop] = 8
        labels[crop] = 2
        image_path, label_path = (
            tmp_path / f"{case_id}_{key}.nii.gz" for key in ("image", "label")
        )
        nib.save(nib.Nifti1Image(image, affine), image_path)
        nib.save(nib.Nifti1Image(labels, affine), label_path)
        cases.append(CaseRecord(case_id, image_path, label_path))

    DatasetManifest(task=task, cases=cases).to_json(tmp_path / "manifest.json")
    pipeline = nnUNetPipeline(tmp_path)
    pipeline.analyze().raise_if_errors()
    pipeline.plan()
    pipeline.set_configuration("2d")
    checkpoint = tmp_path / "run" / "final_model.weights.h5"
    provenance = {
        "run_metadata": {
            "fold_train_cases": ["training"],
            "fold_validation_cases": ["held_out"],
            "inference_mirror_axes": [0, 1],
        }
    }
    loads = []

    def load_fold(fold, checkpoint_name):
        loads.append((fold, checkpoint_name))
        return _ConstantRegionModel(), checkpoint, provenance

    monkeypatch.setattr(pipeline, "_load_fold_model", load_fold, raising=False)
    return pipeline, cases, checkpoint.parent / "validation", provenance, loads


@pytest.mark.integration
def test_evaluate_exports_and_scores_only_checkpoint_validation_cases(evaluation_pipeline):
    pipeline, _, output, _, loads = evaluation_pipeline
    report = pipeline.evaluate(fold=1, save_probabilities=True)
    assert loads == [(1, "final")]
    assert report["configuration"] == "2d"
    assert report["source_provenance"] == "unverified"
    assert report["mirror_axes"] == [0, 1]
    assert report["tta"] == ["mirror"]
    assert report["tta_views_per_tile"] == 4
    assert report["foreground_mean"]["Dice"] == 1.0
    assert [record["case_id"] for record in report["metric_per_case"]] == ["held_out"]
    assert report["metric_per_case"][0]["metrics"]["whole"]["IoU"] == 1.0
    assert sorted(path.name for path in output.iterdir()) == [
        "held_out.nii.gz",
        "held_out.npz",
        "summary.json",
    ]
    assert json.loads((output / "summary.json").read_text()) == report


@pytest.mark.integration
def test_evaluate_can_disable_default_tta(evaluation_pipeline):
    pipeline, _, _, _, _ = evaluation_pipeline
    report = pipeline.evaluate(tta=[])
    assert report["tta"] == []
    assert report["mirror_axes"] == []
    assert report["tta_views_per_tile"] == 1


@pytest.mark.integration
def test_evaluate_reports_combined_tta_views(evaluation_pipeline):
    from medicai.trainers.nnunet.utils.config import nnUNetPlan

    pipeline, _, _, _, _ = evaluation_pipeline
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    plan.plan_2d.patch_size = [8, 8]
    plan.plan_2d.target_spacing = [2.0, 2.0]
    plan.to_json(pipeline.plan_path)

    report = pipeline.evaluate(tta=["rot90", "mirror"])
    assert report["tta"] == ["mirror", "rot90"]
    assert report["mirror_axes"] == [0, 1]
    assert report["tta_views_per_tile"] == 8


def test_evaluate_rejects_a_checkpoint_without_a_recorded_split(evaluation_pipeline):
    pipeline, _, output, provenance, _ = evaluation_pipeline
    provenance["run_metadata"].clear()
    with pytest.raises(ValueError, match="recorded fold split"):
        pipeline.evaluate()
    assert not output.exists()


def test_evaluate_rejects_a_mismatched_reference_affine(evaluation_pipeline):
    pipeline, cases, output, _, _ = evaluation_pipeline
    reference_path = cases[-1].label
    reference = nib.load(reference_path)
    affine = reference.affine.copy()
    affine[1, 3] += 10
    nib.save(nib.Nifti1Image(np.asarray(reference.dataobj), affine), reference_path)
    with pytest.raises(ValueError, match="reference.*affine"):
        pipeline.evaluate()
    assert not (output / "summary.json").exists()


@pytest.mark.parametrize("changed", ["image", "label", "spacing"])
def test_evaluate_rejects_changed_heldout_sources(evaluation_pipeline, changed):
    pipeline, cases, output, provenance, _ = evaluation_pipeline
    held_out = cases[-1]
    (image_path,) = held_out.image_paths
    provenance["run_metadata"]["validation_sources"] = {
        held_out.id: {
            "image_sha256": [hash_source_file(image_path)],
            "label_sha256": hash_source_file(held_out.label),
            "image_layout": None,
            "label_layout": None,
            "spacing": None,
        }
    }
    if changed == "spacing":
        manifest = json.loads(pipeline.manifest_file.read_text(encoding="utf-8"))
        manifest["cases"][-1]["spacing"] = [3.0, 2.0, 2.0]
        pipeline.manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    else:
        path = image_path if changed == "image" else held_out.label
        volume = nib.load(path)
        voxels = np.array(volume.dataobj)
        voxels[3, 4, 5] = 1
        nib.save(nib.Nifti1Image(voxels, volume.affine), path)

    with pytest.raises(ValueError, match=rf"held_out.*{changed}.*changed"):
        pipeline.evaluate(save_probabilities=True)
    assert not output.exists()
