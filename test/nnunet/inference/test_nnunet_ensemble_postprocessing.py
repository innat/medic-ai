import hashlib
import json

import nibabel as nib
import numpy as np
import pytest

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline
from medicai.trainers.nnunet.inference.evaluation import score_volume
from medicai.trainers.nnunet.utils.config import NetworkConfig, nnUNetPlan


@pytest.fixture
def ensemble_inputs(tmp_path):
    task = TaskSpec(["T1"], {"background": 0, "lesion": 1})
    affine = np.diag([-1.5, 2, 3, 1])
    truth = np.zeros((7, 7, 7), dtype=np.int16)
    truth[1:3, 1:3, 1:3] = 1
    cases = []
    for case_id in ("a", "b"):
        path = tmp_path / f"{case_id}_ref.nii.gz"
        nib.save(nib.Nifti1Image(truth, affine), path)
        cases.append(CaseRecord(case_id, path, path))
    manifest = DatasetManifest(task, cases, name="EnsembleTest")
    manifest.to_json(tmp_path / "manifest.json")
    pipeline = nnUNetPipeline(tmp_path)
    plan = nnUNetPlan(
        dataset_name=manifest.name, plan_2d=NetworkConfig(), plan_3d_fullres=NetworkConfig()
    )
    plan.to_json(pipeline.plan_path)
    root = pipeline.output_path / manifest.name / plan.network_type
    for model_index, configuration in enumerate(("2d", "3d_fullres")):
        for fold, case in enumerate(cases):
            folder = root / configuration / f"fold_{fold}" / "validation"
            folder.mkdir(parents=True)
            probability = np.zeros((*truth.shape, 1), dtype=np.float32)
            probability[1:3, 1:3, 1:3, 0] = 0.3
            probability[1 + model_index, 1:3, 1:3, 0] = 0.8
            probability[5, 5, 5, 0] = 0.9
            predicted = (probability[..., 0] > 0.5).astype(np.int16)
            probability_file = folder / f"{case.id}.npz"
            prediction_file = folder / f"{case.id}.nii.gz"
            np.savez(
                probability_file,
                probabilities=np.concatenate((1 - probability, probability), axis=-1),
                affine=affine,
                channel_names=["background", "lesion"],
            )
            nib.save(nib.Nifti1Image(predicted, affine), prediction_file)
            report = {
                "dataset": manifest.name,
                "configuration": configuration,
                "task": task.to_dict(),
                "fold": fold,
                "checkpoint": str(folder.parent / "final_model.weights.h5"),
                "tta": [],
                "metric_per_case": [
                    {
                        "case_id": case.id,
                        "reference_sha256": hashlib.sha256(
                            (tmp_path / f"{case.id}_ref.nii.gz").read_bytes()
                        ).hexdigest(),
                        "prediction_file": str(prediction_file),
                        "probabilities_file": str(probability_file),
                        "metrics": score_volume(truth, predicted, task),
                    }
                ],
            }
            (folder / "summary.json").write_text(json.dumps(report))
    return pipeline, root, affine, truth


def test_selects_oof_ensemble_then_fits_and_applies_component_rule(ensemble_inputs, tmp_path):
    pipeline, root, affine, truth = ensemble_inputs
    selection = pipeline.select_best_configuration(ensembles=True)
    assert selection["selected_configurations"] == ["2d", "3d_fullres"]
    assert selection["selected_configuration"] == "2d"  # Best standalone (tie).
    assert selection["candidate_ranking"][0] == "2d+3d_fullres"
    ensemble = selection["ensembles"]["2d+3d_fullres"]
    assert ensemble["foreground_mean"]["Dice"] == pytest.approx(16 / 17)

    recipe = pipeline.fit_postprocessing()
    assert recipe["rules"] == [{"target": None, "labels": [1]}]
    assert recipe["before"]["foreground_mean"]["Dice"] == pytest.approx(16 / 17)
    assert recipe["after"]["foreground_mean"]["Dice"] == 1.0
    raw_path = tmp_path / "deployment.nii.gz"
    inputs = [root / config / "fold_0" / "validation" / "a.npz" for config in ("2d", "3d_fullres")]
    pipeline.ensemble_predictions(inputs, raw_path)
    assert np.asarray(nib.load(raw_path).dataobj)[5, 5, 5] == 1
    cleaned_path = tmp_path / "cleaned.nii.gz"
    pipeline.apply_postprocessing(raw_path, cleaned_path)
    cleaned = nib.load(cleaned_path)
    np.testing.assert_allclose(cleaned.affine, affine)
    np.testing.assert_array_equal(np.asarray(cleaned.dataobj), truth)
    assert np.asarray(nib.load(raw_path).dataobj)[5, 5, 5] == 1


def test_rejects_cross_configuration_probabilities_with_wrong_geometry(ensemble_inputs):
    pipeline, root, affine, truth = ensemble_inputs
    path = root / "3d_fullres" / "fold_0" / "validation" / "a.npz"
    affine[0, 3] += 5
    np.savez(
        path,
        probabilities=np.stack((1 - truth, truth), axis=-1),
        affine=affine,
        channel_names=["background", "lesion"],
    )
    with pytest.raises(ValueError, match="geometry"):
        pipeline.select_best_configuration(ensembles=True)


def test_component_fit_keeps_true_disconnected_objects(ensemble_inputs):
    pipeline, root, _, _ = ensemble_inputs
    pipeline.select_best_configuration()
    for fold, case_id in enumerate(("a", "b")):
        folder = root / "2d" / f"fold_{fold}" / "validation"
        path = pipeline.input_path / f"{case_id}_ref.nii.gz"
        reference = nib.load(path)
        truth = np.array(reference.dataobj)
        truth[5, 5, 5] = 1
        nib.save(nib.Nifti1Image(truth, reference.affine), path)
        nib.save(nib.Nifti1Image(truth, reference.affine), folder / f"{case_id}.nii.gz")
        summary_path = folder / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["metric_per_case"][0]["reference_sha256"] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        summary_path.write_text(json.dumps(summary))
    recipe = pipeline.fit_postprocessing()
    assert recipe["rules"] == []
    assert recipe["after"]["foreground_mean"]["Dice"] == 1.0
