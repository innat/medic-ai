import hashlib
import json
from pathlib import Path

import pytest

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline
from medicai.trainers.nnunet.utils.config import NetworkConfig, nnUNetPlan


@pytest.fixture
def selection_inputs(tmp_path):
    task = TaskSpec("binary", ["T1"], {"background": 0, "lesion": 1})
    cases = [
        CaseRecord(case_id, image=f"{case_id}_image.nii.gz", label=f"{case_id}_label.nii.gz")
        for case_id in ("a", "b", "c")
    ]
    DatasetManifest(task=task, cases=cases, name="SelectionTest").to_json(
        tmp_path / "manifest.json"
    )
    pipeline = nnUNetPipeline(tmp_path)
    plan = nnUNetPlan(
        dataset_name="SelectionTest",
        plan_2d=NetworkConfig(spatial_dims=2, patch_size=[8, 8]),
        plan_3d_fullres=NetworkConfig(spatial_dims=3, patch_size=[8, 8, 8]),
    )
    plan.to_json(pipeline.plan_path)
    config_root = pipeline.output_path / plan.dataset_name / plan.network_type
    references = {case.id: case.label for case in cases}

    def save_reports(configuration, scores, split=(("a", "b"), ("c",))):
        paths = []
        for fold, validation_ids in enumerate(split):
            checkpoint = config_root / configuration / f"fold_{fold}" / "final_model.weights.h5"
            path = checkpoint.parent / "validation" / "summary.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            summary = {
                "dataset": plan.dataset_name,
                "task": task.to_dict(),
                "fold": fold,
                "configuration": configuration,
                "checkpoint": str(checkpoint),
                "mirroring": False,
                "mirror_axes": [],
                "metric_per_case": [
                    {
                        "case_id": case_id,
                        "reference_file": references[case_id],
                        "reference_sha256": hashlib.sha256(case_id.encode()).hexdigest(),
                        "metrics": {
                            "lesion": {
                                "Dice": scores[case_id],
                                "IoU": scores[case_id] / (2 - scores[case_id]),
                            }
                        },
                    }
                    for case_id in validation_ids
                ],
                "foreground_mean": {"Dice": 0.01 if configuration == "2d" else 0.99},
            }
            path.write_text(json.dumps(summary), encoding="utf-8")
            paths.append(path)
        return paths

    return pipeline, config_root, save_reports


def test_selection_pools_cases_not_fold_means_and_does_not_change_pipeline(selection_inputs):
    pipeline, config_root, save_reports = selection_inputs
    save_reports("2d", {"a": 0.9, "b": 0.9, "c": 0.1})
    save_reports("3d_fullres", {"a": 0.5, "b": 0.5, "c": 0.7})
    pipeline.set_configuration("3d_fullres")
    original_plan = pipeline.plan_path.read_bytes()
    result = pipeline.select_best_configuration()

    assert result["selected_configuration"] == "2d"
    assert result["ranking"] == ["2d", "3d_fullres"]
    assert result["n_cases"] == 3
    assert result["configurations"]["2d"]["foreground_mean"]["Dice"] == pytest.approx(1.9 / 3)
    assert result["configurations"]["3d_fullres"]["foreground_mean"]["Dice"] == pytest.approx(
        1.7 / 3
    )
    assert pipeline.configuration == "3d_fullres"
    assert pipeline.plan_path.read_bytes() == original_plan
    assert json.loads((config_root / "configuration_selection.json").read_text()) == result


def test_selection_rejects_different_holdouts_even_with_identical_case_coverage(selection_inputs):
    pipeline, _, save_reports = selection_inputs
    scores = {"a": 0.75, "b": 0.75, "c": 0.75}
    save_reports("2d", scores)
    save_reports("3d_fullres", scores, split=(("a", "c"), ("b",)))
    with pytest.raises(ValueError, match="held-out fold assignments"):
        pipeline.select_best_configuration()


@pytest.mark.parametrize(
    "problem",
    ["missing", "duplicate", "reference", "mirroring", "score_space", "window_policy", "task"],
)
def test_selection_rejects_incomparable_reports(selection_inputs, problem):
    pipeline, config_root, save_reports = selection_inputs
    scores = {"a": 0.75, "b": 0.75, "c": 0.75}
    other_paths = save_reports("3d_fullres", scores)
    paths = save_reports("2d", scores)
    expected = "cover every manifest case exactly once"
    if problem == "missing":
        paths = paths[:1]
    else:
        summary = json.loads(paths[-1].read_text())
        record = summary["metric_per_case"][0]
        if problem == "duplicate":
            record["case_id"] = "a"
        elif problem == "reference":
            record["reference_sha256"] = "0" * 64
            expected = "different reference"
        elif problem == "mirroring":
            summary["mirroring"] = True
            expected = "same checkpoint kind and mirroring"
        elif problem == "score_space":
            summary["score_space"] = "logits"
            expected = "same score space"
        elif problem == "window_policy":
            summary["window_policy"] = "nnunet"
            expected = "sliding-window policy"
        else:
            summary["task"]["labels"] = {"background": 0, "other": 1}
            expected = "does not match the manifest task"
        paths[-1].write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match=expected):
        pipeline.select_best_configuration(reports={"2d": paths, "3d_fullres": other_paths})
    assert not (config_root / "configuration_selection.json").exists()


def test_selection_ties_follow_plan_order_with_explicit_report_paths(selection_inputs, tmp_path):
    pipeline, _, save_reports = selection_inputs
    scores = {"a": 0.75, "b": 0.75, "c": 0.75}
    reports = {name: save_reports(name, scores) for name in ("3d_fullres", "2d")}
    path = tmp_path / "custom.json"
    result = pipeline.select_best_configuration(reports=reports, output_path=path)
    assert result["ranking"] == ["2d", "3d_fullres"]
    assert json.loads(Path(path).read_text()) == result


def test_selection_rejects_different_recorded_source_images(selection_inputs):
    pipeline, _, save_reports = selection_inputs
    scores = {"a": 0.75, "b": 0.75, "c": 0.75}
    reports = {config: save_reports(config, scores) for config in ("2d", "3d_fullres")}
    for config, digit in (("2d", "a"), ("3d_fullres", "b")):
        path = reports[config][-1]
        report = json.loads(path.read_text(encoding="utf-8"))
        report["metric_per_case"][0]["image_sha256"] = [digit * 64]
        path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="different source images.*c"):
        pipeline.select_best_configuration(reports=reports)


def test_selection_can_recommend_the_only_planned_configuration(selection_inputs):
    pipeline, _, save_reports = selection_inputs
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    plan.plan_3d_fullres = None
    plan.to_json(pipeline.plan_path)
    save_reports("2d", {"a": 0.75, "b": 0.75, "c": 0.75})

    selection = pipeline.select_best_configuration(ensembles=True)

    assert selection["selected_configurations"] == ["2d"]
    assert selection["candidate_ranking"] == ["2d"]
    assert selection["ensembles"] == {}
