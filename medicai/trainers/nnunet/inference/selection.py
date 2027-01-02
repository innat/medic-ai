"""Rank configurations using complete and comparable out-of-fold reports."""

import json
import re
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

from medicai.trainers.nnunet.inference.ensembling import score_configuration_ensemble
from medicai.trainers.nnunet.inference.evaluation import foreground_targets, summarize_scores
from medicai.trainers.nnunet.inference.predictor import _LEGACY_WINDOW_POLICY, _NNUNET_WINDOW_POLICY
from medicai.trainers.nnunet.inference.tta import normalize_tta
from medicai.trainers.nnunet.metadata.manifest import DatasetManifest

_POLICY_MISMATCH = (
    "All reports must use the same checkpoint kind and TTA policy, "
    "and the same score space and sliding-window policy."
)


def read_case_scores(record: dict, targets: dict[str, list[int]], path: Path) -> dict:
    metrics = record.get("metrics")
    if not isinstance(metrics, dict) or metrics.keys() != targets.keys():
        raise ValueError(f"Foreground targets in {path} do not match the manifest task.")
    scores = {}
    for name in targets:
        values = metrics[name]
        if not isinstance(values, dict) or not {"Dice", "IoU"} <= values.keys():
            raise ValueError(f"Missing Dice or IoU for {name!r} in {path}.")
        scores[name] = {}
        for metric in ("Dice", "IoU"):
            value = values[metric]
            if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
                raise ValueError(f"Invalid {metric} for {name!r} in {path}: {value!r}.")
            scores[name][metric] = value
    return scores


def pool_fold_reports(
    configuration: str, paths: Sequence[Path], manifest: DatasetManifest
) -> tuple[dict, dict, dict, tuple[str, tuple[str, ...], str, str], dict]:
    if not paths:
        raise FileNotFoundError(f"No saved validation reports found for {configuration!r}.")
    task = manifest.task.to_dict()
    targets = foreground_targets(manifest.task)
    case_ids = {case.id for case in manifest.cases}
    scores, assignments, references, fold_reports = {}, {}, {}, {}
    records = {}
    policies = set()
    coverage_error = f"Reports for {configuration!r} must cover every manifest case exactly once."
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            report = json.load(stream)
        if not isinstance(report, dict) or report.get("configuration") != configuration:
            raise ValueError(f"Report {path} does not belong to {configuration!r}.")
        if report.get("dataset") != manifest.name:
            raise ValueError(f"Dataset recorded in {path} does not match the manifest dataset.")
        if report.get("task") != task or list(report["task"]["regions"]) != list(task["regions"]):
            raise ValueError(f"Task recorded in {path} does not match the manifest task.")
        fold = report.get("fold")
        if type(fold) is not int or fold < 0 or fold in fold_reports:
            raise ValueError(f"Invalid or duplicate fold in report {path}.")
        fold_reports[fold] = str(path)

        checkpoint = report.get("checkpoint")
        if (
            not isinstance(checkpoint, str)
            or not checkpoint
            or not isinstance(report.get("tta"), list)
        ):
            raise ValueError(
                f"Report {path} lacks checkpoint or TTA policy details; rerun evaluate()."
            )
        tta = normalize_tta(report["tta"])
        checkpoint_kind = checkpoint.replace("\\", "/").rsplit("/", 1)[-1]
        score_space = report.get("score_space", "probabilities")
        if score_space not in ("logits", "probabilities"):
            raise ValueError(f"Invalid inference score space in report {path}.")
        window_policy = report.get("window_policy", _LEGACY_WINDOW_POLICY)
        if window_policy not in (_LEGACY_WINDOW_POLICY, _NNUNET_WINDOW_POLICY):
            raise ValueError(f"Invalid sliding-window policy in report {path}.")
        policies.add((checkpoint_kind, tta, score_space, window_policy))
        cases = report.get("metric_per_case")
        if not isinstance(cases, list) or not cases:
            raise ValueError(coverage_error)
        for case in cases:
            case_id = case.get("case_id") if isinstance(case, dict) else None
            if not isinstance(case_id, str) or case_id not in case_ids or case_id in scores:
                raise ValueError(coverage_error)
            digest = case.get("reference_sha256")
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(
                    f"Report {path} lacks a valid reference checksum; rerun evaluate()."
                )
            scores[case_id] = read_case_scores(case, targets, path)
            assignments[case_id] = fold
            references[case_id] = (digest, case.get("array_geometry"))
            records[case_id] = case

    if scores.keys() != case_ids or len(fold_reports) < 2:
        raise ValueError(coverage_error + " At least two non-empty folds are required.")
    if len(policies) != 1:
        raise ValueError(_POLICY_MISMATCH)
    mean, foreground_mean = summarize_scores([scores[case_id] for case_id in sorted(case_ids)])
    if foreground_mean["Dice"] is None:
        raise ValueError(f"Configuration {configuration!r} has no defined foreground Dice.")
    ordered_folds = sorted(fold_reports)
    result = {
        "folds": ordered_folds,
        "reports": [fold_reports[fold] for fold in ordered_folds],
        "mean": mean,
        "foreground_mean": foreground_mean,
    }
    return result, assignments, references, policies.pop(), records


def select_configuration(
    manifest: DatasetManifest,
    reports: Mapping[str, Sequence[Path]],
    output_path: Path,
    *,
    ensembles: bool = False,
) -> dict:
    results = {}
    records_by_config = {}
    source_images = {}
    assignments = references = policy = None
    for configuration, paths in reports.items():
        result, candidate_assignments, candidate_references, candidate_policy, records = (
            pool_fold_reports(configuration, paths, manifest)
        )
        if assignments is None:
            assignments, references, policy = (
                candidate_assignments,
                candidate_references,
                candidate_policy,
            )
        else:
            if assignments != candidate_assignments:
                raise ValueError("Configurations must use the same held-out fold assignments.")
            if references != candidate_references:
                raise ValueError(
                    "Configurations evaluated different reference files or source geometry for the same cases."
                )
            if policy != candidate_policy:
                raise ValueError(_POLICY_MISMATCH)
        for case_id, case in records.items():
            images = case.get("image_sha256")
            if images is None:
                continue
            if (
                not isinstance(images, list)
                or not images
                or any(
                    not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                    for digest in images
                )
            ):
                raise ValueError(f"Invalid source image checksums for case {case_id!r}.")
            if source_images.setdefault(case_id, images) != images:
                raise ValueError(
                    f"Configurations evaluated different source images for case {case_id!r}."
                )
        results[configuration] = result
        records_by_config[configuration] = records
    ranking = sorted(results, key=lambda name: -results[name]["foreground_mean"]["Dice"])
    if output_path.resolve() in {path.resolve() for paths in reports.values() for path in paths}:
        raise ValueError("The selection output cannot overwrite a validation report.")
    ensemble_results = {}
    if ensembles:
        for first, second in combinations(results, 2):
            name = f"{first}+{second}"
            folder = output_path.parent / f"{output_path.stem}_ensembles" / name
            result = score_configuration_ensemble(
                manifest, [records_by_config[first], records_by_config[second]], folder
            )
            result["configurations"] = [first, second]
            ensemble_results[name] = result
    candidates = {**results, **ensemble_results}
    candidate_ranking = sorted(
        (
            name
            for name, result in candidates.items()
            if result["foreground_mean"]["Dice"] is not None
        ),
        key=lambda name: -candidates[name]["foreground_mean"]["Dice"],
    )
    winner = candidate_ranking[0]
    selection = {
        "dataset": manifest.name,
        "task": manifest.task.to_dict(),
        "selected_configuration": ranking[0],
        "selected_candidate": winner,
        "selected_configurations": candidates[winner].get("configurations", [winner]),
        "metric": "foreground_mean.Dice",
        "n_cases": len(assignments),
        "checkpoint_kind": policy[0],
        "tta": list(policy[1]),
        "score_space": policy[2],
        "window_policy": policy[3],
        "ranking": ranking,
        "candidate_ranking": candidate_ranking,
        "configurations": results,
        "ensembles": ensemble_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(selection, stream, indent=2, allow_nan=False)
    return selection
