"""Fit and replay largest-component cleanup on out-of-fold hard maps."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from medicai.trainers.nnunet.data.metadata.manifest import DatasetManifest, TaskSpec
from medicai.trainers.nnunet.data.splits.cross_validation import normalize_case_id
from medicai.trainers.nnunet.ensembling import (
    _read_reference,
    _write_source_segmentation,
)
from medicai.trainers.nnunet.evaluation import _foreground_targets, _score_volume, _summarize_scores
from medicai.trainers.nnunet.inference import _NIFTI_EXTENSIONS
from medicai.trainers.nnunet.source_geometry import _ArrayGeometry, _same_geometry


def _keep_largest(segmentation: np.ndarray, labels: list[int]) -> np.ndarray:
    mask = np.isin(segmentation, labels)
    components, count = ndimage.label(mask, ndimage.generate_binary_structure(mask.ndim, mask.ndim))
    if count < 2:
        return segmentation
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    output = segmentation.copy()
    output[mask & (components != sizes.argmax())] = 0
    return output


def _apply_rules(segmentation: np.ndarray, rules: list[dict]) -> np.ndarray:
    for rule in rules:
        segmentation = _keep_largest(segmentation, rule["labels"])
    return segmentation


def _read_segmentation(path: Path, task: TaskSpec):
    if path.suffix.lower() == ".npy":
        source = None
        labels = np.load(path, allow_pickle=False)
        valid_rank = labels.ndim in (2, 3)
    elif path.name.lower().endswith(_NIFTI_EXTENSIONS):
        source = nib.load(str(path))
        labels = np.asanyarray(source.dataobj)
        valid_rank = labels.ndim == 3
    else:
        raise ValueError(f"Postprocessing expects a NIfTI or NumPy hard map in {path}.")
    if not valid_rank or not np.isin(np.unique(labels), list(task.labels.values())).all():
        raise ValueError(f"Expected a spatial hard map with task label IDs in {path}.")
    return source, labels


def _improves(previous: float | None, updated: float | None) -> bool:
    return updated is not None and (previous is None or updated > previous + 1e-12)


def _fit_component_rules(
    manifest: DatasetManifest, records: list[dict], output: Path, candidate: str
) -> dict:
    cases = {case.id: case for case in manifest.cases}
    records_by_id = {record["case_id"]: record for record in records}
    if len(records_by_id) != len(records) or records_by_id.keys() != cases.keys():
        raise ValueError(
            "Postprocessing requires exactly one held-out prediction per manifest case."
        )
    names = {normalize_case_id(case_id) for case_id in cases}
    if len(names) != len(cases):
        raise ValueError("Postprocessing case IDs must be unique after normalization.")

    source_paths = {
        Path(p).resolve() for case in manifest.cases for p in (*case.image_paths, case.label)
    }
    source_paths.update(Path(record["prediction_file"]).resolve() for record in records)
    label_layouts = {item.case_id: item.label_layout for item in manifest.items}

    def evaluate(rules, export=False):
        scores = []
        for case_id, case in sorted(cases.items()):
            record = records_by_id[case_id]
            labels, reference_geometry, _ = _read_reference(case, record, label_layouts[case_id])
            source, segmentation = _read_segmentation(
                Path(record["prediction_file"]), manifest.task
            )
            array_input = isinstance(reference_geometry, _ArrayGeometry)
            if source is None:
                matches = array_input and segmentation.shape == labels.shape
            else:
                matches = _same_geometry(
                    segmentation.shape, source.affine, labels.shape, reference_geometry
                )
            if not matches:
                raise ValueError(f"Postprocessing prediction geometry differs for {case_id!r}.")
            predicted = _apply_rules(segmentation, rules)
            scores.append(_score_volume(labels, predicted, manifest.task))
            if export:
                suffix = ".npy" if array_input else ".nii.gz"
                path = output / "predictions" / f"{normalize_case_id(case_id)}{suffix}"
                if path.resolve() in source_paths:
                    raise ValueError(
                        "Postprocessing cannot overwrite raw data or original predictions."
                    )
                _write_source_segmentation(
                    predicted,
                    reference_geometry,
                    path,
                    source.header if source is not None else None,
                )
        mean, foreground = _summarize_scores(scores)
        return {"mean": mean, "foreground_mean": foreground}

    targets = _foreground_targets(manifest.task)
    union = sorted({value for ids in targets.values() for value in ids})
    attempts = [(None, union)]
    if len(targets) > 1:
        attempts.extend(targets.items())
    baseline = best = evaluate([])
    rules = []
    for target, labels in attempts:
        trial_rules = [*rules, {"target": target, "labels": labels}]
        trial = evaluate(trial_rules)
        if target is None:
            accept = _improves(best["foreground_mean"]["Dice"], trial["foreground_mean"]["Dice"])
            for name, metrics in best["mean"].items():
                old, new = metrics["Dice"], trial["mean"][name]["Dice"]
                if old is not None and (new is None or new < old - 1e-12):
                    accept = False
        else:
            accept = _improves(best["mean"][target]["Dice"], trial["mean"][target]["Dice"])
        if accept:
            rules, best = trial_rules, trial

    evaluate(rules, export=True)
    recipe = {
        "dataset": manifest.name,
        "task": manifest.task.to_dict(),
        "selected_candidate": candidate,
        "rules": rules,
        "before": baseline,
        "after": best,
    }
    with (output / "postprocessing.json").open("w", encoding="utf-8") as stream:
        json.dump(recipe, stream, indent=2, allow_nan=False)
    return recipe


def _replay_recipe(
    input_path: Path, output_path: Path, manifest: DatasetManifest, recipe: dict
) -> Path:
    forbidden = {
        Path(path).resolve() for case in manifest.cases for path in (*case.image_paths, case.label)
    }
    if output_path.resolve() in {*forbidden, input_path.resolve()}:
        raise ValueError(
            "Postprocessing cannot overwrite its input prediction or raw manifest data."
        )
    if recipe.get("dataset") != manifest.name or recipe.get("task") != manifest.task.to_dict():
        raise ValueError("Postprocessing recipe does not match the manifest task and dataset.")
    targets = _foreground_targets(manifest.task)
    allowed = {None: sorted({value for ids in targets.values() for value in ids}), **targets}
    rules = recipe.get("rules")

    def valid_rule(rule):
        if not isinstance(rule, dict) or "target" not in rule:
            return False
        target = rule["target"]
        return (
            (target is None or isinstance(target, str))
            and target in allowed
            and rule.get("labels") == allowed[target]
        )

    if not isinstance(rules, list) or not all(valid_rule(rule) for rule in rules):
        raise ValueError("Invalid largest-component rules in the postprocessing recipe.")
    source, segmentation = _read_segmentation(input_path, manifest.task)
    _write_source_segmentation(
        _apply_rules(segmentation, rules),
        source.affine if source is not None else None,
        output_path,
        source.header if source is not None else None,
    )
    return output_path
