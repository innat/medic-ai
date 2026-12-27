"""Compare upstream and MedicAI cleanup on the same frozen NIfTI masks."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from shutil import copy2

import nibabel as nib
import numpy as np


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _files(directory: Path, ending: str) -> dict[str, Path]:
    paths = {p.name: p.resolve() for p in sorted(directory.glob(f"*{ending}")) if p.is_file()}
    if not paths:
        raise ValueError(f"No {ending} masks in {directory}.")
    return paths


def _compare_mask(expected: Path, upstream: Path, medicai: Path) -> dict:
    source, reference, candidate = (nib.load(path) for path in (expected, upstream, medicai))
    same_shape = source.shape == reference.shape == candidate.shape
    same_affine = all(
        np.allclose(source.affine, output.affine, atol=1e-5, rtol=0)
        for output in (reference, candidate)
    )
    different_voxels = None
    if same_shape:
        different_voxels = int(
            np.count_nonzero(np.asanyarray(reference.dataobj) != np.asanyarray(candidate.dataobj))
        )
    return {
        "same_source_shape": same_shape,
        "same_source_affine": same_affine,
        "different_voxels": different_voxels,
        "matches": same_shape and same_affine and different_voxels == 0,
    }


def _canonical_rule(selection: int | list | tuple) -> list[int]:
    if isinstance(selection, (list, tuple)):
        return sorted({label for item in selection for label in _canonical_rule(item)})
    return [int(selection)]


def _task_from_upstream(dataset: dict, label_manager):
    from medicai.trainers.nnunet import TaskSpec

    tags = {int(value): name for name, value in dataset["labels"].items() if isinstance(value, int)}
    labels = {
        tags.get(int(value), f"label_{value}"): int(value) for value in label_manager.all_labels
    }
    regions = {}
    if label_manager.has_regions:
        regions = {
            name: _canonical_rule(ids)
            for name, ids in dataset["labels"].items()
            if name not in {"background", "ignore"}
        }
    return TaskSpec(
        (
            "region_based"
            if regions
            else "binary" if list(labels.values()) == [0, 1] else "multi_class"
        ),
        ["segmentation"],
        labels,
        regions=regions,
        regions_class_order=dataset.get("regions_class_order") if regions else None,
        ignore_class_ids=[label_manager.ignore_label] if label_manager.has_ignore_label else [],
    )


def _same_scores(reference: dict, candidate: dict) -> bool:
    def equal(left, right):
        left = np.nan if left is None else left
        right = np.nan if right is None else right
        return bool(np.isclose(left, right, atol=1e-12, rtol=0, equal_nan=True))

    return reference.keys() == candidate.keys() and all(
        equal(reference[target][metric], candidate[target][metric])
        for target in reference
        for metric in ("Dice", "IoU")
    )


def _overlap_scores(scores: dict) -> dict:
    return {
        target: {
            metric: None if value is None or not np.isfinite(value) else float(value)
            for metric, value in metrics.items()
            if metric in {"Dice", "IoU"}
        }
        for target, metrics in scores.items()
    }


def compare_postprocessing(
    predictions: Path,
    references: Path,
    held_out: Path,
    dataset: dict,
    plans: dict,
    output: Path,
    *,
    num_processes: int = 1,
) -> dict:
    """Fit both recipes independently, then apply both to disjoint held-out masks."""
    from nnunetv2.evaluation.evaluate_predictions import label_or_region_to_key
    from nnunetv2.postprocessing.remove_connected_components import (
        apply_postprocessing_to_folder,
        determine_postprocessing,
        remove_all_but_largest_component_from_segmentation,
    )
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    from medicai.trainers.nnunet import CaseRecord, DatasetManifest
    from medicai.trainers.nnunet.inference.postprocessing import fit_component_rules, replay_recipe
    from medicai.trainers.nnunet.preprocessing import hash_source_file
    from medicai.trainers.nnunet.splits import normalize_case_id

    ending = dataset["file_ending"]
    if ending not in {".nii", ".nii.gz"}:
        raise ValueError("This parity benchmark requires source-space NIfTI masks.")
    raw = _files(predictions, ending)
    truth = _files(references, ending)
    replay = _files(held_out, ending)
    if raw.keys() != truth.keys():
        raise ValueError("Fit predictions and references must have identical case names.")
    if raw.keys() & replay.keys():
        raise ValueError("Replay cases must be disjoint from the postprocessing fit cases.")
    for name in raw:
        source, label = nib.load(raw[name]), nib.load(truth[name])
        if source.shape != label.shape or not np.allclose(
            source.affine, label.affine, atol=1e-5, rtol=0
        ):
            raise ValueError(f"Fit prediction and ground-truth geometry differ for {name}.")

    label_manager = PlansManager(plans).get_label_manager(dataset)
    task = _task_from_upstream(dataset, label_manager)
    target_keys = (
        dict(zip(task.regions, label_manager.foreground_regions, strict=True))
        if task.regions
        else {name: value for name, value in task.labels.items() if value != 0}
    )

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Use an empty comparison output directory: {output}.")
    upstream_fit = output / "upstream_fit"
    upstream_fit.mkdir()
    # The upstream learner writes metrics and fitted rules into its input folder.
    for name, path in raw.items():
        copy2(path, upstream_fit / name)
    functions, kwargs = determine_postprocessing(
        str(upstream_fit), str(references), plans, dataset, num_processes=num_processes
    )
    if any(fn is not remove_all_but_largest_component_from_segmentation for fn in functions):
        raise ValueError("The upstream run selected a rule outside this comparison's scope.")
    upstream_rules = [_canonical_rule(rule["labels_or_regions"]) for rule in kwargs]
    upstream_scores = json.loads((upstream_fit / "postprocessing.json").read_text(encoding="utf-8"))

    # The learner needs references and prediction files, but not raw modality images.
    cases = [
        CaseRecord(name.removesuffix(ending), raw[name], label) for name, label in truth.items()
    ]
    manifest = DatasetManifest(task, cases, name=output.name)
    records = [
        {
            "case_id": case.id,
            "prediction_file": str(raw[f"{case.id}{ending}"]),
            "reference_sha256": hash_source_file(case.label),
        }
        for case in cases
    ]
    medicai_fit = output / "medicai_fit"
    recipe = fit_component_rules(manifest, records, medicai_fit, "shared_predictions")
    medicai_rules = [_canonical_rule(rule["labels"]) for rule in recipe["rules"]]

    metrics = {}
    for stage, key in (("before", "input_folder"), ("after", "postprocessed")):
        reference = {
            name: upstream_scores[key]["mean"][str(label_or_region_to_key(target))]
            for name, target in target_keys.items()
        }
        reference["foreground_mean"] = upstream_scores[key]["foreground_mean"]
        candidate = {**recipe[stage]["mean"], "foreground_mean": recipe[stage]["foreground_mean"]}
        metrics[stage] = {
            "matches": _same_scores(reference, candidate),
            "upstream": _overlap_scores(reference),
            "medicai": _overlap_scores(candidate),
        }

    upstream_replay = output / "upstream_replay"
    apply_postprocessing_to_folder(
        str(held_out), str(upstream_replay), functions, kwargs, plans, dataset, num_processes
    )
    comparisons = {
        "fit": {
            name: _compare_mask(
                path,
                upstream_fit / "postprocessed" / name,
                medicai_fit
                / "predictions"
                / f"{normalize_case_id(name.removesuffix(ending))}.nii.gz",
            )
            for name, path in raw.items()
        },
        "held_out": {
            name: _compare_mask(
                path,
                upstream_replay / name,
                replay_recipe(path, output / "medicai_replay" / name, manifest, recipe),
            )
            for name, path in replay.items()
        },
    }
    return {
        "upstream_version": version("nnunetv2"),
        "input_sha256": {
            group: {name: hash_source_file(path) for name, path in files.items()}
            for group, files in (
                ("fit_predictions", raw),
                ("fit_references", truth),
                ("held_out", replay),
            )
        },
        "upstream_rules": upstream_rules,
        "medicai_rules": medicai_rules,
        "metrics": metrics,
        "cases": comparisons,
        "matches": upstream_rules == medicai_rules
        and all(stage["matches"] for stage in metrics.values())
        and all(case["matches"] for group in comparisons.values() for case in group.values()),
    }


def _fixture(root: Path, kind: str) -> tuple[Path, Path, Path, dict]:
    references, predictions, held_out = (root / name for name in ("truth", "raw", "held_out"))
    for folder in (references, predictions, held_out):
        folder.mkdir(parents=True)
    truth = np.zeros((18, 17, 16), dtype=np.uint8)
    truth[2:8, 2:7, 2:7] = 1
    if kind == "multiclass":
        truth[10:14, 2:6, 2:6] = 2
        labels = {"background": 0, "first": 1, "second": 2}
    elif kind == "regions":
        truth[4:7, 3:6, 3:6] = 2
        truth[5:7, 4:6, 4:6] = 4
        labels = {"background": 0, "whole": [1, 2, 4], "core": [2, 4], "enhancing": 4}
    else:
        labels = {"background": 0, "foreground": 1}
    raw = truth.copy()
    raw[15, 14, 8] = 1
    if kind == "multiclass":
        raw[2, 14, 9] = 2
    elif kind == "regions":
        raw[3, 13, 8] = 4
    affine = np.diag([1.25, 0.75, 3.5, 1.0])
    affine[:3, 3] = [3, -5, 8]
    for index in range(2):
        name = f"fit_{index}.nii.gz"
        nib.save(nib.Nifti1Image(np.roll(truth, index, axis=2), affine), references / name)
        nib.save(nib.Nifti1Image(np.roll(raw, index, axis=2), affine), predictions / name)
    nib.save(nib.Nifti1Image(np.roll(raw, 2, axis=2), affine), held_out / "holdout.nii.gz")
    dataset = {"labels": labels, "file_ending": ".nii.gz"}
    if kind == "regions":
        dataset["regions_class_order"] = [1, 2, 4]
    return predictions, references, held_out, dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--held-out", type=Path)
    parser.add_argument("--dataset-json", type=Path)
    parser.add_argument("--plans-json", type=Path)
    args = parser.parse_args()
    paths = (args.predictions, args.references, args.held_out, args.dataset_json)
    if any(paths) and not all(paths):
        parser.error("Provide predictions, references, held-out masks and dataset JSON together.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use an empty output directory.")
    plans = (
        json.loads(args.plans_json.read_text(encoding="utf-8"))
        if args.plans_json
        else {"image_reader_writer": "NibabelIO"}
    )
    if all(paths):
        dataset = json.loads(args.dataset_json.read_text(encoding="utf-8"))
        args_by_task = {
            "provided_masks": (args.predictions, args.references, args.held_out, dataset)
        }
    else:
        args_by_task = {
            kind: _fixture(output / "inputs" / kind, kind)
            for kind in ("binary", "multiclass", "regions")
        }
    results = {
        name: compare_postprocessing(*inputs, plans, output / name)
        for name, inputs in args_by_task.items()
    }
    report = output / "postprocessing_parity.json"
    _write_json(report, results)
    print(f"Wrote {report}")
    if not all(result["matches"] for result in results.values()):
        raise SystemExit("Postprocessing mismatch; inspect the saved report.")


if __name__ == "__main__":
    main()
