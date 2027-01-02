"""Freeze held-out ACDC scores once and audit both source-space exporters."""

import argparse
import json
import os
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

import keras
import nibabel as nib
import numpy as np
from keras import ops
from scipy import ndimage

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_export_parity import compare_export
from benchmarks.trainer_benchmark.nnunet.inference.nnunet_postprocessing_parity import (
    _compare_mask,
    compare_postprocessing,
)
from benchmarks.trainer_benchmark.nnunet.inference.nnunet_shared_brats_artifacts import _numpy_json
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    DATASET,
    LABELS,
    cohort,
    prepare_upstream,
    stage_cases,
    verify_simpleitk_geometry,
    write_json,
)
from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec
from medicai.trainers.nnunet.inference.postprocessing import replay_recipe
from medicai.trainers.nnunet.preprocessing import hash_source_file

CONFIGURATION = "3d_fullres"


def partition_by_patient(cases: dict, split: dict) -> tuple[list[str], list[str]]:
    """Reserve two patients for cleanup replay before fitting any rules."""
    patient = {key: row["patient"] for key, row in cases.items()}
    validation = sorted(split["val"])
    val_patients = sorted({patient[key] for key in validation})
    if len(val_patients) < 3 or len(validation) != len(set(validation)):
        raise ValueError("Use at least three distinct validation patients and unique cases.")
    if {patient[key] for key in split["train"]}.intersection(val_patients):
        raise ValueError("Training and validation patients must be disjoint.")
    holdout = set(val_patients[-2:])
    return (
        [key for key in validation if patient[key] not in holdout],
        [key for key in validation if patient[key] in holdout],
    )


def freeze_scores(args: argparse.Namespace) -> dict:
    """Train one short upstream fold and freeze held-out logits and source references."""
    cases, folds = cohort(args.dataset_root)
    fit, held_out = partition_by_patient(cases, folds[0])
    cases = stage_cases(cases, args.work / "volumes")
    verify_simpleitk_geometry(cases)
    training = {}
    args.fingerprint_only = False
    args.compile_model = False
    run = prepare_upstream(args, cases, folds, training)
    training["fit"] = run(CONFIGURATION, training_only=True)
    (checkpoint,) = (args.work / "models" / DATASET).glob("*/fold_0/checkpoint_final.pth")

    with patch.dict(os.environ, {"nnUNet_extTrainer": str(args.work / "trainers")}):
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        with keras.device("gpu:0" if args.device == "cuda" else "cpu"):
            device = ops.convert_to_tensor(0).device
        predictor = nnUNetPredictor(
            use_mirroring=False,
            device=device,
            allow_tqdm=False,
            perform_everything_on_device=args.device == "cuda",
        )
        model_dir = checkpoint.parents[1]
        predictor.initialize_from_trained_model_folder(str(model_dir), (0,))

    frozen = args.work / "frozen"
    frozen.mkdir()
    for name in ("dataset.json", "plans.json"):
        copy2(model_dir / name, frozen / name)
    preprocessor = predictor.configuration_manager.preprocessor_class()
    records = {}
    for key in (*fit, *held_out):
        files = cases[key]
        data, _, properties = preprocessor.run_case(
            [files["image"]],
            None,
            predictor.plans_manager,
            predictor.configuration_manager,
            predictor.dataset_json,
        )
        with keras.device("cpu"):
            source = ops.convert_to_tensor(data)
        logits = ops.convert_to_numpy(predictor.predict_sliding_window_return_logits(source))
        if logits.shape[0] != len(LABELS) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid frozen multiclass logits for {key}.")
        record = frozen / f"{key}.npz"
        np.savez_compressed(
            record,
            logits=logits.astype(np.float32),
            properties=json.dumps(properties, default=_numpy_json, allow_nan=False),
        )
        records[key] = {
            "patient": files["patient"],
            "reference": files["label"],
            "reference_sha256": hash_source_file(files["label"]),
            "logits_sha256": hash_source_file(record),
        }
    report = {
        "configuration": CONFIGURATION,
        "checkpoint_sha256": hash_source_file(checkpoint),
        "split": folds[0],
        "cleanup_fit_cases": fit,
        "cleanup_replay_cases": held_out,
        "training": training,
        "records": records,
    }
    write_json(frozen / "run.json", report)
    return report


def replay_class_rules(held_out: Path, cases: list[CaseRecord], plans: dict, dataset: dict, output):
    """Compare explicit per-class rules even if automatic selection chooses none."""
    from nnunetv2.postprocessing.remove_connected_components import (
        apply_postprocessing_to_folder,
        remove_all_but_largest_component_from_segmentation,
    )

    task = TaskSpec(["cineMRI"], LABELS)
    manifest = DatasetManifest(task, cases, name="ACDCClasswiseReplay")
    rules = [{"target": name, "labels": [label]} for name, label in LABELS.items() if label]
    recipe = {"dataset": manifest.name, "task": task.to_dict(), "rules": rules}
    upstream = output / "upstream"
    apply_postprocessing_to_folder(
        str(held_out),
        str(upstream),
        [remove_all_but_largest_component_from_segmentation] * len(rules),
        [{"labels_or_regions": rule["labels"][0]} for rule in rules],
        plans,
        dataset,
        1,
    )
    results = {}
    for case in cases:
        filename = f"{case.id}.nii.gz"
        raw = held_out / filename
        candidate = replay_recipe(raw, output / "medicai" / filename, manifest, recipe)
        before = np.asanyarray(nib.load(raw).dataobj)
        after = np.asanyarray(nib.load(candidate).dataobj)
        upstream_mask = np.asanyarray(nib.load(upstream / filename).dataobj)
        results[case.id] = {
            **_compare_mask(raw, upstream / filename, candidate),
            "removed_voxels_by_class": {
                name: int(np.count_nonzero((before == label) & (after != label)))
                for name, label in LABELS.items()
                if label
            },
            "components_by_class": {
                name: component_choices(before == label, upstream_mask == label, after == label)
                for name, label in LABELS.items()
                if label
            },
        }
    return results


def component_choices(raw: np.ndarray, upstream: np.ndarray, medicai: np.ndarray) -> dict:
    """Record tied sizes and how the previous single-winner rule would compare."""
    components, count = ndimage.label(raw, ndimage.generate_binary_structure(raw.ndim, raw.ndim))
    sizes = np.bincount(components.ravel(), minlength=count + 1)[1:]
    largest = int(sizes.max()) if count else 0
    single_winner = components == (int(sizes.argmax()) + 1) if count else np.zeros_like(raw)
    return {
        "components": count,
        "largest_size": largest,
        "largest_tie_count": int(np.count_nonzero(sizes == largest)),
        "upstream_kept_voxels": int(np.count_nonzero(upstream)),
        "medicai_kept_voxels": int(np.count_nonzero(medicai)),
        "different_voxels": int(np.count_nonzero(upstream != medicai)),
        "previous_single_winner_different_voxels": int(np.count_nonzero(upstream != single_winner)),
    }


def probability_outliers(output: Path, atol: float) -> list[dict]:
    """Show example source XYZ/class coordinates for values outside tolerance."""
    with np.load(output / "upstream.npz", allow_pickle=False) as archive:
        upstream = archive["probabilities"].transpose(3, 2, 1, 0)
    with np.load(output / "medicai.npz", allow_pickle=False) as archive:
        medicai = archive["probabilities"]
    diff = np.abs(upstream - medicai)
    rows = []
    for offset in np.flatnonzero(diff > atol)[:8]:
        index = np.unravel_index(offset, diff.shape)
        rows.append(
            {
                "xyz_and_class": [int(value) for value in index],
                "upstream": float(upstream[index]),
                "medicai": float(medicai[index]),
                "absolute_error": float(diff[index]),
            }
        )
    return rows


def replay_scores(work: Path) -> dict:
    """Replay identical scores and isolate cleanup from export differences."""
    frozen = work / "frozen"
    output = work / "replay"
    run, plans, dataset = (
        json.loads((frozen / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("run", "plans", "dataset")
    )
    fit, held_out = (run["cleanup_fit_cases"], run["cleanup_replay_cases"])
    fit_predictions, references, replay = (output / name for name in ("fit", "truth", "held_out"))
    for folder in (fit_predictions, references, replay):
        folder.mkdir(parents=True)
    comparisons = {}
    replay_cases = []
    for key in (*fit, *held_out):
        entry = run["records"][key]
        reference = Path(entry["reference"])
        if not reference.is_absolute():
            reference = frozen / reference
        record = frozen / f"{key}.npz"
        if hash_source_file(record) != entry["logits_sha256"] or (
            hash_source_file(reference) != entry["reference_sha256"]
        ):
            raise ValueError(f"Frozen scores or source reference changed for {key}.")
        case_output = output / "exports" / key
        with np.load(record, allow_pickle=False) as data:
            properties = json.loads(data["properties"].item())
            logits = data["logits"]
            comparisons[key] = compare_export(
                logits, properties, reference, plans, dataset, CONFIGURATION, case_output
            )
            comparisons[key].update(
                source_spacing_dhw=properties["spacing"],
                source_crop_shape=properties["shape_after_cropping_and_before_resampling"],
                prediction_grid_shape=list(logits.shape[1:]),
                resampling_exercised=tuple(logits.shape[1:])
                != tuple(properties["shape_after_cropping_and_before_resampling"]),
            )
            if comparisons[key]["probabilities_outside_tolerance"]:
                comparisons[key]["probability_outliers"] = probability_outliers(
                    case_output, comparisons[key]["probability_atol"]
                )
        filename = f"{key}.nii.gz"
        # Both learners see exactly the same raw upstream masks, not separate exports.
        copy2(
            case_output / "upstream.nii.gz", (fit_predictions if key in fit else replay) / filename
        )
        if key in fit:
            copy2(reference, references / filename)
        else:
            replay_cases.append(CaseRecord(key, replay / filename, reference))
    learned = compare_postprocessing(
        fit_predictions, references, replay, dataset, plans, output / "learned_cleanup"
    )
    classwise = replay_class_rules(replay, replay_cases, plans, dataset, output / "classwise")
    return {
        "cleanup_fit_cases": fit,
        "cleanup_replay_cases": held_out,
        "exports": comparisons,
        "learned_cleanup": learned,
        "explicit_classwise_cleanup": classwise,
        "resampled_case_count": sum(item["resampling_exercised"] for item in comparisons.values()),
    }


def main() -> None:
    """Freeze via native upstream, then replay without either training model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "replay"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--val-steps", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "freeze":
        if args.dataset_root is None or keras.config.backend() != "torch":
            parser.error("Freezing requires --dataset-root and the upstream Torch runtime.")
        report = freeze_scores(args)
    else:
        report = replay_scores(args.work)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
