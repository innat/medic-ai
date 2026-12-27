"""Source-space hard-map metrics for a recorded nnU-Net validation fold."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from medicai.trainers.nnunet.cascade_priors import append_previous_stage, load_previous_stage
from medicai.trainers.nnunet.inference.predictor import (
    _NIFTI_EXTENSIONS,
    FinalOutputPredictor,
    PreparedVolume,
    export_prediction,
    predict_volume,
    prediction_paths,
    prepare_volume,
)
from medicai.trainers.nnunet.inference.tta import TTAConfig
from medicai.trainers.nnunet.metadata.manifest import (
    CaseRecord,
    DatasetManifest,
    ManifestItem,
    TaskSpec,
)
from medicai.trainers.nnunet.preprocessing import hash_source_file
from medicai.trainers.nnunet.source_geometry import ArrayGeometry
from medicai.trainers.nnunet.splits import normalize_case_id
from medicai.trainers.nnunet.utils.io import (
    collapse_single_channel,
    load_medical_image,
    normalize_layout_and_spacing,
)


def validation_cases(manifest: DatasetManifest, provenance: dict) -> list[CaseRecord]:
    run = provenance.get("run_metadata", {})
    train, held_out = run.get("fold_train_cases"), run.get("fold_validation_cases")
    if not isinstance(train, list) or not train or not isinstance(held_out, list) or not held_out:
        raise ValueError("Validation requires a recorded fold split in the checkpoint provenance.")
    cases = {normalize_case_id(case.id): case for case in manifest.cases}
    all_ids = train + held_out
    if (
        len(cases) != len(manifest.cases)
        or any(not isinstance(case_id, str) for case_id in all_ids)
        or len(set(all_ids)) != len(all_ids)
        or set(all_ids) != set(cases)
    ):
        raise ValueError("The checkpoint fold split does not partition the current manifest cases.")
    return [cases[case_id] for case_id in held_out]


def check_validation_source(item: ManifestItem, label_path: str, expected: dict | None) -> dict:
    record = {"reference_sha256": hash_source_file(label_path), "source_verified": False}
    if expected is None:
        return record
    if not isinstance(expected, dict):
        raise ValueError(f"Validation case {item.case_id!r}: invalid saved source provenance.")

    for field in ("image_layout", "label_layout", "spacing"):
        if expected.get(field) != getattr(item, field):
            raise ValueError(f"Validation case {item.case_id!r}: source {field} changed.")
    if record["reference_sha256"] != expected.get("label_sha256"):
        raise ValueError(f"Validation case {item.case_id!r}: source label changed.")

    images = [hash_source_file(path) for path in item.images]
    if images != expected.get("image_sha256"):
        raise ValueError(f"Validation case {item.case_id!r}: source image files changed.")
    return {**record, "image_sha256": images, "source_verified": True}


def foreground_targets(task: TaskSpec) -> dict[str, list[int]]:
    return (
        task.regions
        if task.task_type == "region_based"
        else {
            name: [label_id]
            for name, label_id in task.labels.items()
            if label_id != 0 and label_id not in task.ignore_class_ids
        }
    )


def score_volume(reference: np.ndarray, prediction: np.ndarray, task: TaskSpec) -> dict:
    if reference.shape != prediction.shape:
        raise ValueError("Reference and prediction must have the same voxel shape.")
    if task.ignore_class_ids:
        valid = ~np.isin(reference, task.ignore_class_ids)
        reference, prediction = reference[valid], prediction[valid]
    scores = {}
    for name, label_ids in foreground_targets(task).items():
        truth = np.isin(reference, label_ids)
        predicted = np.isin(prediction, label_ids)
        tp = int(np.count_nonzero(truth & predicted))
        n_ref = int(np.count_nonzero(truth))
        n_pred = int(np.count_nonzero(predicted))
        union = n_ref + n_pred - tp
        scores[name] = {
            "Dice": 2 * tp / (n_ref + n_pred) if union else None,
            "IoU": tp / union if union else None,
            "TP": tp,
            "FP": n_pred - tp,
            "FN": n_ref - tp,
            "TN": int(reference.size) - union,
            "n_pred": n_pred,
            "n_ref": n_ref,
        }
    return scores


def mean_defined(values) -> float | None:
    defined = [value for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None


def summarize_scores(case_scores: list[dict]) -> tuple[dict, dict]:
    mean = {
        target: {
            metric: mean_defined(scores[target][metric] for scores in case_scores)
            for metric in metrics
        }
        for target, metrics in case_scores[0].items()
    }
    foreground_mean = {
        metric: mean_defined(values[metric] for values in mean.values())
        for metric in ("Dice", "IoU")
    }
    return mean, foreground_mean


def load_reference(
    path: str, volume: PreparedVolume, task: TaskSpec, *, label_layout: str | None = None
) -> np.ndarray:
    if volume.affine is None:
        rank = len(volume.shape)
        allowed_formats = {".npy"} if rank == 2 else {".npy", ".tif", ".tiff"}
        if Path(path).suffix.lower() not in allowed_formats:
            raise ValueError(
                f"Validation reference {path} must be an array in the source geometry."
            )
        labels = read_array_labels(path, rank, label_layout)
        if labels.shape != volume.shape:
            raise ValueError(f"Validation reference {path} shape does not match the source image.")
        labels = labels.transpose(volume.array_order)
    else:
        if not path.lower().endswith(_NIFTI_EXTENSIONS):
            raise ValueError(f"Validation reference {path} must be NIfTI.")
        reference = nib.load(path)
        labels = collapse_single_channel(np.asanyarray(reference.dataobj), 3)
        if labels.shape != volume.shape[::-1]:
            raise ValueError(f"Validation reference {path} shape does not match the source image.")
        if not np.allclose(reference.affine, volume.affine, rtol=1e-5, atol=1e-5):
            raise ValueError(f"Validation reference {path} affine does not match the source image.")
    ids = np.unique(labels)
    allowed = list(task.labels.values()) + task.ignore_class_ids
    invalid = ids[~np.isin(ids, allowed)]
    if invalid.size:
        raise ValueError(f"Validation reference {path} has undeclared label values: {invalid}.")
    return labels


def read_array_labels(path: str, rank: int, label_layout: str | None) -> np.ndarray:
    labels, _, _, _ = load_medical_image(path)
    labels, _ = normalize_layout_and_spacing(labels, rank, layout=label_layout)
    return collapse_single_channel(labels, rank)


def evaluate_fold(
    model,
    checkpoint_path,
    manifest,
    plan,
    fingerprint,
    configuration,
    fold,
    provenance,
    output_path,
    save_probabilities,
    tta,
    previous_stage=None,
) -> dict:
    cases = validation_cases(manifest, provenance)
    output = output_path if output_path is not None else checkpoint_path.parent / "validation"
    network = plan.configurations[configuration]
    policy = TTAConfig.resolve(tta, network, provenance)
    predictor = FinalOutputPredictor(model, tta=policy)
    source_paths = {
        Path(path).resolve() for case in manifest.cases for path in [*case.image_paths, case.label]
    }
    results = []
    rank = len(plan.transpose_forward)
    items = {item.case_id: item for item in manifest.items}
    expected_sources = provenance.get("run_metadata", {}).get("validation_sources", {})
    if not isinstance(expected_sources, dict):
        raise ValueError("Invalid validation source provenance in the checkpoint.")
    source_records = {
        case.id: check_validation_source(items[case.id], case.label, expected_sources.get(case.id))
        for case in cases
    }
    for case in cases:
        case_id = normalize_case_id(case.id)
        paths, array_input = prediction_paths(case.image_paths, manifest.modalities, rank)
        suffix = ".npy" if array_input else ".nii.gz"
        prediction_path = output / f"{case_id}{suffix}"
        probabilities_path = output / f"{case_id}.npz" if save_probabilities else None
        if any(
            path.resolve() in source_paths
            for path in (prediction_path, probabilities_path)
            if path is not None
        ):
            raise ValueError("Evaluation outputs cannot overwrite raw manifest data.")

        item = items[case.id]
        volume = prepare_volume(
            paths,
            manifest=manifest,
            plan=plan,
            network=network,
            fingerprint=fingerprint,
            configuration=configuration,
            spacing=case.spacing,
            input_layout=item.image_layout,
        )
        reference = load_reference(
            case.label,
            volume,
            manifest.task,
            label_layout=item.label_layout,
        )
        image = volume.image
        if previous_stage is not None:
            prior = load_previous_stage(previous_stage[case.id], image.shape[:-1])
            image = append_previous_stage(image, prior, network.cascade_labels)
        prediction = predict_volume(
            predictor,
            image,
            network,
            overlap=0.5,
            mode="gaussian",
            padding_mode="constant",
            cval=0.0,
        )
        export_prediction(volume, prediction, manifest.task, prediction_path, probabilities_path)
        hard_map = (
            np.load(prediction_path, allow_pickle=False)
            if array_input
            else np.asanyarray(nib.load(str(prediction_path)).dataobj)
        )
        results.append(
            {
                "case_id": case.id,
                "reference_file": case.label,
                **source_records[case.id],
                **(
                    {
                        "array_geometry": ArrayGeometry(
                            item.image_layout.replace("C", ""), volume.source_spacing
                        ).to_dict()
                    }
                    if array_input
                    else {}
                ),
                "prediction_file": str(prediction_path),
                "probabilities_file": (
                    str(probabilities_path) if probabilities_path is not None else None
                ),
                "metrics": score_volume(reference, hard_map, manifest.task),
            }
        )

    mean, foreground_mean = summarize_scores([result["metrics"] for result in results])
    report = {
        "dataset": manifest.name,
        "task": manifest.task.to_dict(),
        "fold": fold,
        "configuration": configuration,
        "checkpoint": str(checkpoint_path),
        "tta": list(policy.names),
        "mirror_axes": list(policy.mirror_axes),
        "tta_views_per_tile": len(policy.views),
        "score_space": prediction.score_space,
        "window_policy": prediction.window_policy,
        "source_provenance": (
            "verified" if all(case["source_verified"] for case in results) else "unverified"
        ),
        "metric_per_case": results,
        "mean": mean,
        "foreground_mean": foreground_mean,
    }
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return report
