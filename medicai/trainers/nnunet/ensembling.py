"""Source-space probability ensembling for nnU-Net validation and inference."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import nibabel as nib
import numpy as np

from medicai.trainers.nnunet.data.metadata.manifest import CaseRecord, DatasetManifest, TaskSpec
from medicai.trainers.nnunet.data.preprocessing.pipeline import _hash_source_file
from medicai.trainers.nnunet.data.splits.cross_validation import normalize_case_id
from medicai.trainers.nnunet.evaluation import _read_array_labels, _score_volume, _summarize_scores
from medicai.trainers.nnunet.inference import _NIFTI_EXTENSIONS, _channel_names, _decode
from medicai.trainers.nnunet.source_geometry import _ArrayGeometry, _Geometry, _same_geometry
from medicai.trainers.nnunet.utils.io import save_nifti


def _average_archives(paths: Sequence[Path], task: TaskSpec) -> tuple[np.ndarray, _Geometry]:
    if len(paths) < 2 or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("An ensemble requires at least two distinct probability archives.")
    names = _channel_names(task)
    total = geometry = None
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            if not {"probabilities", "channel_names"} <= set(archive.files):
                raise ValueError(
                    f"Probability archive {path} lacks source geometry or channel names."
                )
            probabilities = archive["probabilities"]
            if "affine" in archive and not {"spatial_layout", "spacing"} & set(archive.files):
                current = archive["affine"]
                if (
                    current.shape != (4, 4)
                    or current.dtype.kind not in "fiu"
                    or not np.isfinite(current).all()
                ):
                    raise ValueError(f"Invalid source geometry in {path}.")
                rank = 3
            elif "affine" not in archive and {"spatial_layout", "spacing"} <= set(archive.files):
                current = _ArrayGeometry.from_metadata(
                    archive["spatial_layout"], archive["spacing"]
                )
                rank = len(current.spacing)
            else:
                raise ValueError(f"Missing or ambiguous source geometry in {path}.")
            if archive["channel_names"].tolist() != names:
                raise ValueError(f"Probability channel order in {path} does not match the task.")
        if (
            probabilities.ndim != rank + 1
            or probabilities.shape[-1] != len(names)
            or probabilities.dtype.kind not in "fiu"
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < -1e-5)
            or np.any(probabilities > 1 + 1e-5)
        ):
            raise ValueError(f"Expected finite channel-last source-space probabilities in {path}.")
        if total is None:
            total = probabilities.astype(np.float32, copy=False)
            geometry = current
        else:
            if not _same_geometry(probabilities.shape, current, total.shape, geometry):
                raise ValueError(f"Ensemble probability geometry does not match in {path}.")
            total += probabilities
    total /= len(paths)
    return total, geometry


def _read_reference(
    case: CaseRecord, record: dict, label_layout: str | None
) -> tuple[np.ndarray, _Geometry, nib.Nifti1Header | None]:
    if _hash_source_file(case.label) != record["reference_sha256"]:
        raise ValueError(f"Reference for {case.id!r} changed since evaluation.")
    if not case.label.lower().endswith(_NIFTI_EXTENSIONS):
        metadata = record.get("array_geometry")
        if not isinstance(metadata, dict):
            raise ValueError("Array validation reports need source geometry; rerun evaluate().")
        geometry = _ArrayGeometry.from_metadata(
            metadata.get("spatial_layout"), metadata.get("spacing")
        )
        labels = _read_array_labels(case.label, len(geometry.spacing), label_layout)
        return labels.transpose(geometry.canonical_order), geometry, None
    reference = nib.load(case.label)
    labels = np.asanyarray(reference.dataobj)
    if labels.ndim == 4 and labels.shape[-1] == 1:
        labels = labels[..., 0]
    return labels, reference.affine, reference.header


def _write_source_segmentation(
    labels, geometry: _Geometry | None, output: Path, header=None
) -> None:
    if geometry is None or isinstance(geometry, _ArrayGeometry):
        if output.suffix.lower() != ".npy":
            raise ValueError("Array segmentation output must end in .npy.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as stream:
            np.save(stream, labels.astype(np.int32, copy=False), allow_pickle=False)
        return
    if not output.name.lower().endswith(_NIFTI_EXTENSIONS):
        raise ValueError("Segmentation output must end in .nii or .nii.gz.")
    save_nifti(labels.transpose(2, 1, 0), geometry, output, header, dtype=np.int32)


def _score_configuration_ensemble(
    manifest: DatasetManifest, records: Sequence[Mapping[str, dict]], output: Path
) -> dict:
    results = []
    case_names = {normalize_case_id(case.id) for case in manifest.cases}
    if len(case_names) != len(manifest.cases):
        raise ValueError("Ensemble case IDs must be unique after normalization.")
    source_paths = {
        Path(p).resolve() for case in manifest.cases for p in (*case.image_paths, case.label)
    }
    label_layouts = {item.case_id: item.label_layout for item in manifest.items}
    for case in sorted(manifest.cases, key=lambda case: case.id):
        members = [member[case.id] for member in records]
        paths = [member.get("probabilities_file") for member in members]
        if not all(paths):
            raise ValueError(
                "Ensemble comparison requires evaluate(save_probabilities=True) for every fold."
            )
        paths = [Path(path) for path in paths]
        labels, reference_geometry, header = _read_reference(
            case, members[0], label_layouts[case.id]
        )
        suffix = ".npy" if isinstance(reference_geometry, _ArrayGeometry) else ".nii.gz"
        prediction = output / f"{normalize_case_id(case.id)}{suffix}"
        if prediction.resolve() in source_paths or prediction.resolve() in {
            Path(member["prediction_file"]).resolve()
            for member in members
            if member.get("prediction_file")
        }:
            raise ValueError("Ensemble output cannot overwrite input data or a member prediction.")
        probabilities, geometry = _average_archives(paths, manifest.task)
        if not _same_geometry(probabilities.shape[:-1], geometry, labels.shape, reference_geometry):
            raise ValueError(f"Ensemble geometry does not match the reference for {case.id!r}.")
        decoded, _ = _decode(probabilities, manifest.task)
        _write_source_segmentation(decoded, geometry, prediction, header)
        results.append(
            {
                "case_id": case.id,
                "reference_sha256": members[0]["reference_sha256"],
                "reference_file": case.label,
                **({"array_geometry": reference_geometry.to_dict()} if suffix == ".npy" else {}),
                "prediction_file": str(prediction),
                "probability_members": [str(path) for path in paths],
                "metrics": _score_volume(labels, decoded, manifest.task),
            }
        )
    mean, foreground_mean = _summarize_scores([case["metrics"] for case in results])
    summary = output / "summary.json"
    with summary.open("w", encoding="utf-8") as stream:
        json.dump(
            {"metric_per_case": results, "mean": mean, "foreground_mean": foreground_mean},
            stream,
            indent=2,
            allow_nan=False,
        )
    return {"summary": str(summary), "mean": mean, "foreground_mean": foreground_mean}
