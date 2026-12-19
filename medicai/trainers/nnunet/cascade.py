"""Out-of-fold low-resolution predictions for the full-resolution cascade."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from medicai.trainers.nnunet.data.metadata.manifest import DatasetManifest
from medicai.trainers.nnunet.data.preprocessing.pipeline import _hash_source_file
from medicai.trainers.nnunet.data.splits.cross_validation import normalize_case_id, validate_splits
from medicai.trainers.nnunet.inference import (
    _CHECKPOINT_FILES,
    _checkpoint_mirror_axes,
    _decode,
    _ensemble_contract,
    _predict_volume,
    _resize_probabilities,
    _resolve_predict_folds,
)
from medicai.trainers.nnunet.utils.config import (
    DatasetFingerprint,
    PreprocessedCaseProperties,
    load_json,
    nnUNetPlan,
    save_json,
)
from medicai.trainers.nnunet.utils.io import save_npz

_LOWRES = "3d_lowres"
_FULLRES = "3d_fullres"
_CASCADE = "3d_cascade_fullres"


def _cache_pair(cache_dir, plan, case_id):
    properties = {}
    for configuration in (_LOWRES, _FULLRES):
        directory = cache_dir / configuration
        archive = directory / f"{case_id}.npz"
        if not archive.is_file():
            raise FileNotFoundError(f"Preprocessed cascade case missing: {archive}.")
        metadata = directory / plan.preprocessed_properties_dirname / f"{case_id}.json"
        prop = PreprocessedCaseProperties.from_json(metadata)
        network = plan.configurations[configuration]
        if (
            prop.case_id != case_id
            or prop.spatial_dims != 3
            or prop.transpose_forward != plan.transpose_forward
            or prop.target_spacing != (network.target_spacing or plan.target_spacing)
            or not prop.cache_signature
            or not prop.source_hashes
        ):
            raise ValueError(
                f"Invalid cache properties for {case_id} in {configuration}; reprocess."
            )
        properties[configuration] = prop
    low, full = properties[_LOWRES], properties[_FULLRES]
    for field in (
        "bbox",
        "shape_after_cropping",
        "original_shape",
        "original_spacing",
        "source_affine",
        "source_layout",
        "source_spacing",
        "source_hashes",
    ):
        if getattr(low, field) != getattr(full, field):
            raise ValueError(f"Cascade caches for {case_id} are not aligned: {field} differs.")
    return low, full


def _prepare_cascade(
    *,
    manifest: DatasetManifest,
    fingerprint: DatasetFingerprint,
    plan: nnUNetPlan,
    cache_dir: Path,
    checkpoint_dir: Path,
    checkpoint: str,
    mirroring: bool,
    load_model: Callable[[int, str], tuple[Any, Path, dict]],
) -> dict[str, Any]:
    """Produce one provenance-checked, next-stage segmentation per training case."""
    network = plan.configurations[_LOWRES]
    contract = _ensemble_contract(manifest, plan, fingerprint, _LOWRES)
    folds = _resolve_predict_folds("all", checkpoint, checkpoint_dir)
    fold_info = {}
    splits = []
    for fold in folds:
        path = checkpoint_dir / f"fold_{fold}" / _CHECKPOINT_FILES[checkpoint]
        recorded = load_json(path.with_name("training_run.json")).get("run_metadata", {})
        if recorded.get("ensemble_contract") != contract:
            raise ValueError(f"Low-resolution fold {fold} has an incompatible data contract.")
        if folds != tuple(range(recorded.get("n_folds") or 0)) or len(folds) < 2:
            raise ValueError("A complete set of low-resolution fold checkpoints is required.")
        if not {"fold_train_cases", "fold_validation_cases"} <= recorded.keys():
            raise ValueError(f"Low-resolution fold {fold} has no recorded held-out cases.")
        fold_info[fold] = path
        splits.append(
            {"train": recorded["fold_train_cases"], "val": recorded["fold_validation_cases"]}
        )
    case_ids = [case.id for case in manifest.cases]
    if any(Path(case_id).name != case_id or case_id in {".", ".."} for case_id in case_ids):
        raise ValueError("Cascade case IDs must be file names, not paths.")
    splits = validate_splits(splits, case_ids)
    names = {normalize_case_id(case_id): case_id for case_id in case_ids}
    pairs = {case_id: _cache_pair(cache_dir, plan, case_id) for case_id in case_ids}

    output_dir = cache_dir / _CASCADE / "previous_stage"
    index = output_dir / "manifest.json"
    # Publish the index only after every held-out prediction has been written.
    index.unlink(missing_ok=True)
    report = {
        "dataset": manifest.name,
        "source_configuration": _LOWRES,
        "target_configuration": _FULLRES,
        "foreground_labels": sorted(set(manifest.task.labels.values()) - {0}),
        "contract": contract,
        "checkpoint": checkpoint,
        "mirroring": mirroring,
        "cases": {},
    }
    for fold, split in zip(folds, splits, strict=True):
        model, path, provenance = load_model(fold, checkpoint)
        if path.resolve() != fold_info[fold].resolve():
            raise ValueError(f"Loaded an unexpected checkpoint for low-resolution fold {fold}.")
        axes = _checkpoint_mirror_axes(provenance, spatial_rank=3, mirroring=mirroring)
        checkpoint_sha256 = _hash_source_file(path)
        for held_out in split["val"]:
            case_id = names[held_out]
            low, full = pairs[case_id]
            with np.load(cache_dir / _LOWRES / f"{case_id}.npz", allow_pickle=False) as archive:
                image = archive["image"]
            if image.shape != (*low.shape_after_resampling, network.n_modalities):
                raise ValueError(
                    f"Low-resolution image shape does not match the cache for {case_id}."
                )
            probs = _predict_volume(
                model,
                image,
                network,
                overlap=0.5,
                mode="gaussian",
                padding_mode="constant",
                cval=0.0,
                mirror_axes=axes,
            )
            aligned = _resize_probabilities(probs, tuple(full.shape_after_resampling))
            if not np.isfinite(aligned).all():
                raise ValueError(f"Nonfinite low-resolution prediction for {case_id}.")
            segmentation, _ = _decode(aligned, manifest.task)
            output = output_dir / f"{case_id}.npz"
            save_npz({"segmentation": segmentation}, output)
            report["cases"][case_id] = {
                "fold": fold,
                "path": str(output),
                "checkpoint_sha256": checkpoint_sha256,
                "source_cache_signature": low.cache_signature,
                "target_cache_signature": full.cache_signature,
            }
            del image, probs, aligned, segmentation
        del model
    save_json(report, index)
    return report
