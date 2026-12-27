"""Out-of-fold low-resolution predictions for the full-resolution cascade."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from medicai.trainers.nnunet.cascade_priors import append_previous_stage
from medicai.trainers.nnunet.inference.predictor import (
    _CHECKPOINT_FILES,
    _LEGACY_WINDOW_POLICY,
    _NNUNET_WINDOW_POLICY,
    FinalOutputPredictor,
    decode,
    ensemble_contract,
    predict_volume,
    prepare_volume,
    resolve_predict_folds,
    restore_probabilities,
)
from medicai.trainers.nnunet.inference.tta import TTAConfig
from medicai.trainers.nnunet.metadata.manifest import DatasetManifest
from medicai.trainers.nnunet.preprocessing import hash_source_file
from medicai.trainers.nnunet.splits import normalize_case_id, validate_splits
from medicai.trainers.nnunet.transforms.spatial.resampling import select_coarse_axis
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


def cache_pair(cache_dir, plan, case_id):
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
            or prop.separate_coarse_axis != plan.uses_separate_coarse_axis(configuration)
            or prop.label_aware_resampling != plan.label_aware_resampling
            or prop.image_resampling != plan.image_resampling
            or prop.normalization_version != plan.normalization_version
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


def prepare_cascade(
    *,
    manifest: DatasetManifest,
    fingerprint: DatasetFingerprint,
    plan: nnUNetPlan,
    cache_dir: Path,
    checkpoint_dir: Path,
    checkpoint: str,
    tta: tuple[str, ...],
    load_model: Callable[[int, str], tuple[Any, Path, dict]],
) -> dict[str, Any]:
    """Produce one provenance-checked, next-stage segmentation per training case."""
    network = plan.configurations[_LOWRES]
    contract = ensemble_contract(manifest, plan, fingerprint, _LOWRES)
    folds = resolve_predict_folds("all", checkpoint, checkpoint_dir)
    fold_info = {}
    policies = {}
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
        policies[fold] = TTAConfig.resolve(tta, network, {"run_metadata": recorded})
        splits.append(
            {"train": recorded["fold_train_cases"], "val": recorded["fold_validation_cases"]}
        )
    case_ids = [case.id for case in manifest.cases]
    if any(Path(case_id).name != case_id or case_id in {".", ".."} for case_id in case_ids):
        raise ValueError("Cascade case IDs must be file names, not paths.")
    splits = validate_splits(splits, case_ids)
    names = {normalize_case_id(case_id): case_id for case_id in case_ids}
    pairs = {case_id: cache_pair(cache_dir, plan, case_id) for case_id in case_ids}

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
        "tta": list(tta),
        "window_policy": _NNUNET_WINDOW_POLICY,
        "splits": splits,
        "cases": {},
    }
    for fold, split in zip(folds, splits, strict=True):
        model, path, _ = load_model(fold, checkpoint)
        if path.resolve() != fold_info[fold].resolve():
            raise ValueError(f"Loaded an unexpected checkpoint for low-resolution fold {fold}.")
        predictor = FinalOutputPredictor(model, tta=policies[fold])
        checkpoint_sha256 = hash_source_file(path)
        for held_out in split["val"]:
            case_id = names[held_out]
            low, full = pairs[case_id]
            with np.load(cache_dir / _LOWRES / f"{case_id}.npz", allow_pickle=False) as archive:
                image = archive["image"]
            if image.shape != (*low.shape_after_resampling, network.n_modalities):
                raise ValueError(
                    f"Low-resolution image shape does not match the cache for {case_id}."
                )
            prediction = predict_volume(
                predictor,
                image,
                network,
                overlap=0.5,
                mode="gaussian",
                padding_mode="constant",
                cval=0.0,
            )
            if report.setdefault("score_space", prediction.score_space) != prediction.score_space:
                raise ValueError("Cascade folds must use the same inference score space.")
            axis = (
                select_coarse_axis(low.target_spacing, full.target_spacing)
                if low.separate_coarse_axis
                else None
            )
            aligned = restore_probabilities(
                prediction,
                tuple(full.shape_after_resampling),
                manifest.task.task_type,
                coarse_axis=axis,
            )
            if not np.isfinite(aligned).all():
                raise ValueError(f"Nonfinite low-resolution prediction for {case_id}.")
            segmentation, _ = decode(aligned, manifest.task)
            output = output_dir / f"{case_id}.npz"
            save_npz({"segmentation": segmentation}, output)
            report["cases"][case_id] = {
                "fold": fold,
                "path": str(output),
                "checkpoint_sha256": checkpoint_sha256,
                "prediction_sha256": hash_source_file(output),
                "source_cache_signature": low.cache_signature,
                "target_cache_signature": full.cache_signature,
            }
            del image, prediction, aligned, segmentation
        del predictor, model
    save_json(report, index)
    return report


def cascade_inputs(cache_dir, plan, manifest, fingerprint):
    directory = cache_dir / _CASCADE / "previous_stage"
    index = directory / "manifest.json"
    if not index.is_file():
        raise FileNotFoundError(
            f"Cascade inputs are missing: {index}. Run prepare_cascade() first."
        )
    report = load_json(index)
    ids = {case.id for case in manifest.cases}
    cascade = plan.get_configuration(_CASCADE)
    fullres = plan.get_configuration(_FULLRES)
    labels = cascade.cascade_labels
    if (
        cascade.spatial_dims != 3
        or cascade.n_modalities != fullres.n_modalities
        or (cascade.target_spacing or plan.target_spacing)
        != (fullres.target_spacing or plan.target_spacing)
    ):
        raise ValueError(
            "The cascade must use the full-resolution preprocessing grid and modalities."
        )
    expected = ensemble_contract(manifest, plan, fingerprint, _LOWRES)
    if (
        report.get("dataset") != manifest.name
        or report.get("contract") != expected
        or report.get("foreground_labels") != labels
        or set(report.get("cases", {})) != ids
        or report.get("checkpoint") not in _CHECKPOINT_FILES
        or report.get("score_space", "probabilities") not in ("logits", "probabilities")
        or report.get("window_policy", _LEGACY_WINDOW_POLICY)
        not in (_LEGACY_WINDOW_POLICY, _NNUNET_WINDOW_POLICY)
    ):
        raise ValueError(
            "Cascade inputs do not match the active dataset and plan. Rerun prepare_cascade()."
        )
    splits = validate_splits(report.get("splits"), sorted(ids))
    held_out = {case: fold for fold, split in enumerate(splits) for case in split["val"]}

    paths = {}
    checkpoints = {}
    inputs = {}
    for case_id, record in sorted(report["cases"].items()):
        path = directory / f"{case_id}.npz"
        target = cache_dir / _FULLRES / plan.preprocessed_properties_dirname / f"{case_id}.json"
        props = PreprocessedCaseProperties.from_json(target)
        digest = hash_source_file(path)
        if (
            not props.cache_signature
            or props.cache_signature != record.get("target_cache_signature")
            or digest != record.get("prediction_sha256")
        ):
            raise ValueError(f"Stale cascade inputs for {case_id}. Rerun prepare_cascade().")
        expected_fold = held_out[normalize_case_id(case_id)]
        if record.get("fold") != expected_fold:
            raise ValueError(
                f"Cascade case {case_id} does not come from its recorded holdout fold."
            )
        fold, checksum = str(expected_fold), record["checkpoint_sha256"]
        if checkpoints.setdefault(fold, checksum) != checksum:
            raise ValueError(f"Conflicting low-resolution checkpoints for fold {fold}.")
        inputs[case_id] = {"cache": props.cache_signature, "prediction": digest}
        paths[case_id] = path
    return paths, {
        "checkpoint": report["checkpoint"],
        "folds": checkpoints,
        "splits": splits,
        "inputs": inputs,
        **{key: report[key] for key in ("score_space", "window_policy", "tta") if key in report},
    }


def predict_cascade_input(
    pipeline,
    volume,
    paths,
    *,
    plan,
    manifest,
    fingerprint,
    dependency,
    spacing=None,
    input_layout=None,
):
    """Build the previous-stage channels for a case not in the training cache."""
    lowres = plan.get_configuration(_LOWRES)
    prepared = prepare_volume(
        paths,
        manifest=manifest,
        plan=plan,
        network=lowres,
        fingerprint=fingerprint,
        configuration=_LOWRES,
        spacing=spacing,
        input_layout=input_layout,
    )
    if (prepared.shape, prepared.bbox) != (volume.shape, volume.bbox):
        raise ValueError("The low-resolution and full-resolution prediction grids do not align.")
    if not dependency or not dependency.get("folds"):
        raise ValueError("Cascade checkpoint has no recorded low-resolution dependencies.")
    prediction = None
    folds = dependency["folds"]
    checkpoint = dependency["checkpoint"]
    contract = ensemble_contract(manifest, plan, fingerprint, _LOWRES)
    for fold in sorted(folds, key=int):
        model, path, provenance = pipeline._load_fold_model(int(fold), checkpoint)
        if (
            hash_source_file(path) != folds[fold]
            or provenance.get("run_metadata", {}).get("ensemble_contract") != contract
        ):
            raise ValueError(
                f"Low-resolution checkpoint for fold {fold} differs from cascade training."
            )
        policy = TTAConfig.resolve(dependency.get("tta", ()), lowres, provenance)
        scores = predict_volume(
            model,
            prepared.image,
            lowres,
            overlap=0.5,
            mode="gaussian",
            padding_mode="constant",
            cval=0.0,
            tta=policy,
            score_space=dependency.get("score_space", "probabilities"),
            window_policy=dependency.get("window_policy", _LEGACY_WINDOW_POLICY),
        )
        if prediction is None:
            prediction = scores
        else:
            prediction.add(scores)
        del model, scores
    axis = (
        select_coarse_axis(prepared.planned_spacing, volume.planned_spacing)
        if prepared.planned_spacing is not None and volume.planned_spacing is not None
        else None
    )
    prediction.values[...] /= len(folds)
    aligned = restore_probabilities(
        prediction, volume.image.shape[:-1], manifest.task.task_type, coarse_axis=axis
    )
    if not np.isfinite(aligned).all():
        raise ValueError("Low-resolution cascade prediction contains nonfinite probabilities.")
    segmentation, _ = decode(aligned, manifest.task)
    labels = plan.get_configuration(_CASCADE).cascade_labels
    return replace(volume, image=append_previous_stage(volume.image, segmentation, labels))
