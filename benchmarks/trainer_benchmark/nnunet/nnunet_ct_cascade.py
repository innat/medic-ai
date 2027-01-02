"""Verify the nnU-Net cascade on whole CT volumes, not segmentation quality."""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from unittest.mock import patch

import keras
import nibabel as nib
import numpy as np

from medicai.trainers.nnunet import (
    CrossValidationConfig,
    DatasetManifest,
    PerFoldFactory,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.planning.planners import patch_topology
from medicai.trainers.nnunet.preprocessing import hash_source_file
from medicai.trainers.nnunet.transforms import AugmentationConfig
from medicai.trainers.nnunet.utils.config import (
    DatasetFingerprint,
    PreprocessedCaseProperties,
    load_json,
    nnUNetPlan,
    save_json,
)

_LOWRES = "3d_lowres"
_FULLRES = "3d_fullres"
_CASCADE = "3d_cascade_fullres"
_SMOKE_PATCH = [48, 96, 96]
_INTENSITY_STAGES = (
    "gaussian_noise",
    "gaussian_blur",
    "brightness",
    "contrast",
    "low_resolution",
    "inverted_gamma",
    "gamma",
)


def _empty_workspace(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Use an empty smoke-test workspace: {path}.")


class SpatialOnlyCTPipeline(nnUNetPipeline):
    """Keep this standalone runner's spatial comparison usable from a wheel."""

    def _training_augmentation_config(self, ignore_class_ids: Sequence[int]) -> AugmentationConfig:
        return replace(
            super()._training_augmentation_config(ignore_class_ids), intensity_augmentation=False
        )


class _EpochTimer(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.seconds = []

    def on_epoch_begin(self, epoch, logs=None):
        self.started = perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds.append(perf_counter() - self.started)
        print(f"Epoch {epoch + 1}: {self.seconds[-1]:.2f} s", flush=True)


def _train_fold(
    pipeline: nnUNetPipeline, fold: int, cv: CrossValidationConfig | None, *, planned: bool
) -> dict:
    print(f"Training {pipeline.configuration} fold {fold}", flush=True)
    epochs, steps = (3, 4) if planned else (1, 1)
    timer = _EpochTimer()
    with patch.multiple(
        pipeline_module,
        _DEFAULT_STEPS_PER_EPOCH=steps,
        _DEFAULT_VALIDATION_STEPS=1,
        _DEFAULT_NUM_THREADS=1,
    ):
        history = pipeline.fit(
            fold=fold,
            epochs=epochs,
            cross_validation=cv,
            callbacks=[PerFoldFactory(lambda: timer)],
            verbose=0,
        )
    assert len(timer.seconds) == epochs
    for key in ("loss", "val_loss"):
        assert len(history[key]) == epochs and np.isfinite(history[key]).all(), (key, history)
    return {"fold": fold, "steps_per_epoch": steps, "epoch_wall_seconds": timer.seconds}


def _configure_plan(plan: nnUNetPlan, *, native_patch: bool, planned: bool) -> dict:
    """Keep the original plan intact for the capacity run; bound only smoke runs."""
    native_patches = {}
    for configuration in (_LOWRES, _FULLRES, _CASCADE):
        network = plan.get_configuration(configuration)
        native_patches[configuration] = list(network.patch_size)
        if not native_patch:
            network.patch_size = list(_SMOKE_PATCH)
            network.pool_op_kernel_sizes, network.conv_kernel_sizes = patch_topology(
                network.patch_size, network.target_spacing
            )
            network.n_pooling = len(network.pool_op_kernel_sizes)
        if not planned:
            network.base_filters, network.max_filters, network.batch_size = 2, 8, 1
    return native_patches


def _prepare(
    manifest_path: Path,
    audit_dir: Path,
    work_dir: Path,
    cache_from: Path | None = None,
    *,
    native_patch: bool = False,
    planned: bool = False,
    intensity_augmentation: bool = False,
) -> dict:
    source = DatasetManifest.from_json(manifest_path)
    case_ids = [case.id for case in source.cases]
    plan = nnUNetPlan.from_json(audit_dir / "nnunet_plans.json")
    fingerprint = DatasetFingerprint.from_json(audit_dir / "dataset_fingerprint.json")
    audit = load_json(audit_dir / "parity_report.json")
    if (
        len(case_ids) < 3
        or audit["cases"] != case_ids
        or fingerprint.n_cases != len(case_ids)
        or plan.dataset_name != source.name
        or source.channel_names != ["CT"]
        or source.task.regions
        or set(source.class_names.values()) != {0, 1}
        or not {_LOWRES, _FULLRES, _CASCADE} <= plan.configurations.keys()
    ):
        raise ValueError("Provide a matching audited binary CT manifest with a planned cascade.")

    _empty_workspace(work_dir)
    keras.utils.set_random_seed(42)
    pipeline = nnUNetPipeline(work_dir)
    # Reuse target spacing and calibration, but bound patch augmentation and model memory.
    DatasetManifest(task=source.task, cases=source.cases[:2], name=source.name).to_json(
        pipeline.manifest_file
    )
    fingerprint.to_json(pipeline.fingerprint_path)
    native_patches = _configure_plan(plan, native_patch=native_patch, planned=planned)
    plan.to_json(pipeline.plan_path)
    if cache_from is not None:
        for configuration in (_LOWRES, _FULLRES):
            for case_id in case_ids[:2]:
                for relative in (
                    Path(configuration) / f"{case_id}.npz",
                    Path(configuration) / plan.preprocessed_properties_dirname / f"{case_id}.json",
                ):
                    previous = cache_from / "preprocessed" / relative
                    if previous.is_file():
                        target = pipeline.preprocessed_dir / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        copyfile(previous, target)
    print("Preprocessing both whole CT volumes at full and low resolution", flush=True)
    cache_report = pipeline.preprocess(configurations=[_LOWRES, _FULLRES], num_workers=1)
    for report in cache_report["configurations"].values():
        assert set(report["processed_cases"] + report["skipped_cases"]) == set(case_ids[:2])

    unseen = source.cases[2]
    return {
        "planning_cases": len(case_ids),
        "train_cases": case_ids[:2],
        "predict_case": unseen.id,
        "predict_image": unseen.image_paths[0],
        "native_patch": native_patch,
        "planned": planned,
        "intensity_augmentation": intensity_augmentation,
        "audited_patch_sizes": native_patches,
        "patch_sizes": {name: plan.configurations[name].patch_size for name in (_LOWRES, _CASCADE)},
        "networks": {
            name: {
                field: getattr(plan.get_configuration(name), field)
                for field in ("batch_size", "base_filters", "max_filters")
            }
            for name in (_LOWRES, _CASCADE)
        },
        "preprocessing": cache_report,
    }


def _folds(case_ids: list[str]) -> CrossValidationConfig:
    a, b = case_ids
    return CrossValidationConfig(splits=[{"train": [b], "val": [a]}, {"train": [a], "val": [b]}])


def _probe(work_dir: Path, configuration: str = _LOWRES) -> dict:
    """Check one augmented batch without building a model."""
    setup = load_json(work_dir / "prepare_report.json")
    enabled = setup["intensity_augmentation"]
    pipeline = (nnUNetPipeline if enabled else SpatialOnlyCTPipeline)(work_dir)
    keras.utils.set_random_seed(42)
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    config = plan.get_configuration(configuration)
    is_cascade = configuration == _CASCADE
    cv = None if is_cascade else _folds(setup["train_cases"])
    print(f"Drawing one {configuration} training batch", flush=True)
    with patch.object(pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", 1):
        image, targets = next(
            iter(
                pipeline.dataset(
                    configuration=configuration,
                    fold=0,
                    cross_validation=cv,
                    num_threads=1,
                )
            )
        )
    assert image.shape == (config.batch_size, *config.patch_size, 2 if is_cascade else 1)
    assert np.isfinite(image).all()
    assert targets["final"].shape == (*image.shape[:-1], 1)
    if is_cascade:
        assert np.isin(image[..., 1], (0, 1)).all()
    return {
        "configuration": configuration,
        "fold": 0,
        "shape": list(image.shape),
        "finite": True,
        "intensity_augmentation": enabled,
    }


def _training_setup(work_dir: Path) -> dict:
    setup = load_json(work_dir / "prepare_report.json")
    keras.utils.set_random_seed(42)
    if setup["planned"]:
        keras.mixed_precision.set_global_policy("mixed_float16")
    return setup


def _verified_intensity_recipe(run_metadata: dict, enabled: bool) -> dict | None:
    recipe = run_metadata.get("intensity_augmentation")
    if enabled:
        if (
            recipe is None
            or tuple(stage["transform"] for stage in recipe["stages"]) != _INTENSITY_STAGES
        ):
            raise ValueError("Fit did not record the full built-in intensity recipe in order.")
    elif recipe is not None:
        raise ValueError("The spatial-only fit unexpectedly recorded an intensity recipe.")
    return recipe


def _fit_lowres(work_dir: Path) -> dict:
    setup = _training_setup(work_dir)
    if setup["native_patch"] and not (work_dir / "probe_report.json").is_file():
        raise ValueError(
            "Run the augmented-batch probe successfully before training native patches."
        )
    enabled = setup["intensity_augmentation"]
    pipeline = (nnUNetPipeline if enabled else SpatialOnlyCTPipeline)(work_dir)
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    cv = _folds(setup["train_cases"])
    pipeline.set_configuration(_LOWRES)
    pipeline.compile(jit_compile=keras.config.backend() == "jax")
    output = pipeline.output_path / plan.dataset_name / plan.network_type / _LOWRES
    folds = []
    for fold in range(2):
        fit = _train_fold(pipeline, fold, cv, planned=setup["planned"])
        metadata = load_json(output / f"fold_{fold}/training_run.json")["run_metadata"]
        fit["intensity_recipe"] = _verified_intensity_recipe(metadata, enabled)
        folds.append(fit)
    return {
        "precision": keras.mixed_precision.global_policy().name,
        "folds": folds,
    }


def _handoff(work_dir: Path) -> dict:
    setup = _training_setup(work_dir)
    a, b = setup["train_cases"]
    pipeline = nnUNetPipeline(work_dir)
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    print("Preparing out-of-fold low-resolution priors", flush=True)
    handoff = pipeline.prepare_cascade(checkpoint="final", tta=[])
    assert {case_id: record["fold"] for case_id, record in handoff["cases"].items()} == {
        a: 0,
        b: 1,
    }
    for case_id, record in handoff["cases"].items():
        metadata = pipeline.preprocessed_dir / _FULLRES / plan.preprocessed_properties_dirname
        props = PreprocessedCaseProperties.from_json(metadata / f"{case_id}.json")
        with np.load(record["path"], allow_pickle=False) as archive:
            prior = archive["segmentation"]
            assert prior.shape == tuple(props.shape_after_resampling)
            assert np.issubdtype(prior.dtype, np.integer) and 0 <= prior.min() <= prior.max() <= 1
    return handoff


def _fit_cascade(work_dir: Path, handoff: dict) -> dict:
    setup = _training_setup(work_dir)
    if setup["planned"] and not (work_dir / "probe-cascade_report.json").is_file():
        raise ValueError("Run the augmented cascade batch probe before fitting the cascade.")
    enabled = setup["intensity_augmentation"]
    pipeline = (nnUNetPipeline if enabled else SpatialOnlyCTPipeline)(work_dir)
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    pipeline.set_configuration(_CASCADE)
    if not setup["planned"]:
        preview, _ = next(iter(pipeline.dataset(split="validation", num_threads=1)))
        assert preview.shape == (1, *plan.get_configuration(_CASCADE).patch_size, 2)
        assert np.isin(preview[..., 1], (0, 1)).all()
        del preview
    pipeline.compile(jit_compile=keras.config.backend() == "jax")
    fit = _train_fold(pipeline, 0, None, planned=setup["planned"])
    output = pipeline.output_path / plan.dataset_name / plan.network_type
    metadata = load_json(output / _CASCADE / "fold_0/training_run.json")["run_metadata"]
    fit["intensity_recipe"] = _verified_intensity_recipe(metadata, enabled)
    dependency = metadata["cascade"]
    assert dependency["splits"] == handoff["splits"]
    for fold in range(2):
        weights = output / _LOWRES / f"fold_{fold}/final_model.weights.h5"
        assert dependency["folds"][str(fold)] == hash_source_file(weights)

    return {
        **setup,
        "lowres_folds": handoff["splits"],
        "handoff": handoff["cases"],
        "lowres_checkpoint_hashes": dependency["folds"],
        "score_space": dependency["score_space"],
        "fit": fit,
    }


def _predict(work_dir: Path) -> dict:
    _training_setup(work_dir)
    training = load_json(work_dir / "training_report.json")
    saved = nnUNetPipeline(work_dir)
    inference_dir = work_dir / "prediction"
    _empty_workspace(inference_dir)
    predictor = nnUNetPipeline(
        inference_dir, manifest_file=saved.manifest_file, output_path=saved.output_path
    )
    copyfile(saved.plan_path, predictor.plan_path)
    copyfile(saved.fingerprint_path, predictor.fingerprint_path)
    predictor.set_configuration(_CASCADE)
    assert not predictor.preprocessed_dir.exists()

    reference = Path(training["predict_image"])
    segmentation_path = inference_dir / "segmentation.nii.gz"
    probabilities_path = inference_dir / "probabilities.npz"
    print(f"Predicting {training['predict_case']} without cache artifacts", flush=True)
    predictor.predict(
        reference,
        segmentation_path,
        checkpoint="final",
        probabilities_path=probabilities_path,
        overlap=0.0,
        tta=[],
    )
    assert not predictor.preprocessed_dir.exists()
    source = nib.load(reference)
    output = nib.load(segmentation_path)
    assert output.shape == source.shape
    np.testing.assert_allclose(output.affine, source.affine, atol=1e-5, rtol=0)
    segmentation = np.asanyarray(output.dataobj)
    assert 0 <= segmentation.min() <= segmentation.max() <= 1
    with np.load(probabilities_path, allow_pickle=False) as archive:
        scores = archive["probabilities"]
        assert scores.shape == (*source.shape, 1)
        assert np.isfinite(scores).all() and 0.0 <= scores.min() <= scores.max() <= 1.0
        np.testing.assert_allclose(archive["affine"], source.affine, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(segmentation, scores[..., 0] > 0.5)
        assert archive["score_space"].item() == training["score_space"] == "logits"
    return {
        "case": training["predict_case"],
        "source_shape_xyz": source.shape,
        "source_spacing_xyz": [float(value) for value in source.header.get_zooms()],
        "source_affine": source.affine.tolist(),
        "segmentation": str(segmentation_path),
        "probabilities": str(probabilities_path),
        "used_preprocessed_cache": False,
    }


def main() -> None:
    """Train the bounded cascade or reopen it in a cache-free process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "train",
            "prepare",
            "probe",
            "fit",
            "fit-lowres",
            "handoff",
            "probe-cascade",
            "fit-cascade",
            "predict",
        ),
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--audit-dir", type=Path, help="MedicAI side of the saved CT plan audit.")
    parser.add_argument(
        "--cache-from", type=Path, help="Optionally reuse a prior workspace's caches."
    )
    parser.add_argument(
        "--native-patch", action="store_true", help="Keep the audited patch in prepare mode."
    )
    parser.add_argument(
        "--planned", action="store_true", help="Keep the audited patch, network and batch size."
    )
    parser.add_argument(
        "--intensity-augmentation",
        action="store_true",
        help="Use the full image-only training recipe instead of the spatial-only baseline.",
    )
    args = parser.parse_args()
    work_dir = args.work_dir.resolve()
    if (args.native_patch or args.planned) and args.stage != "prepare":
        parser.error("--native-patch and --planned are only supported in prepare mode.")
    if args.intensity_augmentation and args.stage not in {"train", "prepare"}:
        parser.error("--intensity-augmentation must be set in train or prepare mode.")
    report_name = f"{args.stage}_report.json"
    if args.stage in {"train", "prepare"}:
        if args.manifest is None or args.audit_dir is None:
            parser.error("train and prepare require --manifest and --audit-dir.")
        result = _prepare(
            args.manifest.resolve(),
            args.audit_dir.resolve(),
            work_dir,
            args.cache_from,
            native_patch=args.native_patch or args.planned,
            planned=args.planned,
            intensity_augmentation=args.intensity_augmentation,
        )
        if args.stage == "train":
            save_json(result, work_dir / "prepare_report.json")
            _fit_lowres(work_dir)
            result = _fit_cascade(work_dir, _handoff(work_dir))
            report_name = "training_report.json"
    elif args.stage == "probe":
        result = _probe(work_dir)
    elif args.stage == "fit":
        _fit_lowres(work_dir)
        handoff = _handoff(work_dir)
        if load_json(work_dir / "prepare_report.json")["planned"]:
            save_json(_probe(work_dir, _CASCADE), work_dir / "probe-cascade_report.json")
        result = _fit_cascade(work_dir, handoff)
        report_name = "training_report.json"
    elif args.stage == "fit-lowres":
        result = _fit_lowres(work_dir)
    elif args.stage == "handoff":
        result = _handoff(work_dir)
    elif args.stage == "probe-cascade":
        result = _probe(work_dir, _CASCADE)
    elif args.stage == "fit-cascade":
        result = _fit_cascade(work_dir, load_json(work_dir / "handoff_report.json"))
        report_name = "training_report.json"
    else:
        result = _predict(work_dir)
    report = work_dir / report_name
    save_json(result, report)
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
