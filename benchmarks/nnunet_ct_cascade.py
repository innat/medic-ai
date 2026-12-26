"""Verify the nnU-Net cascade on whole CT volumes, not segmentation quality."""

import argparse
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import keras
import nibabel as nib
import numpy as np

from benchmarks.nnunet_paired_brats import _read_json, _write_json
from medicai.trainers.nnunet import CrossValidationConfig, DatasetManifest, nnUNetPipeline
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.data.preprocessing.pipeline import _hash_source_file
from medicai.trainers.nnunet.planning.planners import _patch_topology
from medicai.trainers.nnunet.utils.config import (
    DatasetFingerprint,
    PreprocessedCaseProperties,
    nnUNetPlan,
)

_LOWRES = "3d_lowres"
_FULLRES = "3d_fullres"
_CASCADE = "3d_cascade_fullres"
_SMOKE_PATCH = [48, 96, 96]


def _empty_workspace(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Use an empty smoke-test workspace: {path}.")


def _train_fold(pipeline: nnUNetPipeline, fold: int, cv: CrossValidationConfig | None) -> None:
    print(f"Training {pipeline.configuration} fold {fold}", flush=True)
    with patch.multiple(
        pipeline_module,
        _DEFAULT_STEPS_PER_EPOCH=1,
        _DEFAULT_VALIDATION_STEPS=1,
        _DEFAULT_NUM_THREADS=1,
    ):
        history = pipeline.train(fold=fold, epochs=1, cross_validation=cv, verbose=0)
    for key in ("loss", "val_loss"):
        assert len(history[key]) == 1 and np.isfinite(history[key][0]), (key, history)


def _train(
    manifest_path: Path, audit_dir: Path, work_dir: Path, cache_from: Path | None = None
) -> dict:
    source = DatasetManifest.from_json(manifest_path)
    case_ids = [case.id for case in source.cases]
    plan = nnUNetPlan.from_json(audit_dir / "nnunet_plans.json")
    fingerprint = DatasetFingerprint.from_json(audit_dir / "dataset_fingerprint.json")
    audit = _read_json(audit_dir / "parity_report.json")
    if (
        len(case_ids) < 3
        or audit["cases"] != case_ids
        or fingerprint.n_cases != len(case_ids)
        or plan.dataset_name != source.name
        or source.modalities != ["CT"]
        or source.task.task_type != "binary"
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
    native_patches = {}
    for configuration in (_LOWRES, _FULLRES, _CASCADE):
        network = plan.get_configuration(configuration)
        native_patches[configuration] = network.patch_size
        network.patch_size = list(_SMOKE_PATCH)
        network.pool_op_kernel_sizes, network.conv_kernel_sizes = _patch_topology(
            network.patch_size, network.target_spacing
        )
        network.n_pooling = len(network.pool_op_kernel_sizes)
        network.kernel_size = network.conv_kernel_sizes[0]
        network.base_filters, network.max_filters, network.batch_size = 2, 8, 1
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

    a, b, unseen = source.cases[:3]
    cv = CrossValidationConfig(
        splits=[{"train": [b.id], "val": [a.id]}, {"train": [a.id], "val": [b.id]}]
    )
    pipeline.set_configuration(_LOWRES)
    pipeline.compile(jit_compile=keras.config.backend() == "jax")
    for fold in range(2):
        _train_fold(pipeline, fold, cv)

    pipeline = nnUNetPipeline(work_dir)
    print("Preparing out-of-fold low-resolution priors", flush=True)
    handoff = pipeline.prepare_cascade(checkpoint="final")
    assert {case_id: record["fold"] for case_id, record in handoff["cases"].items()} == {
        a.id: 0,
        b.id: 1,
    }
    for case_id, record in handoff["cases"].items():
        metadata = pipeline.preprocessed_dir / _FULLRES / plan.preprocessed_properties_dirname
        props = PreprocessedCaseProperties.from_json(metadata / f"{case_id}.json")
        with np.load(record["path"], allow_pickle=False) as archive:
            prior = archive["segmentation"]
            assert prior.shape == tuple(props.shape_after_resampling)
            assert np.issubdtype(prior.dtype, np.integer) and 0 <= prior.min() <= prior.max() <= 1

    pipeline.set_configuration(_CASCADE)
    preview, _ = next(iter(pipeline.dataset(split="validation", num_threads=1)))
    assert preview.shape == (1, *plan.get_configuration(_CASCADE).patch_size, 2)
    assert np.isin(preview[..., 1], (0, 1)).all()
    del preview
    pipeline.compile(jit_compile=keras.config.backend() == "jax")
    _train_fold(pipeline, 0, None)
    output = pipeline.output_path / plan.dataset_name / plan.network_type
    dependency = _read_json(output / _CASCADE / "fold_0/training_run.json")["run_metadata"][
        "cascade"
    ]
    assert dependency["splits"] == handoff["splits"]
    for fold in range(2):
        weights = output / _LOWRES / f"fold_{fold}/final_model.weights.h5"
        assert dependency["folds"][str(fold)] == _hash_source_file(weights)

    return {
        "planning_cases": len(case_ids),
        "train_cases": case_ids[:2],
        "predict_case": unseen.id,
        "predict_image": unseen.image_paths[0],
        "lowres_folds": handoff["splits"],
        "handoff": handoff["cases"],
        "lowres_checkpoint_hashes": dependency["folds"],
        "score_space": dependency["score_space"],
        "audited_patch_sizes": native_patches,
        "patch_sizes": {name: plan.configurations[name].patch_size for name in (_LOWRES, _CASCADE)},
        "preprocessing": cache_report,
    }


def _predict(work_dir: Path) -> dict:
    training = _read_json(work_dir / "training_report.json")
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
        mirroring=False,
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
    parser.add_argument("stage", choices=("train", "predict"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--audit-dir", type=Path, help="MedicAI side of the saved CT plan audit.")
    parser.add_argument(
        "--cache-from", type=Path, help="Optionally reuse a prior workspace's caches."
    )
    args = parser.parse_args()
    work_dir = args.work_dir.resolve()
    if args.stage == "train":
        if args.manifest is None or args.audit_dir is None:
            parser.error("train requires --manifest and --audit-dir.")
        result = _train(
            args.manifest.resolve(), args.audit_dir.resolve(), work_dir, args.cache_from
        )
    else:
        result = _predict(work_dir)
    report = work_dir / f"{args.stage if args.stage == 'predict' else 'training'}_report.json"
    _write_json(report, result)
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
