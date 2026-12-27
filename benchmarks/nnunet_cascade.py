"""Verify the MedicAI cascade on three BraTS2020 training cases and one new case."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import jax
import keras
import nibabel as nib
import numpy as np

from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    PerFoldFactory,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.planning import planners

_CASE_IDS = [f"BraTS20_Training_{i:03d}" for i in range(1, 5)]
_MODALITIES = ("t1", "t1ce", "t2", "flair")
_LABELS = {"background": 0, "necrotic_core": 1, "edema": 2, "enhancing_tumor": 4}
_REGIONS = {"whole_tumor": [1, 2, 4], "tumor_core": [1, 4], "enhancing_tumor": [4]}


def _case_root(dataset_root: Path) -> Path:
    candidates = {
        path.parent
        for path in dataset_root.rglob(_CASE_IDS[0])
        if path.is_dir() and all((path.parent / case).is_dir() for case in _CASE_IDS)
    }
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one BraTS2020 data directory under {dataset_root}: {candidates}."
        )
    return candidates.pop()


def _volume(root: Path, case_id: str, suffix: str) -> Path:
    for extension in (".nii", ".nii.gz"):
        path = root / case_id / f"{case_id}_{suffix}{extension}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {case_id}_{suffix}.nii[.gz] under {root}.")


def _verify_export(reference_path: Path, segmentation_path: Path, archive_path: Path) -> dict:
    reference = nib.load(reference_path)
    segmentation = nib.load(segmentation_path)
    assert segmentation.shape == reference.shape
    np.testing.assert_allclose(segmentation.affine, reference.affine, rtol=0, atol=1e-5)
    labels = set(np.unique(np.asanyarray(segmentation.dataobj)).tolist())
    assert labels <= set(_LABELS.values()), labels
    with np.load(archive_path, allow_pickle=False) as archive:
        probabilities = archive["probabilities"]
        assert probabilities.shape == (*reference.shape, len(_REGIONS))
        assert archive["channel_names"].tolist() == list(_REGIONS)
        assert np.isfinite(probabilities).all()
        assert probabilities.min() >= -1e-6 and probabilities.max() <= 1 + 1e-6
        np.testing.assert_allclose(archive["affine"], reference.affine, rtol=0, atol=1e-5)
    return {
        "shape": list(reference.shape),
        "labels": sorted(labels),
        "region_channels": list(_REGIONS),
        "segmentation": str(segmentation_path),
        "probabilities": str(archive_path),
    }


class _FoldAudit(keras.callbacks.Callback):
    def __init__(self, metrics):
        super().__init__()
        self.metrics = metrics

    def on_train_begin(self, logs=None):
        self.metrics["initial_optimizer_iteration"] = int(
            keras.ops.convert_to_numpy(self.model.optimizer.iterations)
        )

    def on_train_batch_end(self, batch, logs=None):
        self.metrics["training_batches"] += 1

    def on_test_batch_end(self, batch, logs=None):
        self.metrics["validation_batches"] += 1


def _fit_fold(pipeline, fold, cv, train_batches, validation_batches):
    audit = {"training_batches": 0, "validation_batches": 0}
    started = perf_counter()
    history = pipeline.fit(
        fold=fold,
        cross_validation=cv,
        epochs=1,
        verbose=2,
        callbacks=[PerFoldFactory(lambda: _FoldAudit(audit))],
    )
    assert audit["initial_optimizer_iteration"] == 0, audit
    assert (audit["training_batches"], audit["validation_batches"]) == (
        train_batches,
        validation_batches,
    ), audit
    for key in ("loss", "val_loss"):
        assert len(history[key]) == 1 and np.isfinite(history[key][0]), history
        audit[key] = float(history[key][0])
    return {"fold": fold, "fit_seconds": perf_counter() - started, **audit}


def _run(dataset_root, work_dir, device, smoke):
    root = _case_root(dataset_root)
    work_dir.mkdir(parents=True, exist_ok=True)
    if any(work_dir.iterdir()):
        raise ValueError(f"Use an empty work directory for this verification: {work_dir}.")
    train_ids = _CASE_IDS[:3]
    task = TaskSpec(
        "region_based",
        ["T1", "T1ce", "T2", "FLAIR"],
        _LABELS,
        regions=_REGIONS,
        regions_class_order=[2, 1, 4],
    )
    manifest = DatasetManifest(
        name="BraTS2020Cascade",
        task=task,
        cases=[
            CaseRecord(
                case, [_volume(root, case, mod) for mod in _MODALITIES], _volume(root, case, "seg")
            )
            for case in train_ids
        ],
    )
    pipeline = nnUNetPipeline(work_dir)
    manifest.to_json(pipeline.manifest_file)
    plan = pipeline.plan()
    forced = "3d_cascade_fullres" not in plan.configurations
    if forced:
        # Exercise the workflow even if coverage does not justify a cascade here.
        def smoke_lowres(fingerprint, fullres, _shape, *, gpu_gb, mixed_precision, preset):
            spacing = [step * 2 for step in fullres.target_spacing]
            return planners.plan_unet(
                fingerprint,
                planners.resampled_median_shape(fingerprint, spacing),
                spacing,
                spatial_dims=3,
                max_voxels=64**3,
                gpu_gb=gpu_gb,
                mixed_precision=mixed_precision,
                preset=preset,
            )

        with patch.object(planners, "plan_lowres", smoke_lowres):
            plan = pipeline.plan()
    networks = {name: plan.get_configuration(name) for name in ("3d_lowres", "3d_cascade_fullres")}
    if any(network.output_activation != "sigmoid" for network in networks.values()):
        raise ValueError(
            "BraTS regions require independent sigmoid outputs in both cascade stages."
        )
    train_batches = pipeline_module._DEFAULT_STEPS_PER_EPOCH
    validation_batches = pipeline_module._DEFAULT_VALIDATION_STEPS
    report = {
        "backend": "jax",
        "device": device.device_kind,
        "smoke": smoke,
        "precision": keras.mixed_precision.global_policy().name,
        "cascade_forced": forced,
        "training_cases": train_ids,
        "lowres_folds": [],
        "plans": {name: network.to_dict() for name, network in networks.items()},
    }

    def save():
        encoded = json.dumps(report, indent=2, allow_nan=False)
        (work_dir / "cascade_verification.json").write_text(encoded, encoding="utf-8")
        print(encoded, flush=True)

    save()
    pipeline.preprocess(configurations=["3d_lowres", "3d_fullres"], num_workers=1)
    cv = CrossValidationConfig(
        splits=[
            {"train": [case for case in train_ids if case != held_out], "val": [held_out]}
            for held_out in train_ids
        ]
    )
    pipeline.set_configuration("3d_lowres")
    pipeline.compile(jit_compile=device.platform == "gpu")
    for fold in range(len(train_ids)):
        report["lowres_folds"].append(
            _fit_fold(pipeline, fold, cv, train_batches, validation_batches)
        )
        save()

    started = perf_counter()
    inputs = pipeline.prepare_cascade(tta=[])
    expected = {case: fold for fold, case in enumerate(train_ids)}
    assert {case: info["fold"] for case, info in inputs["cases"].items()} == expected
    report["handoff"] = {"fold_by_case": expected, "seconds": perf_counter() - started}
    save()

    pipeline.set_configuration("3d_cascade_fullres")
    pipeline.compile(jit_compile=device.platform == "gpu")
    report["cascade_fold"] = _fit_fold(pipeline, 0, None, train_batches, validation_batches)
    save()

    reopened = nnUNetPipeline(work_dir)
    reopened.set_configuration("3d_cascade_fullres")
    validation = reopened.evaluate(fold=0, save_probabilities=True, tta=[])
    (held_out,) = validation["metric_per_case"]
    assert held_out["case_id"] == train_ids[0]
    report["held_out_export"] = _verify_export(
        Path(held_out["reference_file"]),
        Path(held_out["prediction_file"]),
        Path(held_out["probabilities_file"]),
    )
    save()

    case = _CASE_IDS[-1]
    images = [_volume(root, case, mod) for mod in _MODALITIES]
    archive = work_dir / "unseen_probabilities.npz"
    prediction = reopened.predict(
        images,
        work_dir / "unseen_segmentation.nii.gz",
        checkpoint="final",
        probabilities_path=archive,
        tta=[],
    )
    report["unseen_export"] = {"case_id": case, **_verify_export(images[0], prediction, archive)}
    report["jax_process_allocator_peak_bytes"] = (device.memory_stats() or {}).get(
        "peak_bytes_in_use"
    )
    save()


def main() -> None:
    """Run one normal epoch per low-resolution fold and one cascade epoch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working/medicai_cascade"))
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument(
        "--smoke", action="store_true", help="Run two training and one validation batch."
    )
    args = parser.parse_args()
    if keras.config.backend() != "jax":
        raise RuntimeError("This benchmark requires KERAS_BACKEND=jax.")
    device = jax.devices(args.device)[0]
    keras.utils.set_random_seed(12345)
    keras.mixed_precision.set_global_policy("mixed_float16" if args.device == "gpu" else "float32")
    schedule = (
        patch.multiple(pipeline_module, _DEFAULT_STEPS_PER_EPOCH=2, _DEFAULT_VALIDATION_STEPS=1)
        if args.smoke
        else nullcontext()
    )
    with jax.default_device(device), schedule:
        _run(args.dataset_root, args.work_dir, device, args.smoke)


if __name__ == "__main__":
    main()
