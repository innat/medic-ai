"""Verify interrupted training and source-space export on real 3D NIfTI datasets."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import keras
import nibabel as nib
import numpy as np

from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import _array_digest
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _MODALITIES,
    _REGIONS,
    _find_cases,
    _read_json,
    _write_json,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_thick_slice import (
    _prepare_cases as _prepare_prostate,
)
from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    PerFoldFactory,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.planning.planners import patch_topology
from medicai.trainers.nnunet.training.checkpoints import read_backup_epoch
from medicai.trainers.nnunet.transforms.spatial.resampling import select_coarse_axis

_EPOCHS = 2
_UPDATES_PER_EPOCH = 2
_CONFIGURATION = "3d_fullres"


class _IntentionalInterruption(RuntimeError):
    """Stop after the epoch backup commits, not in the middle of a batch."""


def _training_state(model: keras.Model) -> dict:
    return {
        "updates": int(keras.ops.convert_to_numpy(model.optimizer.iterations)),
        "optimizer": [
            _array_digest(keras.ops.convert_to_numpy(var)) for var in model.optimizer.variables
        ],
        "weights": [_array_digest(weight) for weight in model.get_weights()],
    }


class _ObserveEpoch(keras.callbacks.Callback):
    def __init__(self, *, interrupt: bool) -> None:
        super().__init__()
        self.interrupt = interrupt
        self.epochs = []
        self.learning_rates = []
        self.initial_state = None
        self.final_state = None

    def on_train_begin(self, logs=None):
        self.initial_state = _training_state(self.model)

    def on_epoch_begin(self, epoch, logs=None):
        self.epochs.append(epoch)
        self.learning_rates.append(
            float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        )

    def on_epoch_end(self, epoch, logs=None):
        self.final_state = _training_state(self.model)
        if self.interrupt:
            raise _IntentionalInterruption("Stopped after the first saved epoch.")


def _train(pipeline: nnUNetPipeline, manifest: DatasetManifest, audit: _ObserveEpoch) -> dict:
    case_ids = [case.id for case in manifest.cases]
    splits = [
        {"val": [case], "train": [other for other in case_ids if other != case]}
        for case in case_ids
    ]
    pipeline.compile(jit_compile=keras.config.backend() == "jax")
    with patch.multiple(
        pipeline_module,
        _DEFAULT_STEPS_PER_EPOCH=_UPDATES_PER_EPOCH,
        _DEFAULT_VALIDATION_STEPS=1,
        _DEFAULT_NUM_THREADS=1,
    ):
        return pipeline.fit(
            fold=0,
            epochs=_EPOCHS,
            cross_validation=CrossValidationConfig(splits=splits),
            resume=True,
            callbacks=[PerFoldFactory(lambda: audit)],
            verbose=0,
        )


def _prepare_brats(dataset_root: Path) -> tuple[DatasetManifest, list[Path]]:
    cases = [
        CaseRecord(case_id, **paths) for case_id, paths in _find_cases(dataset_root, 3).items()
    ]
    references = [Path(case.image_paths[0]) for case in cases]
    for reference in references:
        spacing = nib.load(reference).header.get_zooms()[:3]
        np.testing.assert_allclose(spacing, spacing[0], rtol=1e-4)
    task = TaskSpec(
        list(_MODALITIES),
        {"background": 0, "core": 1, "edema": 2, "enhancing": 4},
        regions=_REGIONS,
        regions_class_order=[2, 1, 4],
    )
    return DatasetManifest(task=task, cases=cases, name="BraTSIsotropicResume"), references


def _start(dataset_root: Path, work_dir: Path, dataset: str) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    if any(work_dir.iterdir()):
        raise ValueError(f"Use an empty work directory: {work_dir}.")
    if dataset == "brats":
        manifest, references = _prepare_brats(dataset_root)
    else:
        modalities = work_dir / "modality_volumes"
        modalities.mkdir()
        manifest, references = _prepare_prostate(dataset_root, modalities)
    pipeline = nnUNetPipeline(work_dir)
    manifest.to_json(pipeline.manifest_file)
    pipeline.analyze().raise_if_errors()
    plan = pipeline.plan()
    pipeline.set_configuration(_CONFIGURATION)
    cfg = plan.get_configuration(_CONFIGURATION)
    reference = nib.load(references[0])
    source_spacing = [float(spacing) for spacing in reference.header.get_zooms()[:3]]
    reader_spacing = source_spacing[::-1]
    planned_source_spacing = [reader_spacing[axis] for axis in plan.transpose_forward]
    coarse_axis = (
        select_coarse_axis(planned_source_spacing, cfg.target_spacing)
        if plan.uses_separate_coarse_axis(_CONFIGURATION)
        else None
    )
    assert (coarse_axis is not None) == (dataset == "prostate")
    # Keep the real target spacing and axis order; only bound the training geometry.
    cfg.patch_size = [16 if axis == coarse_axis else 64 for axis in range(3)]
    cfg.pool_op_kernel_sizes, cfg.conv_kernel_sizes = patch_topology(
        cfg.patch_size, cfg.target_spacing
    )
    cfg.n_pooling = len(cfg.pool_op_kernel_sizes)
    cfg.base_filters, cfg.max_filters, cfg.batch_size = 2, 8, 1
    plan.selected_configuration = _CONFIGURATION
    plan.to_json(pipeline.plan_path)
    pipeline.preprocess(configurations=_CONFIGURATION, num_workers=1)

    audit = _ObserveEpoch(interrupt=True)
    try:
        _train(pipeline, manifest, audit)
    except _IntentionalInterruption:
        pass
    else:
        raise RuntimeError("The smoke run did not interrupt at the epoch boundary.")

    (backup,) = pipeline.output_path.rglob("training_backup")
    assert read_backup_epoch(backup, _EPOCHS) == 1
    assert audit.epochs == [0] and audit.final_state["updates"] == _UPDATES_PER_EPOCH
    return {
        "pid": os.getpid(),
        "backend": keras.config.backend(),
        "dataset": dataset,
        "held_out_case": manifest.cases[0].id,
        "reference": str(references[0]),
        "source_shape_xyz": reference.shape[:3],
        "source_spacing_xyz": source_spacing,
        "target_spacing": cfg.target_spacing,
        "transpose_forward": plan.transpose_forward,
        "effective_coarse_axis": coarse_axis,
        "backup_epoch": 1,
        "optimizer_updates": audit.final_state["updates"],
        "learning_rate": audit.learning_rates[0],
        "saved_state": audit.final_state,
    }


def _resume(work_dir: Path) -> dict:
    interrupted = _read_json(work_dir / "start.json")
    pipeline = nnUNetPipeline(work_dir)
    backups = list(pipeline.output_path.rglob("training_backup"))
    if len(backups) != 1 or read_backup_epoch(backups[0], _EPOCHS) != 1:
        raise ValueError("Resume requires the epoch-1 backup from the start phase.")
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    cache = pipeline.preprocess(configurations=_CONFIGURATION, num_workers=1)["configurations"][
        _CONFIGURATION
    ]
    assert not cache["processed_cases"]
    assert set(cache["skipped_cases"]) == {case.id for case in manifest.cases}

    audit = _ObserveEpoch(interrupt=False)
    history = _train(pipeline, manifest, audit)
    assert audit.initial_state == interrupted["saved_state"]
    assert audit.epochs == [1] and audit.final_state["updates"] == _EPOCHS * _UPDATES_PER_EPOCH
    expected_lr = interrupted["learning_rate"] * 0.5**0.9
    np.testing.assert_allclose(audit.learning_rates, [expected_lr], rtol=1e-6)
    assert len(history["loss"]) == 1 and np.isfinite([*history["loss"], *history["val_loss"]]).all()
    assert not list(pipeline.output_path.rglob("training_backup"))
    return {
        "pid": os.getpid(),
        "resumed_epoch_index": audit.epochs[0],
        "restored_weights_and_optimizer_exactly": True,
        "reused_cases": cache["skipped_cases"],
        "optimizer_updates": audit.final_state["updates"],
        "learning_rate": audit.learning_rates[0],
    }


def _export(work_dir: Path) -> dict:
    interrupted = _read_json(work_dir / "start.json")
    _read_json(work_dir / "resume.json")
    pipeline = nnUNetPipeline(work_dir)
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    held_out = next(case for case in manifest.cases if case.id == interrupted["held_out_case"])
    reference = nib.load(interrupted["reference"])
    scores_path = work_dir / "held_out_probabilities.npz"
    path = pipeline.predict(
        held_out.image,
        work_dir / "held_out_prediction.nii.gz",
        folds=0,
        checkpoint="final",
        probabilities_path=scores_path,
        tta=[],
        overlap=0.25,
    )
    prediction = nib.load(path)
    assert prediction.shape == reference.shape[:3]
    np.testing.assert_allclose(prediction.affine, reference.affine, rtol=0, atol=1e-5)
    task = manifest.task
    region_based = task.task_type == "region_based"
    channels = (
        list(task.regions)
        if region_based
        else sorted(task.class_names, key=task.class_names.__getitem__)
    )
    with np.load(scores_path, allow_pickle=False) as archive:
        scores = archive["probabilities"]
        assert scores.shape == (*reference.shape[:3], len(channels))
        assert archive["channel_names"].tolist() == channels
        assert np.isfinite(scores).all()
        assert scores.min() >= -1e-6 and scores.max() <= 1 + 1e-6
        np.testing.assert_allclose(archive["affine"], reference.affine, rtol=0, atol=1e-5)
        if region_based:
            decoded = np.zeros(prediction.shape, dtype=np.int32)
            for index, label_id in enumerate(task.regions_class_order):
                decoded[scores[..., index] > 0.5] = label_id
        else:
            np.testing.assert_allclose(scores.sum(axis=-1), 1, atol=1e-4)
            decoded = scores.argmax(axis=-1)
        np.testing.assert_array_equal(np.asanyarray(prediction.dataobj), decoded)
    return {
        "pid": os.getpid(),
        "case": held_out.id,
        "exported_shape_xyz": prediction.shape,
        "exported_probability_channels": scores.shape[-1],
        "channel_names": channels,
        "source_affine_verified": True,
    }


def main() -> None:
    """Run each stage in a separate process; the workspace holds its evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("start", "resume", "export"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("prostate", "brats"), default="prostate")
    parser.add_argument("--dataset-root", type=Path, help="MSD Task05 or BraTS2020 root for start.")
    args = parser.parse_args()
    work_dir = args.work_dir.resolve()
    keras.utils.set_random_seed(12345)
    if args.phase == "start":
        if args.dataset_root is None:
            parser.error("start requires --dataset-root")
        result = _start(args.dataset_root.resolve(), work_dir, args.dataset)
    elif args.phase == "resume":
        result = _resume(work_dir)
    else:
        result = _export(work_dir)
    report = work_dir / f"{args.phase}.json"
    _write_json(report, result)
    print(f"{args.phase} passed: {report}")


if __name__ == "__main__":
    main()
