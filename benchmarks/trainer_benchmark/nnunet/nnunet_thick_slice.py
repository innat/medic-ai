"""Run a bounded nnU-Net 3D workflow on real MSD Task05 prostate scans."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import keras
import nibabel as nib
import numpy as np

from benchmarks.trainer_benchmark.nnunet.recipes import comparison_plan
from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.planning.planners import patch_topology

_CONFIGURATION = "3d_fullres"


def _prepare_cases(
    root: Path, work_dir: Path, count: int = 3
) -> tuple[DatasetManifest, list[Path]]:
    metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    modalities = [metadata["modality"][key] for key in sorted(metadata["modality"], key=int)]
    labels = {name: int(class_id) for class_id, name in metadata["labels"].items()}
    task = TaskSpec("multi_class", modalities, labels)
    cases, references = [], []
    for pair in sorted(metadata["training"], key=lambda item: item["image"]):
        image_path, label_path = root / pair["image"], root / pair["label"]
        image = nib.load(image_path)
        spacing = image.header.get_zooms()[:3]
        if max(spacing) <= 3 * min(spacing) or spacing.count(max(spacing)) != 1:
            continue
        if image.ndim != 4 or image.shape[-1] != len(modalities):
            raise ValueError(f"Unexpected packed modality shape {image.shape} for {image_path}.")
        case_id = image_path.name.removesuffix(".nii.gz")
        paths = []
        for index in range(len(modalities)):
            path = work_dir / f"{case_id}_{index:04d}.nii.gz"
            nib.save(nib.Nifti1Image(image.dataobj[..., index], image.affine, image.header), path)
            paths.append(path)
        cases.append(CaseRecord(case_id, paths, label_path))
        references.append(image_path)
        if len(cases) == count:
            break
    if len(cases) != count:
        raise ValueError(
            f"The audit requires {count} labeled scans with a unique thick-slice axis."
        )
    return DatasetManifest(task=task, cases=cases, name="MSDTask05ThickSlice"), references


def _check_resampled_cache(
    cache: Path, images: np.ndarray, labels: np.ndarray, coarse_axis: int, image_resampling: str
) -> tuple[tuple[int, ...], float | None]:
    with np.load(cache, allow_pickle=False) as resampled:
        actual_image, actual_label = resampled["image"], resampled["label"]
    if image_resampling == "linear":
        np.testing.assert_array_equal(actual_image, images.repeat(2, axis=coarse_axis))
        np.testing.assert_array_equal(actual_label, labels.repeat(2, axis=coarse_axis))
        return actual_image.shape, None

    from skimage.transform import resize

    planes = np.moveaxis(actual_image, coarse_axis, 0)
    label_planes = np.moveaxis(actual_label, coarse_axis, 0)
    np.testing.assert_array_equal(planes[::2], planes[1::2])
    np.testing.assert_array_equal(label_planes[::2], label_planes[1::2])
    assert np.isin(np.unique(actual_label), np.unique(labels)).all()
    error = 0.0
    for source, actual in zip(np.moveaxis(images, coarse_axis, 0), planes[::2], strict=True):
        for channel in range(source.shape[-1]):
            expected = resize(
                source[..., channel], actual.shape[:2], order=3, mode="edge", anti_aliasing=False
            )
            np.testing.assert_allclose(actual[..., channel], expected, atol=8e-6, rtol=6e-6)
            error = max(error, float(np.max(np.abs(actual[..., channel] - expected))))
    return actual_image.shape, error


def _run(dataset_root: Path, work_dir: Path, image_resampling: str = "linear") -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    if any(work_dir.iterdir()):
        raise ValueError(f"Use an empty work directory: {work_dir}.")
    raw = work_dir / "modality_volumes"
    raw.mkdir()
    manifest, references = _prepare_cases(dataset_root, raw)
    pipeline = nnUNetPipeline(work_dir)
    manifest.to_json(pipeline.manifest_file)
    pipeline.analyze().raise_if_errors()
    plan = comparison_plan(pipeline, image_resampling)
    pipeline.set_configuration(_CONFIGURATION)
    network = plan.get_configuration(_CONFIGURATION)
    assert plan.uses_separate_coarse_axis(_CONFIGURATION)
    plan_defaults = network.to_dict()

    held_out = manifest.cases[0]
    reference = nib.load(references[0])
    # NIfTI readers reverse the three spatial axes before the planning permutation.
    reader_spacing = reference.header.get_zooms()[:3][::-1]
    source_spacing = [float(reader_spacing[axis]) for axis in plan.transpose_forward]
    coarse_axis = source_spacing.index(max(source_spacing))
    cache = pipeline.preprocessed_dir / _CONFIGURATION / f"{held_out.id}.npz"
    network.target_spacing = source_spacing.copy()
    plan.to_json(pipeline.plan_path)
    pipeline.preprocess(configurations=_CONFIGURATION, num_workers=1)
    with np.load(cache, allow_pickle=False) as original:
        images, labels = original["image"], original["label"]

    # Keep the coarse-axis check exact and exercise in-plane splines when selected.
    network.target_spacing[coarse_axis] /= 2
    if image_resampling == "cubic_spline":
        for axis in range(3):
            if axis != coarse_axis:
                network.target_spacing[axis] *= 1.25
    network.patch_size = [16 if axis == coarse_axis else 64 for axis in range(3)]
    strides, kernels = patch_topology(network.patch_size, network.target_spacing)
    network.pool_op_kernel_sizes = strides
    network.conv_kernel_sizes = kernels
    network.n_pooling = len(strides)
    network.base_filters, network.max_filters = 4, 16
    network.batch_size = 2
    plan.to_json(pipeline.plan_path)
    preprocessing = pipeline.preprocess(configurations=_CONFIGURATION, num_workers=1)
    assert held_out.id in preprocessing["configurations"][_CONFIGURATION]["processed_cases"]
    resampled_shape, spline_error = _check_resampled_cache(
        cache, images, labels, coarse_axis, image_resampling
    )

    splits = [
        {"val": [case.id], "train": [other.id for other in manifest.cases if other.id != case.id]}
        for case in manifest.cases
    ]
    cv = CrossValidationConfig(splits=splits)
    pipeline.compile(jit_compile=keras.config.backend() == "jax")
    started = perf_counter()
    with patch.multiple(pipeline_module, _DEFAULT_STEPS_PER_EPOCH=2, _DEFAULT_VALIDATION_STEPS=1):
        history = pipeline.fit(fold=0, cross_validation=cv, epochs=1, verbose=2)
    fit_seconds = perf_counter() - started
    assert np.isfinite(history["loss"]).all() and np.isfinite(history["val_loss"]).all()

    reopened = nnUNetPipeline(work_dir)
    reopened.set_configuration(_CONFIGURATION)
    scores_path = work_dir / "held_out_probabilities.npz"
    prediction_path = reopened.predict(
        held_out.image,
        work_dir / "held_out_prediction.nii.gz",
        checkpoint="final",
        probabilities_path=scores_path,
        tta=[],
        overlap=0.25,
    )
    prediction = nib.load(prediction_path)
    assert prediction.shape == reference.shape[:3]
    np.testing.assert_allclose(prediction.affine, reference.affine, rtol=0, atol=1e-5)
    decoded = np.asanyarray(prediction.dataobj)
    n_classes = len(manifest.task.class_names)
    with np.load(scores_path, allow_pickle=False) as archive:
        scores = archive["probabilities"]
        assert scores.shape == (*reference.shape[:3], n_classes)
        assert np.isfinite(scores).all()
        assert scores.min() >= -1e-6 and scores.max() <= 1 + 1e-6
        np.testing.assert_allclose(scores.sum(axis=-1), 1, atol=1e-4)
        np.testing.assert_allclose(archive["affine"], reference.affine, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(decoded, scores.argmax(axis=-1))

    return {
        "backend": keras.config.backend(),
        "cases": [case.id for case in manifest.cases],
        "source_spacing_xyz": [float(value) for value in reference.header.get_zooms()[:3]],
        "transpose_forward": plan.transpose_forward,
        "coarse_axis_in_plan": coarse_axis,
        "default_target_spacing": plan_defaults["target_spacing"],
        "default_patch_size": plan_defaults["patch_size"],
        "smoke_target_spacing": network.target_spacing,
        "smoke_patch_size": network.patch_size,
        "original_cache_shape": images.shape,
        "resampled_cache_shape": resampled_shape,
        "image_resampling": image_resampling,
        "spline_max_abs_error_vs_skimage": spline_error,
        "thick_slice_image_and_label_match_exactly": True,
        "train_loss": float(history["loss"][0]),
        "validation_loss": float(history["val_loss"][0]),
        "fit_seconds": fit_seconds,
        "exported_shape_xyz": prediction.shape,
        "exported_probability_channels": n_classes,
        "exported_affine_verified": True,
    }


def main() -> None:
    """Verify cached resampling, a two-step fit, and held-out NIfTI export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--image-resampling", choices=("linear", "cubic_spline"), default="linear")
    args = parser.parse_args()
    keras.utils.set_random_seed(12345)
    report = _run(args.dataset_root.resolve(), args.work_dir.resolve(), args.image_resampling)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    (args.work_dir / "thick_slice_report.json").write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
