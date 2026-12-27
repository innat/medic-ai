"""Profile matched BraTS patch streams with and without intensity augmentation."""

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import jax
import keras
import nibabel as nib
import numpy as np
import psutil

from benchmarks.trainer_benchmark.nnunet.nnunet_cascade import (
    _CASE_IDS,
    _LABELS,
    _MODALITIES,
    _REGIONS,
    _case_root,
    _volume,
)
from benchmarks.trainer_benchmark.nnunet.recipes import SpatialOnlyPipeline, comparison_plan
from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.transforms.augmentation import AugmentationPipeline
from medicai.trainers.nnunet.utils.config import DatasetFingerprint

_CONFIGURATION = "3d_fullres"
_SEED = 12345


def _prepare(
    dataset_root: Path,
    work_dir: Path,
    force_masks: bool,
    *,
    task_type: str = "region_based",
    image_resampling: str = "linear",
    spacing_scale: float = 1.0,
) -> None:
    root = _case_root(dataset_root)
    pipeline = nnUNetPipeline(work_dir)
    task = TaskSpec(
        task_type,
        [m.upper() for m in _MODALITIES],
        _LABELS if task_type == "region_based" else {"background": 0, "tumor": 1},
        regions=_REGIONS if task_type == "region_based" else {},
        regions_class_order=[2, 1, 4] if task_type == "region_based" else None,
    )
    cases = []
    for case in _CASE_IDS[:3]:
        label = _volume(root, case, "seg")
        if task_type == "binary":
            source = nib.load(label)
            mask = (np.asanyarray(source.dataobj) != 0).astype(np.uint8)
            label = work_dir / "binary_labels" / f"{case}.nii.gz"
            label.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(mask, source.affine), label)
        cases.append(CaseRecord(case, [_volume(root, case, m) for m in _MODALITIES], label))
    DatasetManifest(task, cases, name="BraTSAugmentationProfile").to_json(pipeline.manifest_file)
    plan = comparison_plan(pipeline, image_resampling)
    if spacing_scale != 1.0:
        # Keep the topology fixed while exercising nonidentity resampling in each arm.
        plan.target_spacing = [step * spacing_scale for step in plan.target_spacing]
        for config in plan.configurations.values():
            config.target_spacing = [step * spacing_scale for step in config.target_spacing]
        plan.to_json(pipeline.plan_path)
    if force_masks:
        fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)
        fingerprint.use_mask_for_norm = {name: True for name in fingerprint.modalities}
        fingerprint.to_json(pipeline.fingerprint_path)
    pipeline.preprocess(configurations=_CONFIGURATION, num_workers=1)


def _matched_augmentor(enabled: bool):
    def create_augmentor(config, **kwargs):
        if not enabled:
            # Keep post-crop flipping identical even when the oversized patch has odd padding.
            config = replace(
                config,
                intensity_augmentation=True,
                prob_noise=0,
                prob_blur=0,
                prob_brightness=0,
                prob_contrast=0,
                prob_low_resolution=0,
                prob_inverted_gamma=0,
                prob_gamma=0,
            )
            kwargs["seed"] = _SEED
        return AugmentationPipeline(config, **kwargs)

    return create_augmentor


def _profile(work_dir: Path, enabled: bool, batches: int) -> dict:
    keras.utils.set_random_seed(_SEED)
    pipeline_class = nnUNetPipeline if enabled else SpatialOnlyPipeline
    pipeline = pipeline_class(work_dir)
    fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)

    with patch.object(pipeline_module, "AugmentationPipeline", _matched_augmentor(enabled)):
        dataset = pipeline.dataset(
            configuration=_CONFIGURATION,
            cross_validation=CrossValidationConfig(n_folds=3),
            num_threads=1,
            seed=_SEED,
        )
    process = psutil.Process()
    baseline = peak = process.memory_info().rss
    stop = Event()

    def sample_rss():
        nonlocal peak
        while not stop.wait(0.01):
            peak = max(peak, process.memory_info().rss)

    monitor = Thread(target=sample_rss, daemon=True)
    monitor.start()
    target_digest = hashlib.sha256()
    image_digest = hashlib.sha256()
    times = []
    try:
        started = perf_counter()
        stream = iter(dataset)
        for _ in range(batches):
            images, labels = next(stream)
            times.append(perf_counter() - started)
            if not np.isfinite(images).all():
                raise ValueError("Augmentation produced non-finite image values.")
            if isinstance(labels, dict):
                labels = labels["final"]
            target_digest.update(labels.tobytes())
            image_digest.update(images.tobytes())
            started = perf_counter()
    finally:
        stop.set()
        monitor.join()
    return {
        "backend": keras.config.backend(),
        "jax_version": jax.__version__,
        "intensity_augmentation": enabled,
        "mask_modalities": fingerprint.use_mask_for_norm,
        "batch_shape": images.shape,
        "batches": batches,
        "seed": _SEED,
        "reader_threads": 1,
        "first_batch_seconds": times[0],
        "warm_batch_seconds": times[1:],
        "median_warm_batch_seconds": median(times[1:]),
        "baseline_process_rss_bytes": baseline,
        "sampled_peak_process_rss_bytes": peak,
        "target_sha256": target_digest.hexdigest(),
        "image_sha256": image_digest.hexdigest(),
    }


def main() -> None:
    """Prepare the common cache once, then profile each recipe in a fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path, help="Prepare a shared BraTS cache and exit.")
    parser.add_argument(
        "--force-masks", action="store_true", help="Exercise mask restoration for all modalities."
    )
    parser.add_argument("--task", choices=("region_based", "binary"), default="region_based")
    parser.add_argument("--image-resampling", choices=("linear", "cubic_spline"), default="linear")
    parser.add_argument(
        "--spacing-scale",
        type=float,
        default=1.0,
        help="Scale planned spacing in both arms to exercise nonidentity resampling.",
    )
    parser.add_argument("--recipe", choices=("spatial", "intensity"), default="spatial")
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.dataset_root is not None:
        if not math.isfinite(args.spacing_scale) or args.spacing_scale <= 0:
            parser.error("--spacing-scale must be finite and positive.")
        _prepare(
            args.dataset_root,
            args.work_dir,
            args.force_masks,
            task_type=args.task,
            image_resampling=args.image_resampling,
            spacing_scale=args.spacing_scale,
        )
        return
    if args.output is None or not 2 <= args.batches <= 250:
        parser.error("Profiling requires --output and 2 to 250 batches.")
    report = _profile(args.work_dir, args.recipe == "intensity", args.batches)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
