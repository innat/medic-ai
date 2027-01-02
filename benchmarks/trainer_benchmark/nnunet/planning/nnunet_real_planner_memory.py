"""Find patch and batch transitions on real nnU-Net dataset fingerprints."""

import argparse
import json
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from unittest.mock import patch

import keras
import numpy as np

from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_boundaries import (
    auxiliary_projection_elements,
    save_json,
)
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_full_fit import FitProgress
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    LABELS,
    cohort,
    stage_cases,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _profile_fit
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
from medicai.trainers.nnunet.preprocessing import hash_source_file
from medicai.trainers.nnunet.utils.config import DatasetFingerprint, nnUNetPlan

PRESETS = {
    "plain": planners.nnUNetPlanner,
    "resenc_m": planners.nnUNetPlannerResEncM,
}
DEFAULT_BUDGETS = tuple(tick / 8 for tick in range(32, 113))


def make_plan(
    fingerprint: DatasetFingerprint, preset: str, budget_gib: float, *, final_head_only: bool
) -> nnUNetPlan:
    """Build a benchmark plan without changing production planning or training heads."""
    activation_count = planners.patch_activation_count

    def estimate(patch_size, strides, output_channels, planning_preset):
        return activation_count(
            patch_size, strides, output_channels, planning_preset
        ) + auxiliary_projection_elements(patch_size, strides, output_channels)

    planner = PRESETS[preset](fingerprint, gpu_memory_gb=budget_gib)
    if final_head_only:
        return planner.plan()
    with patch.object(planners, "patch_activation_count", estimate):
        return planner.plan()


def compare_estimates(
    fingerprint: DatasetFingerprint, budgets: Sequence[float] = DEFAULT_BUDGETS
) -> dict:
    """Compare the default and final-head estimates on one fixed fingerprint."""
    if not budgets:
        raise ValueError("At least one benchmark budget is required.")
    configuration = {2: "2d", 3: "3d_fullres"}[fingerprint.spatial_dims]
    results = {}
    for preset in PRESETS:
        rows = []
        for budget in sorted(set(budgets)):
            row = {"budget_gib": budget}
            for name in ("current", "final_head"):
                plan = make_plan(fingerprint, preset, budget, final_head_only=name == "final_head")
                network = plan.get_configuration(configuration)
                row[name] = {
                    "patch_size": list(network.patch_size),
                    "batch_size": network.batch_size,
                    "use_cascade": plan.use_cascade,
                }
            row["changed"] = [
                field
                for field in row["current"]
                if row["current"][field] != row["final_head"][field]
            ]
            rows.append(row)
        fit_changes = [
            row for row in rows if {"patch_size", "batch_size"}.intersection(row["changed"])
        ]

        def distance_from_default(row):
            return abs(row["budget_gib"] - 8.0), row["budget_gib"]

        results[preset] = {
            "sampled_budgets": rows,
            "default_nearest": min(rows, key=distance_from_default),
            "nearest_fit_change": (
                min(fit_changes, key=distance_from_default) if fit_changes else None
            ),
        }

    return {
        "dataset": fingerprint.dataset_name,
        "source_signature": fingerprint.source_signature,
        "n_cases": fingerprint.n_cases,
        "spatial_dims": fingerprint.spatial_dims,
        "input_channels": len(fingerprint.modalities),
        "output_channels": fingerprint.output_channels,
        "median_cropped_shape": fingerprint.median_size,
        "median_spacing": fingerprint.median_spacing,
        "configuration": configuration,
        "presets": results,
    }


def drive_manifest(dataset_root: Path, destination: Path) -> DatasetManifest:
    """Stage the 20 labeled DRIVE training images without resizing or changing colors."""
    from PIL import Image

    (images,) = dataset_root.glob("**/DRIVE/training/images")
    destination.mkdir(parents=True, exist_ok=True)
    cases = []
    for index in range(21, 41):
        case_id = f"{index:02d}"
        with Image.open(images / f"{case_id}_training.tif") as source:
            image = np.asarray(source.convert("RGB"))
        with Image.open(images.parent / "1st_manual" / f"{case_id}_manual1.gif") as source:
            mask = np.asarray(source.convert("L"))
        if image.shape[:-1] != mask.shape or not np.isin(mask, (0, 255)).all():
            raise ValueError(f"DRIVE case {case_id} must have a matching binary mask.")
        image_path = destination / f"{case_id}_image.npy"
        label_path = destination / f"{case_id}_label.npy"
        np.save(image_path, image, allow_pickle=False)
        np.save(label_path, (mask > 0).astype(np.uint8), allow_pickle=False)
        cases.append(CaseRecord(f"drive_{case_id}", str(image_path), str(label_path)))
    return DatasetManifest(
        name="DRIVEPlannerMemory",
        task=TaskSpec(["R", "G", "B"], {"background": 0, "vessel": 1}),
        cases=cases,
        input_layout={"image": "HWC", "label": "HW"},
        spatial_dims=2,
    )


def prepare_real_data(
    dataset: str, dataset_root: Path, work: Path, budgets: Sequence[float]
) -> dict:
    """Fingerprint real images and prepare one shared cache and plan files for GPU fits."""
    base = nnUNetPipeline(work / "shared")
    if dataset == "drive":
        manifest = drive_manifest(dataset_root, base.input_path / "raw")
        split = {"n_folds": 5}
    else:
        cases, folds = cohort(dataset_root)
        cases = stage_cases(cases, base.input_path / "raw")
        manifest = DatasetManifest(
            name="ACDCPlannerMemory",
            task=TaskSpec(["cineMRI"], LABELS),
            cases=[CaseRecord(key, case["image"], case["label"]) for key, case in cases.items()],
        )
        split = {"splits": folds, "groups": {key: case["patient"] for key, case in cases.items()}}

    manifest.to_json(base.manifest_file)
    analysis = base.analyze()
    analysis.raise_if_errors()
    fingerprint = analysis.fingerprint
    fingerprint.to_json(base.fingerprint_path)
    comparison = compare_estimates(fingerprint, budgets)
    configuration = comparison["configuration"]
    baseline = make_plan(fingerprint, "plain", 8.0, final_head_only=False)
    baseline.selected_configuration = configuration
    baseline.to_json(base.plan_path)
    arms = {}
    for preset, results in comparison["presets"].items():
        candidate = results["nearest_fit_change"]
        budget = candidate["budget_gib"] if candidate else 8.0
        if not candidate and dataset == "drive" and preset == "resenc_m":
            # If both estimates agree, one native-2D fit is sufficient as a smoke test.
            continue
        for estimate in ("current", "final_head") if candidate else ("current",):
            arm = f"{preset}_{estimate}"
            plan = make_plan(fingerprint, preset, budget, final_head_only=estimate == "final_head")
            plan.selected_configuration = configuration
            network = plan.get_configuration(configuration)
            if (
                plan.transpose_forward != baseline.transpose_forward
                or network.target_spacing
                != baseline.get_configuration(configuration).target_spacing
            ):
                raise ValueError("Fit arms must use the same preprocessing geometry.")
            path = work / arm / "nnunet_plans.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            plan.to_json(path)
            arms[arm] = {"budget_gib": budget, "network": network.to_dict()}

    base.preprocess(configurations=configuration, num_workers=1)
    fixture = {
        **comparison,
        "split": split,
        "arms": arms,
        "cache_sha256": {
            path.stem: hash_source_file(path)
            for path in sorted((base.preprocessed_dir / configuration).glob("*.npz"))
        },
    }
    save_json(base.input_path / "fixture.json", fixture)
    return fixture


def fit_real_plan(work: Path, arm: str, *, steps: int, device: str) -> dict:
    """Measure an isolated fit with the production loader and default augmentation."""
    base = work / "shared"
    fixture = json.loads((base / "fixture.json").read_text(encoding="utf-8"))
    keras.utils.set_random_seed(57)
    gpu = device == "gpu"
    if gpu and not keras.distribution.list_devices("gpu"):
        raise RuntimeError("No GPU is visible to Keras.")
    keras.mixed_precision.set_global_policy("mixed_float16" if gpu else "float32")
    pipeline = nnUNetPipeline(work / arm, manifest_file=base / "manifest.json")
    pipeline.fingerprint_path = base / "dataset_fingerprint.json"
    pipeline.preprocessed_dir = base / "preprocessed"
    pipeline.set_configuration(fixture["configuration"])
    observed = {}
    build_datasets = pipeline._build_datasets
    build_pygrain_dataset = pipeline_module.build_pygrain_dataset

    def observe(*args, **kwargs):
        datasets = build_datasets(*args, **kwargs)
        recipe = datasets[3].intensity_recipe
        if len((recipe or {}).get("stages", ())) != 7:
            raise ValueError("Expected the default seven-stage intensity recipe.")
        observed["augmentation"] = recipe
        observed["initial_patch_size"] = list(datasets[3].initial_patch_size)
        return datasets

    def observe_sampler(dataset, *args, **kwargs):
        if dataset.augment:
            observed["native_2d_batch_augmentation"] = dataset._batch_augmentor is not None
            if keras.config.backend() == "jax" and observed["native_2d_batch_augmentation"] != (
                fixture["spatial_dims"] == 2
            ):
                raise ValueError("The fit did not use the expected JAX augmentation path.")
        return build_pygrain_dataset(dataset, *args, **kwargs)

    rows, memory = [], {}
    with (
        keras.device("gpu:0" if gpu else "cpu"),
        patch.multiple(
            pipeline_module,
            _DEFAULT_STEPS_PER_EPOCH=steps,
            _DEFAULT_NUM_THREADS=4,
            build_pygrain_dataset=observe_sampler,
        ),
        patch.object(pipeline, "_build_datasets", observe),
        (
            _profile_fit(memory, sample_interval_seconds=0.02, monitor_host=True)
            if gpu
            else nullcontext()
        ),
    ):
        pipeline.compile(jit_compile=gpu)
        pipeline.fit(
            cross_validation=CrossValidationConfig(**fixture["split"]),
            epochs=3,
            validation_steps=2,
            callbacks=[PerFoldFactory(lambda: FitProgress(rows))],
            verbose=2,
        )
    if len(rows) != 3 or any(
        row["batches"] != steps or row["loss"] is None or row["val_loss"] is None for row in rows
    ):
        raise RuntimeError(
            "Expected three complete epochs with finite training and validation loss."
        )
    if any(not row["optimizer_updates"] for row in rows[1:]):
        raise RuntimeError("Expected optimizer updates in both warm epochs.")
    return {
        **fixture["arms"][arm],
        **observed,
        "dataset": fixture["dataset"],
        "configuration": fixture["configuration"],
        "source_signature": fixture["source_signature"],
        "cache_sha256": fixture["cache_sha256"],
        "keras": keras.__version__,
        "backend": keras.config.backend(),
        "epochs": rows,
        "memory": memory,
        "median_warm_epoch_s": median(row["elapsed_s"] for row in rows[1:]),
    }


def main() -> None:
    """Run a saved-fingerprint sweep, real-data prep or an isolated fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--fingerprint", type=Path, help="MedicAI dataset_fingerprint.json.")
    inputs.add_argument("--acdc-report", type=Path, help="Saved MedicAI paired ACDC report.")
    inputs.add_argument("--prepare", choices=("acdc", "drive"))
    inputs.add_argument("--fit-arm")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--budgets", type=float, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.prepare or args.fit_arm:
        if args.work is None or (args.prepare and args.dataset_root is None) or args.steps < 1:
            parser.error(
                "Preparation requires --work and --dataset-root; fits need positive steps."
            )
        if args.prepare:
            with keras.device("cpu"):
                result = prepare_real_data(args.prepare, args.dataset_root, args.work, args.budgets)
        else:
            result = fit_real_plan(args.work, args.fit_arm, steps=args.steps, device=args.device)
        save_json(args.output, result)
        return
    if args.acdc_report:
        report = json.loads(args.acdc_report.read_text(encoding="utf-8"))
        fingerprint = DatasetFingerprint(**report["fingerprint"]["raw"])
    else:
        fingerprint = DatasetFingerprint.from_json(args.fingerprint)
    save_json(args.output, compare_estimates(fingerprint, args.budgets))


if __name__ == "__main__":
    main()
