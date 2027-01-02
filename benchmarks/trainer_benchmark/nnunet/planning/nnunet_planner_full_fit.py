"""Exercise audited planner boundary sizes with the default augmentation and Grain fit."""

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import keras
import numpy as np

from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_boundaries import LABELS, save_json
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_fit_memory import (
    ARMS,
    PROFILES,
    network_pair,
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
from medicai.trainers.nnunet.preprocessing import hash_source_file
from medicai.trainers.nnunet.utils.config import nnUNetPlan

COHORT_SEED = 57


def make_cohort(root: Path, configuration: str, *, smoke: bool) -> tuple[DatasetManifest, str]:
    """Write the same deterministic volumetric MRI-like cases for both arms."""
    profile = PROFILES[configuration]
    shape = profile.shape
    if smoke:
        shape = (8, 32, 32) if configuration == "2d" else (28, 32, 32)
    root.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    cases = []
    grid = np.ogrid[tuple(slice(size) for size in shape)]
    for index in range(4):
        radius = sum(
            ((axis - size * (0.43 + 0.03 * index)) / (size * 0.32)) ** 2
            for axis, size in zip(grid, shape, strict=True)
        )
        mask = np.zeros(shape, dtype=np.uint8)
        mask[radius < 1.0] = 1
        mask[radius < 0.20] = 2
        image = np.random.default_rng(COHORT_SEED + index).standard_normal(shape, dtype=np.float32)
        image += 0.8 * mask
        case_id = f"case_{index:03}"
        image_path, label_path = (root / f"{case_id}_{kind}.npy" for kind in ("image", "label"))
        np.save(image_path, image, allow_pickle=False)
        np.save(label_path, mask, allow_pickle=False)
        for path in (image_path, label_path):
            digest.update(hash_source_file(path).encode("ascii"))
        cases.append(
            CaseRecord(
                case_id,
                str(image_path),
                str(label_path),
                input_layout="DHW",
                spacing=profile.spacing,
            )
        )
    return (
        DatasetManifest(
            name="PlannerBoundaryFullFit",
            task=TaskSpec(["MRI"], LABELS),
            cases=cases,
        ),
        digest.hexdigest(),
    )


def prepare_cohort(work: Path, configuration: str, *, smoke: bool) -> dict:
    """Preprocess a shared cohort through the real planned path, once per pair."""
    base = nnUNetPipeline(work / configuration / "shared")
    manifest, raw_digest = make_cohort(base.input_path / "raw", configuration, smoke=smoke)
    manifest.to_json(base.manifest_file)
    analysis = base.analyze()
    analysis.raise_if_errors()
    plan = base.plan()
    base.set_configuration(configuration)
    pair = network_pair(configuration, smoke=smoke)
    expected = pair[0].target_spacing
    if len(plan.transpose_forward) != 3 or not np.allclose(
        plan.get_configuration(configuration).target_spacing, expected
    ):
        raise ValueError("The shared cohort does not reproduce the boundary test spacing.")
    cache = base.preprocess(configurations=configuration, num_workers=1)
    record = {
        "smoke": smoke,
        "configuration": configuration,
        "source_spatial_dims": 3,
        "cropped_median_shape_dhw": analysis.fingerprint.median_size,
        "median_spacing_dhw": analysis.fingerprint.median_spacing,
        "shared_input_sha256": raw_digest,
        "cache_sha256": {
            case.id: hash_source_file(base.preprocessed_dir / configuration / f"{case.id}.npz")
            for case in manifest.cases
        },
        "preprocessing": cache,
    }
    save_json(base.input_path / "fixture.json", record)
    return record


def arm_pipeline(work: Path, arm: str, *, smoke: bool) -> tuple[nnUNetPipeline, dict]:
    """Give an arm its own plan and outputs while reading the common cache."""
    configuration, adjusted = ARMS[arm]
    base = work / configuration / "shared"
    fixture = json.loads((base / "fixture.json").read_text(encoding="utf-8"))
    if fixture["smoke"] != smoke:
        raise ValueError("The synthetic fixture and arm must use the same smoke setting.")
    runtime = nnUNetPipeline(work / configuration / arm, manifest_file=base / "manifest.json")
    runtime.preprocessed_dir = base / "preprocessed"
    runtime.fingerprint_path = base / "dataset_fingerprint.json"
    plan = nnUNetPlan.from_json(base / "nnunet_plans.json")
    selected = network_pair(configuration, smoke=smoke)[int(adjusted)]
    if configuration == "2d":
        plan.plan_2d = selected
    else:
        plan.plan_3d_fullres = selected
    # The resident comparison used the standalone loss (no low-resolution prior).
    plan.plan_3d_lowres = plan.plan_3d_cascade_fullres = None
    plan.use_cascade = False
    plan.selected_configuration = configuration
    plan.to_json(runtime.plan_path)
    runtime.set_configuration(configuration)
    return runtime, {**fixture, "network": selected.to_dict()}


class FitProgress(keras.callbacks.Callback):
    """Record actual updates and separate the first epoch from warm epochs."""

    def __init__(self, rows: list[dict]) -> None:
        super().__init__()
        self.rows = rows
        self.started = 0.0
        self.before = 0
        self.batches = 0

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        """Start timing a training epoch before its first batch."""
        self.started = perf_counter()
        self.before = int(keras.ops.convert_to_numpy(self.model.optimizer.iterations))
        self.batches = 0

    def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
        """Count consumed batches even when mixed precision skips an update."""
        self.batches += 1

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        """Read completed updates and loss after validation."""
        loss, val_loss = (float(logs[name]) for name in ("loss", "val_loss"))
        self.rows.append(
            {
                "epoch": epoch,
                "elapsed_s": perf_counter() - self.started,
                "batches": self.batches,
                "optimizer_updates": int(
                    keras.ops.convert_to_numpy(self.model.optimizer.iterations)
                )
                - self.before,
                "loss": loss if np.isfinite(loss) else None,
                "val_loss": val_loss if np.isfinite(val_loss) else None,
            }
        )


def run_probe(args: argparse.Namespace) -> None:
    """Measure the loader alone or a stock pipeline fit in a fresh process."""
    work = args.work.resolve()
    configuration = ARMS[args.arm][0]
    gpu = args.device == "gpu"
    precision = "mixed_float16" if gpu else "float32"
    report: dict[str, Any] = {
        "arm": args.arm,
        "mode": args.stage,
        "stage": "setup",
        "device": args.device,
        "keras": keras.__version__,
        "backend": keras.config.backend(),
        "precision": precision,
        "threads": args.threads,
        "train_steps": args.steps,
        "validation_steps": args.validation_steps,
        "epochs": args.epochs,
    }
    save_json(args.output, report)
    try:
        keras.utils.set_random_seed(COHORT_SEED)
        keras.mixed_precision.set_global_policy(precision)
        if args.stage == "prepare":
            report.update(prepare_cohort(work, configuration, smoke=args.smoke))
            report["stage"] = "complete"
            return
        if gpu and not keras.distribution.list_devices("gpu"):
            raise RuntimeError("No GPU is visible to Keras.")
        pipeline, fixture = arm_pipeline(work, args.arm, smoke=args.smoke)
        report.update(fixture)
        cv = CrossValidationConfig(n_folds=2)
        report["stage"] = args.stage
        report["memory"] = {}
        build_datasets = pipeline._build_datasets

        def observe(*values, **kwargs):
            result = build_datasets(*values, **kwargs)
            augmentor = result[3]
            report["augmentation"] = augmentor.intensity_recipe
            report["initial_patch_size"] = list(augmentor.initial_patch_size)
            save_json(args.output, report)
            if len((augmentor.intensity_recipe or {}).get("stages", ())) != 7:
                raise ValueError("The probe requires the default seven-stage intensity recipe.")
            return result

        profile = (
            _profile_fit(report["memory"], sample_interval_seconds=0.02, monitor_host=True)
            if gpu
            else nullcontext()
        )
        with (
            keras.device("gpu:0" if gpu else "cpu"),
            patch.multiple(
                pipeline_module,
                _DEFAULT_STEPS_PER_EPOCH=args.steps,
                _DEFAULT_NUM_THREADS=args.threads,
            ),
            patch.object(pipeline, "_build_datasets", observe),
            profile,
        ):
            if args.stage == "loader":
                stream = iter(
                    pipeline.dataset(fold=0, cross_validation=cv, num_threads=args.threads)
                )
                reads = []
                for _ in range(args.steps):
                    started = perf_counter()
                    image, targets = next(stream)
                    reads.append(perf_counter() - started)
                    report["batch_shape"] = list(image.shape)
                    report["target_shapes"] = {
                        key: list(value.shape) for key, value in targets.items()
                    }
                    del image, targets
                report["loader_batch_seconds"] = reads
                report["median_warm_loader_read_s"] = median(reads[1:] or reads)
            else:
                rows = report["fit_epochs"] = []
                pipeline.compile(jit_compile=gpu)
                pipeline.fit(
                    fold=0,
                    cross_validation=cv,
                    epochs=args.epochs,
                    validation_steps=args.validation_steps,
                    callbacks=[PerFoldFactory(lambda: FitProgress(rows))],
                    verbose=2,
                )
                if len(rows) != args.epochs:
                    raise RuntimeError("The fit did not complete all requested epochs.")
                if any(row["batches"] != args.steps for row in rows):
                    raise RuntimeError("The fit did not consume every planned training batch.")
                if any(row["loss"] is None or row["val_loss"] is None for row in rows):
                    raise ValueError("Fit returned a nonfinite loss.")
                if not any(row["optimizer_updates"] for row in rows[1:]):
                    raise ValueError("No optimizer update completed in a warm epoch.")
                report["median_warm_epoch_s"] = median(row["elapsed_s"] for row in rows[1:])
        report["stage"] = "complete"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save_json(args.output, report)


def main() -> None:
    """Run one preparation, isolated loader, or full-fit stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "loader", "fit"))
    parser.add_argument("arm", choices=tuple(ARMS))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--validation-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.validation_steps, args.threads) < 1 or args.epochs < 2:
        parser.error("Use positive worker/step budgets and at least two epochs.")
    run_probe(args)


if __name__ == "__main__":
    main()
