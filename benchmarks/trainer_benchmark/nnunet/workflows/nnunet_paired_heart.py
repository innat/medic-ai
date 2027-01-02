"""Compare bounded native-plan MSD Heart or Spleen fits with upstream."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING
from unittest.mock import patch

import nibabel as nib
import numpy as np

from benchmarks.trainer_benchmark.nnunet.common.nnunet_parity_inputs import stage_cohort
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_prefit_parity import (
    fingerprint_rows,
    plan_comparison,
    write_report,
)
from benchmarks.trainer_benchmark.nnunet.training.nnunet_heart_fit_profile import (
    FitProfile,
    make_keras_epoch_callback,
    warm_summary,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    as_gzip,
    checksum,
    run_command,
)
from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
from medicai.trainers.nnunet.training.trainer import NetworkContext, nnUNetTrainer
from medicai.trainers.nnunet.utils.config import NetworkConfig, nnUNetPlan

if TYPE_CHECKING:
    from medicai.trainers.nnunet import CaseRecord, nnUNetPipeline

DATASET = "Dataset929_HeartPaired"
DATASET_ID = "929"
CONFIGURATION = "3d_fullres"
TRAINER = "HeartPairedTrainer"
SEED = 12345


@dataclass(frozen=True)
class PairedCohort:
    """Paths and upstream identifiers for a paired 3D cohort."""

    name: str
    dataset: str
    dataset_id: str
    trainer: str
    reserve_refit_case: bool = False


COHORTS = {
    "heart": PairedCohort("heart", DATASET, DATASET_ID, TRAINER),
    "spleen": PairedCohort("spleen", "Dataset930_SpleenPaired", "930", "SpleenPairedTrainer", True),
}


def shuffle_decoder_stages(network: NetworkConfig) -> list[int]:
    """Identify the existing shuffle kernel's supported decoder stages."""
    return [
        index
        for index, strides in enumerate(reversed(network.pool_op_kernel_sizes))
        if tuple(strides) == (2, 2, 2)
    ]


class HeartShuffleProfileTrainer(nnUNetTrainer):
    """Opt only eligible decoder blocks into the existing JAX training path."""

    def create_network(self, network_context: NetworkContext):
        """Keep anisotropic upsampling, validation, and the sampler unchanged."""
        network = network_context.plan_config
        if not shuffle_decoder_stages(network):
            raise ValueError("Heart plan has no eligible stride-two 3D decoder blocks.")
        return build_unet_from_config(network, jax_shuffle_upsampling=True)

    def architecture_config(self, network_context: NetworkContext) -> dict:
        """Record exactly which stages the benchmark selects."""
        return {
            **super().architecture_config(network_context),
            "profile_shuffle_decoder_stages": shuffle_decoder_stages(network_context.plan_config),
        }


def upstream_env(work: Path) -> dict:
    """Use a private set of upstream input, cache, and model directories."""
    return dict(
        os.environ,
        nnUNet_raw=str(work / "upstream/raw"),
        nnUNet_preprocessed=str(work / "upstream/cache"),
        nnUNet_results=str(work / "upstream/models"),
        nnUNet_extTrainer=str(work / "upstream/trainers"),
        nnUNet_n_proc_DA="2",
        nnUNet_compile="true",
    )


def stage_inputs(
    root: Path, work: Path, cases: int, folds: int, cohort: PairedCohort
) -> tuple[nnUNetPipeline, list[CaseRecord], list[dict[str, list[str]]], Path | None]:
    """Stage one shared manifest and split; keep the refit probe outside training."""
    from medicai.trainers.nnunet import CaseRecord, DatasetManifest, nnUNetPipeline
    from medicai.trainers.nnunet.splits import generate_splits, validate_splits

    source_count = cases + int(cohort.reserve_refit_case)
    manifest, dataset, _ = stage_cohort(cohort.name, root, work / "inputs", source_count)
    if len(manifest.cases) != source_count:
        raise ValueError(f"Expected {source_count} labeled {cohort.name} cases.")
    env = upstream_env(work)
    raw = Path(env["nnUNet_raw"]) / cohort.dataset
    images, labels, holdout = (raw / name for name in ("imagesTr", "labelsTr", "holdout"))
    for path in (images, labels, holdout):
        path.mkdir(parents=True)

    training_cases = manifest.cases[:cases]
    ids = [case.id for case in training_cases]
    splits = validate_splits(generate_splits(ids, n_folds=folds, seed=SEED), ids)
    subjects = []
    for case in training_cases:
        image, label = images / f"{case.id}_0000.nii.gz", labels / f"{case.id}.nii.gz"
        as_gzip(Path(case.image_paths[0]), image)
        as_gzip(Path(case.label), label)
        if case.id in splits[0]["val"]:
            shutil.copyfile(image, holdout / image.name)
        subjects.append(CaseRecord(case.id, image, label))

    dataset.pop("dataset")
    dataset["file_ending"] = ".nii.gz"
    dataset["numTraining"] = len(subjects)
    write_report(raw / "dataset.json", dataset)
    cache = Path(env["nnUNet_preprocessed"]) / cohort.dataset
    write_report(cache / "splits_final.json", splits)

    pipeline = nnUNetPipeline(work / "medicai")
    DatasetManifest(task=manifest.task, cases=subjects, name=manifest.name).to_json(
        pipeline.manifest_file
    )
    probe = None
    if cohort.reserve_refit_case:
        case = manifest.cases[-1]
        probe = work / "refit_input" / f"{case.id}_0000.nii.gz"
        probe.parent.mkdir()
        as_gzip(Path(case.image_paths[0]), probe)
    return pipeline, subjects, splits, probe


def prepare(args: argparse.Namespace, report: dict, cohort: PairedCohort) -> None:
    """Freeze shared input files and record native plan differences before fitting."""
    from medicai.trainers.nnunet.models.unet import make_filter_schedule

    env = upstream_env(args.work)
    cache = Path(env["nnUNet_preprocessed"]) / cohort.dataset
    pipeline, subjects, splits, probe = stage_inputs(
        args.root, args.work, args.cases, args.folds, cohort
    )
    ids = [case.id for case in subjects]
    analysis = pipeline.analyze()
    analysis.raise_if_errors()
    plan = pipeline.plan()
    run_command(
        "nnUNetv2_extract_fingerprint",
        "-d",
        cohort.dataset_id,
        "-np",
        "1",
        "--verify_dataset_integrity",
        env=env,
    )
    run_command("nnUNetv2_plan_experiment", "-d", cohort.dataset_id, env=env)
    upstream = json.loads((cache / "nnUNetPlans.json").read_text(encoding="utf-8"))
    upstream_fp = json.loads((cache / "dataset_fingerprint.json").read_text(encoding="utf-8"))
    geometry = fingerprint_rows(analysis.fingerprint, upstream_fp, ids, sorted(ids), False)
    comparison = plan_comparison(plan, upstream, False, analysis.fingerprint.use_mask_for_norm)
    config = comparison["configurations"][CONFIGURATION]
    network = plan.get_configuration(CONFIGURATION)
    if network.n_classes != 2 or network.output_activation != "softmax":
        raise ValueError("The paired comparison requires the native two-class categorical head.")
    up_arch = upstream["configurations"][CONFIGURATION]["architecture"]["arch_kwargs"]
    features = make_filter_schedule(network.base_filters, network.max_filters, network.n_pooling)
    report.update(
        case_ids=ids,
        split=splits[0],
        fingerprints=geometry,
        plan=config,
        features={"medicai": features, "upstream": up_arch["features_per_stage"]},
        head_contract={"medicai": "two-class softmax", "upstream": "two-class softmax"},
        source_sha256={
            case.id: {
                "image": checksum(Path(case.image_paths[0])),
                "label": checksum(Path(case.label)),
            }
            for case in subjects
        },
        refit_image=str(probe) if probe is not None else None,
    )
    report["matched_native_plan"] = (
        comparison["axes"]["match"]
        and all(row["match"] for row in config.values())
        and all(row["spacing_match"] and row["crop_shape_match"] for row in geometry.values())
        and list(features) == up_arch["features_per_stage"]
    )
    if not report["matched_native_plan"] and cohort.name == "heart":
        raise ValueError("Heart native fingerprint or plan differs; do not compare fit timing.")


def check_source_mask(source: Path, prediction: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    """Verify source shape, affine, and categorical IDs before scoring or export reporting."""
    reference = nib.load(source)
    actual = nib.load(prediction)
    np.testing.assert_allclose(reference.affine, actual.affine, rtol=0, atol=1e-4)
    if reference.shape != actual.shape:
        raise ValueError(f"Source-space shape changed for {source.name}.")
    mask = np.asarray(actual.dataobj)
    if not np.isin(mask, (0, 1)).all():
        raise ValueError(f"Expected background and foreground IDs in {prediction.name}.")
    return mask, reference


def score_holdout(work: Path, prediction: Path, *, dataset: str = DATASET) -> dict:
    """Check source NIfTI geometry and score foreground Dice with one evaluator."""
    env = upstream_env(work)
    raw = Path(env["nnUNet_raw"]) / dataset
    cache = Path(env["nnUNet_preprocessed"]) / dataset
    split = json.loads((cache / "splits_final.json").read_text(encoding="utf-8"))[0]
    scores = {}
    for case_id in split["val"]:
        mask, reference = check_source_mask(
            raw / "labelsTr" / f"{case_id}.nii.gz", prediction / f"{case_id}.nii.gz"
        )
        truth = np.asarray(reference.dataobj) == 1
        count = np.count_nonzero(truth) + np.count_nonzero(mask)
        if count == 0:
            raise ValueError(f"No reference or predicted foreground for {case_id}.")
        scores[case_id] = float(2 * np.count_nonzero(truth & (mask == 1)) / count)
    return {"per_case": scores, "mean": float(np.mean(list(scores.values())))}


def fit_upstream(args: argparse.Namespace, report: dict, cohort: PairedCohort) -> None:
    """Train with stock nnU-Net and score its final checkpoint without TTA."""
    env = upstream_env(args.work)
    report["version"] = version("nnunetv2")
    plugins = Path(env["nnUNet_extTrainer"])
    plugins.mkdir()
    profile_class = ""
    profile_base = ""
    if args.profile_fit:
        trace = args.work / "upstream/fit_profile.json"
        env["MEDICAI_HEART_UPSTREAM_PROFILE"] = str(trace)
        profile_class = (
            "from benchmarks.trainer_benchmark.nnunet.training.nnunet_heart_fit_profile "
            "import UpstreamFitProfile\n"
        )
        profile_base = "UpstreamFitProfile, "
    (plugins / f"{cohort.name}_paired.py").write_text(
        "from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n"
        f"{profile_class}\n"
        f"class {cohort.trainer}({profile_base}nnUNetTrainer):\n"
        "    def __init__(self, plans, configuration, fold, dataset_json, device):\n"
        "        super().__init__(plans, configuration, fold, dataset_json, device)\n"
        f"        self.num_epochs = {args.epochs}\n"
        f"        self.num_iterations_per_epoch = {args.steps}\n"
        f"        self.num_val_iterations_per_epoch = {args.val_steps}\n"
        "    def perform_actual_validation(self, save_probabilities=False):\n"
        "        pass  # Score the final checkpoint using the stock predictor instead.\n",
        encoding="utf-8",
    )
    report["preprocess_seconds"] = run_command(
        "nnUNetv2_preprocess", "-d", cohort.dataset_id, "-c", CONFIGURATION, "-np", "1", env=env
    )
    report["fit_seconds"] = run_command(
        "nnUNetv2_train",
        cohort.dataset,
        CONFIGURATION,
        "0",
        "-tr",
        cohort.trainer,
        "-device",
        "cuda",
        env=env,
    )
    (log,) = (Path(env["nnUNet_results"]) / cohort.dataset).glob("*/fold_0/training_log_*.txt")
    report["epoch_seconds"] = [
        float(value)
        for value in re.findall(r"Epoch time:\s+([0-9.]+) s", log.read_text(encoding="utf-8"))
    ]
    if args.profile_fit:
        report["profile"] = json.loads(trace.read_text(encoding="utf-8"))
        report["step_timing"] = "native upstream step, including its normal CUDA readback"
        return
    prediction = args.work / "upstream/predictions"
    report["export_seconds"] = run_command(
        "nnUNetv2_predict",
        "-i",
        str(Path(env["nnUNet_raw"]) / cohort.dataset / "holdout"),
        "-o",
        str(prediction),
        "-d",
        cohort.dataset,
        "-c",
        CONFIGURATION,
        "-tr",
        cohort.trainer,
        "-f",
        "0",
        "-chk",
        "checkpoint_final.pth",
        "-device",
        "cuda",
        "--disable_tta",
        "-npp",
        "1",
        "-nps",
        "1",
        env=env,
    )
    report["scores"] = score_holdout(args.work, prediction, dataset=cohort.dataset)


def fit_medicai(
    args: argparse.Namespace, report: dict, cohort: PairedCohort, *, refit: bool = False
) -> None:
    """Train the native two-class head on JAX and score the same source-space cases."""
    import keras

    from medicai.trainers.nnunet import CrossValidationConfig, PerFoldFactory, nnUNetPipeline
    from medicai.trainers.nnunet import pipeline as pipeline_module

    profile = FitProfile() if args.profile_fit else None
    synchronized = args.profile_fit == "synchronized"

    if keras.config.backend() != "jax" or not keras.distribution.list_devices("gpu"):
        raise RuntimeError("The MedicAI arm requires a JAX GPU.")
    report["version"] = version("keras")
    keras.utils.set_random_seed(SEED)
    keras.mixed_precision.set_global_policy("mixed_float16")
    report["decoder"] = args.decoder
    profile_output = (
        args.work / f"medicai_profile_{args.profile_fit}_{args.decoder}"
        if profile
        else args.work / f"medicai_{args.decoder}"
    )
    trainer = HeartShuffleProfileTrainer if args.decoder == "shuffle_eligible" else None
    options = {"trainer": trainer} if trainer is not None else {}
    pipeline = nnUNetPipeline(args.work / "medicai", output_path=profile_output, **options)
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    network = plan.get_configuration(CONFIGURATION)
    report["shuffle_decoder_stages"] = shuffle_decoder_stages(network) if trainer else []
    env = upstream_env(args.work)
    splits = json.loads(
        (Path(env["nnUNet_preprocessed"]) / cohort.dataset / "splits_final.json").read_text(
            encoding="utf-8"
        )
    )
    pipeline.set_configuration(CONFIGURATION)
    start = perf_counter()
    pipeline.preprocess(configurations=CONFIGURATION, num_workers=1)
    report["preprocess_seconds"] = perf_counter() - start
    report["epoch_seconds"] = []
    fit_options = (
        {"fold": "all"}
        if refit
        else {"fold": 0, "cross_validation": CrossValidationConfig(splits=splits)}
    )
    save_weights = keras.Model.save_weights

    def timed_save_weights(model, *args, **kwargs):
        return profile.checkpoint(save_weights, model, *args, **kwargs)

    with (
        keras.device("gpu:0"),
        patch.multiple(
            pipeline_module,
            _DEFAULT_STEPS_PER_EPOCH=args.steps,
            _DEFAULT_VALIDATION_STEPS=args.val_steps,
        ),
        patch.object(keras.Model, "save_weights", timed_save_weights) if profile else nullcontext(),
    ):
        start = perf_counter()
        pipeline.compile(jit_compile=True, steps_per_execution=1)
        history = pipeline.fit(
            epochs=args.epochs,
            callbacks=[
                PerFoldFactory(make_keras_epoch_callback(report, profile, synchronize=synchronized))
            ],
            verbose=2,
            **fit_options,
        )
        report["fit_seconds"] = perf_counter() - start
    if (
        not np.isfinite(history["loss"]).all()
        or report["optimizer_updates"] != args.epochs * args.steps
    ):
        raise RuntimeError("The MedicAI fit did not complete the planned finite updates.")
    report["training_loss"] = [float(value) for value in history["loss"]]
    if refit:
        if any(key.startswith("val_") for key in history):
            raise RuntimeError("The all-case refit unexpectedly ran validation.")
        folder = profile_output / plan.dataset_name / plan.network_type / CONFIGURATION / "fold_all"
        metadata = json.loads((folder / "training_run.json").read_text(encoding="utf-8"))
        expected_cases = sorted(splits[0]["train"] + splits[0]["val"])
        if (
            metadata["run_metadata"]["fold_train_cases"] != expected_cases
            or (folder / "best_model.weights.h5").exists()
        ):
            raise RuntimeError("The refit has unexpected case membership or best weights.")
        model = pipeline.load_model(fold="all")
        if model.nnunet_output_spec["channels"]["final"] != 2:
            raise RuntimeError("The refit must load a two-channel categorical model.")
        del model
        (image,) = (args.work / "refit_input").glob("*.nii.gz")
        start = perf_counter()
        prediction = pipeline.predict(
            image, args.work / "medicai" / "refit_prediction.nii.gz", folds="refit", tta=[]
        )
        report["export_seconds"] = perf_counter() - start
        mask, reference = check_source_mask(image, prediction)
        report["refit"] = {
            "training_cases": expected_cases,
            "validation": False,
            "checkpoint": "final",
            "head_channels": 2,
            "export": {
                "image": image.name,
                "shape": list(reference.shape),
                "source_affine_matches": True,
                "label_ids": np.unique(mask).tolist(),
            },
        }
        return
    report["validation_loss"] = [float(value) for value in history["val_loss"]]
    if profile is not None:
        report["profile"] = profile.epochs
        report["step_timing"] = (
            "compiled step plus scalar loss readback"
            if synchronized
            else "unfenced host step and dispatch, not device execution time"
        )
        return
    prediction = args.work / "medicai" / f"predictions_{args.decoder}"
    start = perf_counter()
    pipeline.evaluate(fold=0, checkpoint="final", output_path=prediction, tta=[])
    report["export_seconds"] = perf_counter() - start
    report["scores"] = score_holdout(args.work, prediction, dataset=cohort.dataset)


def main() -> None:
    """Write progress and failures to the per-stage JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "upstream", "medicai", "refit"))
    parser.add_argument("--cohort", choices=COHORTS, default="heart")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--val-steps", type=int, default=8)
    parser.add_argument(
        "--profile-fit",
        choices=("native", "synchronized"),
        help="Profile the fit and skip exports. Only MedicAI supports an added synchronization.",
    )
    parser.add_argument("--decoder", choices=("native", "shuffle_eligible"), default="native")
    args = parser.parse_args()
    if not (
        2 <= args.folds <= args.cases and args.epochs >= 2 and min(args.steps, args.val_steps) > 0
    ):
        parser.error("Use at least two valid folds/epochs and positive step counts.")
    if args.stage == "prepare" and args.root is None:
        parser.error("prepare requires --root.")
    if args.profile_fit and (
        args.stage not in {"upstream", "medicai"}
        or (args.stage == "upstream" and args.profile_fit == "synchronized")
    ):
        parser.error("Fit profiling requires a valid training stage and profile mode.")
    if args.decoder != "native" and args.stage != "medicai":
        parser.error("Eligible-stage shuffle is a MedicAI benchmark option only.")
    cohort = COHORTS[args.cohort]
    if args.stage == "refit" and not cohort.reserve_refit_case:
        parser.error("The refit stage requires a cohort with a reserved export case.")
    report = {"cohort": cohort.name, "stage": args.stage, "complete": False}
    args.work = args.work.resolve()
    try:
        if args.stage == "prepare":
            prepare(args, report, cohort)
        else:
            refit = args.stage == "refit"
            report.update(
                epochs=args.epochs, steps=args.steps, val_steps=0 if refit else args.val_steps
            )
            if args.stage == "upstream":
                fit_upstream(args, report, cohort)
            else:
                fit_medicai(args, report, cohort, refit=refit)
            if len(report["epoch_seconds"]) != args.epochs:
                raise RuntimeError("The requested epoch count did not complete.")
            report["warm_epoch_seconds"] = median(report["epoch_seconds"][1:])
            if args.profile_fit:
                report["profile_mode"] = args.profile_fit
                if len(report["profile"]) != args.epochs:
                    raise RuntimeError("The profile did not record all requested epochs.")
                report["warm_profile"] = warm_summary(report["profile"], args.steps, args.val_steps)
        report["complete"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_report(args.output, report)


if __name__ == "__main__":
    main()
