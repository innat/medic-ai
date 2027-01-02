"""Run a bounded paired ACDC fold with fresh-process MedicAI recovery."""

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    DATASET,
    LABELS,
    SEED,
    checksum,
    prepare_upstream,
    score_exports,
    write_json,
)

CONFIGURATION = "3d_fullres"


def read_fixture(path: Path) -> tuple[dict, list]:
    """Verify the same source bytes before each arm."""
    fixture = json.loads(path.read_text(encoding="utf-8"))
    cases = dict(sorted(fixture["cases"].items()))
    folds = fixture["folds"]
    for case in cases.values():
        for key in ("image", "label"):
            if checksum(Path(case[key])) != case[f"{key}_sha256"]:
                raise ValueError(f"Staged ACDC file changed: {case[key]}.")
    train = {cases[key]["patient"] for key in folds[0]["train"]}
    val = {cases[key]["patient"] for key in folds[0]["val"]}
    if train & val:
        raise ValueError("Training and validation patients must be disjoint.")
    return cases, folds


def verify_epoch_updates(
    rows: list[dict], epochs: int, steps: int, *, allow_skipped: bool = False
) -> None:
    """Require the same update budget in every epoch, including after a resume."""
    if [row["epoch"] for row in rows] != list(range(epochs)):
        raise RuntimeError("Training did not complete the expected epochs.")
    updates = [row["optimizer_updates"] for row in rows]
    if allow_skipped:
        if any(not 0 <= count <= steps for count in np.diff([0, *updates])):
            raise RuntimeError("Applied updates exceeded the budget or went backwards.")
    elif updates != [(epoch + 1) * steps for epoch in range(epochs)]:
        raise RuntimeError("Training did not perform the requested optimizer updates.")


def medicai_fit(args: argparse.Namespace, cases: dict, folds: list, report: dict) -> None:
    """Run a full control, or exercise interruption and fresh-process recovery."""
    import keras

    from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_nifti_resume import _training_state
    from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _profile_fit
    from medicai.trainers.nnunet import (
        CaseRecord,
        CrossValidationConfig,
        DatasetManifest,
        PerFoldFactory,
        TaskSpec,
        nnUNetPipeline,
        nnUNetTrainer,
    )
    from medicai.trainers.nnunet import pipeline as pipeline_module
    from medicai.trainers.nnunet.training.checkpoints import read_backup_epoch
    from medicai.trainers.nnunet.utils.config import nnUNetPlan

    uninterrupted = args.stage == "medicai"
    ce_mode = getattr(args, "ce_mode", None)
    epoch_probe = getattr(args, "epoch_probe", None)
    expected_initial = getattr(args, "capture_epoch_initial", None)
    probe_batches = None

    class ClippedCETrainer(nnUNetTrainer):
        """Keep the old probability-based CE for the held-out control arm."""

        def create_loss(self):
            return super().create_loss()

    class InterruptedFit(RuntimeError):
        """Stop after the selected epoch has been backed up."""

    class InitialWeightsCaptured(RuntimeError):
        """Stop the capture at the fit boundary, before the first update."""

    class Audit(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            if epoch_probe is not None:
                loss = self.model.loss["final"]
                if not loss.from_logits or int(
                    keras.ops.convert_to_numpy(self.model.optimizer.iterations)
                ):
                    raise RuntimeError("Expected a fresh model with the built-in logits CE loss.")
                if expected_initial is not None:
                    expected = json.loads(expected_initial.read_text(encoding="utf-8"))
                    report["initial_capture"] = capture_medicai_initial(
                        self.model, epoch_probe, expected
                    )
                    raise InitialWeightsCaptured()
                report["initial_digest"] = restore_initial_weights(self.model, epoch_probe)
            if ce_mode:
                actual_logits = self.model.loss["final"].from_logits
                if actual_logits != (ce_mode == "logits"):
                    raise RuntimeError("The A/B arm compiled the wrong default loss.")
                report["initial_state"] = _training_state(self.model)
            if previous:
                if _training_state(self.model) != previous["saved_state"]:
                    raise RuntimeError("Resumed model or optimizer state differs from the backup.")
                report["restored_state"] = True

        def on_epoch_begin(self, epoch, logs=None):
            self.start = perf_counter()
            self.last_batch = -1

        def on_epoch_end(self, epoch, logs=None):
            rows = report["epochs"]
            row = {
                "epoch": epoch,
                "seconds": perf_counter() - self.start,
                "cold": not rows,
                "loss": float(logs["loss"]),
                "val_loss": float(logs["val_loss"]),
                "optimizer_updates": int(
                    keras.ops.convert_to_numpy(self.model.optimizer.iterations)
                ),
                "learning_rate": float(
                    keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)
                ),
            }
            if "val_final_foreground_dice" in logs:
                row["validation_patch_dice"] = float(logs["val_final_foreground_dice"])
            if not np.isfinite([row["loss"], row["val_loss"]]).all():
                raise RuntimeError("Unexpected nonfinite training or validation loss.")
            if probe_batches is not None:
                if self.last_batch + 1 != args.steps:
                    raise RuntimeError("The live MedicAI stream did not deliver the full epoch.")

                def predict(images):
                    return self.model.predict_on_batch(images)["final"]

                row["fixed_validation"] = score_fixed_patches(predict, probe_batches)
                row["attempted_updates"] = (epoch + 1) * args.steps
                print(
                    f"MedicAI fixed validation epoch {epoch + 1}: {row['fixed_validation']['classes']}",
                    flush=True,
                )
            rows.append(row)
            if probe_batches is not None:
                write_json(args.output, report)
            if not uninterrupted and not previous and epoch + 1 == args.interrupt_after:
                report["saved_state"] = _training_state(self.model)
                raise InterruptedFit()

    class EpochProbeAudit(Audit):
        def on_train_batch_end(self, batch, logs=None):
            self.last_batch = batch

    if keras.config.backend() != "jax" or not keras.distribution.list_devices("gpu"):
        raise RuntimeError("The MedicAI arm requires JAX on one GPU.")
    keras.utils.set_random_seed(SEED)
    keras.mixed_precision.set_global_policy("mixed_float16")
    previous = (
        json.loads(args.started.read_text(encoding="utf-8")) if args.stage == "resume" else None
    )
    pipeline = nnUNetPipeline(
        input_path=args.work,
        output_path=args.work / f"outputs_{ce_mode}" if ce_mode else None,
        trainer=ClippedCETrainer if ce_mode == "clipped" else nnUNetTrainer,
    )
    report["ce_mode"] = ce_mode
    report.update(runtime=keras.__version__, epochs=[], memory={})
    if not previous:
        DatasetManifest(
            task=TaskSpec(["cineMRI"], LABELS),
            cases=[CaseRecord(id=k, image=c["image"], label=c["label"]) for k, c in cases.items()],
            name="ACDCLongFold",
        ).to_json(pipeline.manifest_file)
        pipeline.analyze().raise_if_errors()
        pipeline.plan()
    elif previous["protocol"] != report["protocol"] or previous["pid"] == os.getpid():
        raise RuntimeError("Resume must use the same protocol in a fresh process.")

    pipeline.set_configuration(CONFIGURATION)
    start = perf_counter()
    cache = pipeline.preprocess(configurations=CONFIGURATION, num_workers=1, incremental=True)
    cached = cache["configurations"][CONFIGURATION]
    report["preprocess_seconds"] = perf_counter() - start
    report["cache_bytes"] = sum(
        p.stat().st_size for p in Path(cached["output_dir"]).rglob("*") if p.is_file()
    )
    report["cache_processed"] = len(cached["processed_cases"])
    report["cache_reused"] = len(cached["skipped_cases"])
    if previous and (cached["processed_cases"] or set(cached["skipped_cases"]) != set(cases)):
        raise RuntimeError("Resume did not reuse the complete preprocessed cache.")

    cv = CrossValidationConfig(splits=folds, groups={key: c["patient"] for key, c in cases.items()})
    network = nnUNetPlan.from_json(pipeline.plan_path).get_configuration(CONFIGURATION)
    report["plan"] = {
        "patch_size": list(network.patch_size),
        "batch_size": network.batch_size,
        "spacing": list(network.target_spacing),
    }
    if epoch_probe is not None:
        from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_epoch_probe import (
            capture_medicai_initial,
            load_probe,
            restore_initial_weights,
            score_fixed_patches,
        )

        probe_manifest, probe_batches = load_probe(epoch_probe, report["plan"])
        report["validation_batch_hashes"] = [row["sha256"] for row in probe_manifest["batches"]]
    with (
        keras.device("gpu:0"),
        patch.multiple(
            pipeline_module,
            _DEFAULT_STEPS_PER_EPOCH=args.steps,
            _DEFAULT_VALIDATION_STEPS=args.val_steps,
            _DEFAULT_NUM_THREADS=2,
        ),
        _profile_fit(report["memory"], monitor_host=True),
    ):
        pipeline.compile(jit_compile=True)
        try:
            pipeline.fit(
                fold=0,
                epochs=args.epochs,
                resume=not uninterrupted,
                cross_validation=cv,
                callbacks=[PerFoldFactory(EpochProbeAudit if epoch_probe is not None else Audit)],
                verbose=2,
            )
        except InterruptedFit:
            if previous:
                raise
        except InitialWeightsCaptured:
            return

    if not previous and not uninterrupted:
        (backup,) = pipeline.output_path.rglob("training_backup")
        if (
            "saved_state" not in report
            or read_backup_epoch(backup, args.epochs) != args.interrupt_after
            or [row["epoch"] for row in report["epochs"]] != list(range(args.interrupt_after))
        ):
            raise RuntimeError("No usable interruption at the requested epoch boundary.")
        return

    rows = report["epochs"] if uninterrupted else previous["epochs"] + report["epochs"]
    if not uninterrupted and not report.get("restored_state"):
        raise RuntimeError("Resume did not restore the saved optimizer state.")
    verify_epoch_updates(rows, args.epochs, args.steps, allow_skipped=epoch_probe is not None)
    report["warm_epoch_seconds"] = median(row["seconds"] for row in rows if not row["cold"])
    prediction = args.work / (f"predictions_{ce_mode}" if ce_mode else "predictions")
    start = perf_counter()
    pipeline.evaluate(fold=0, output_path=prediction, tta=[])
    report["predict_and_evaluate_seconds"] = perf_counter() - start
    report["scores"] = score_exports(prediction, cases, folds[0]["val"])


def run(args: argparse.Namespace) -> None:
    """Persist diagnostics even if an arm does not complete."""
    args.work.mkdir(parents=True, exist_ok=True)
    cases, folds = read_fixture(args.fixture)
    report = {
        "stage": args.stage,
        "pid": os.getpid(),
        "protocol": {
            "fixture_sha256": checksum(args.fixture),
            "volumes": len(cases),
            "epochs": args.epochs,
            "steps": args.steps,
            "val_steps": args.val_steps,
            "interrupt_after": args.interrupt_after,
        },
    }
    epoch_probe = getattr(args, "epoch_probe", None)
    try:
        if epoch_probe is not None:
            manifest = json.loads((epoch_probe / "probe.json").read_text(encoding="utf-8"))
            if manifest["fixture_sha256"] != report["protocol"]["fixture_sha256"]:
                raise RuntimeError("The epoch probe must use the same staged cohort.")
        if args.stage == "upstream":
            from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
                _profile_fit,
            )

            args.device = "cuda"
            args.fingerprint_only = False
            train = prepare_upstream(args, cases, folds, report)
            report["memory"] = {}
            report["result"] = train(CONFIGURATION, fit_monitor=_profile_fit(report["memory"]))
            if epoch_probe is not None:
                report["epoch_probe"] = json.loads(
                    (epoch_probe / "upstream_epochs.json").read_text(encoding="utf-8")
                )
            (logfile,) = (args.work / "models" / DATASET).glob("*/fold_0/training_log_*.txt")
            durations = [
                float(value)
                for value in re.findall(
                    r"Epoch time:\s+([0-9.]+) s", logfile.read_text(encoding="utf-8")
                )
            ]
            if len(durations) != args.epochs:
                raise RuntimeError("Upstream did not report the requested epoch count.")
            report.update(epoch_seconds=durations, warm_epoch_seconds=median(durations[1:]))
        else:
            medicai_fit(args, cases, folds, report)
        report["complete"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["scratch_free_bytes"] = shutil.disk_usage(args.work).free
        report["scratch_work_bytes"] = sum(
            p.stat().st_size for p in args.work.rglob("*") if p.is_file()
        )
        write_json(args.output, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("start", "resume", "upstream", "medicai"))
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--started", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--val-steps", type=int, default=8)
    parser.add_argument("--interrupt-after", type=int, default=3)
    parser.add_argument("--ce-mode", choices=("clipped", "logits"))
    parser.add_argument(
        "--epoch-probe", type=Path, help="Shared weights and frozen validation workspace."
    )
    parser.add_argument(
        "--capture-epoch-initial",
        type=Path,
        help="Verify against recorded state and stop before the first optimizer update.",
    )
    args = parser.parse_args()
    if min(args.steps, args.val_steps) < 1 or args.epochs < 2:
        parser.error("Use positive step counts and at least two epochs.")
    if args.stage in {"start", "resume"} and not 1 < args.interrupt_after < args.epochs - 1:
        parser.error("Interrupted runs require at least two epochs in each process.")
    if args.stage == "resume" and args.started is None:
        parser.error("Resume requires --started.")
    if args.ce_mode and args.stage != "medicai":
        parser.error("--ce-mode is only used for the uninterrupted MedicAI A/B.")
    if args.epoch_probe is not None and (args.stage not in {"upstream", "medicai"} or args.ce_mode):
        parser.error("--epoch-probe requires an uninterrupted default training arm.")
    if args.capture_epoch_initial is not None and (args.stage != "medicai" or not args.epoch_probe):
        parser.error("--capture-epoch-initial requires the MedicAI arm with --epoch-probe.")
    run(args)


if __name__ == "__main__":
    main()
