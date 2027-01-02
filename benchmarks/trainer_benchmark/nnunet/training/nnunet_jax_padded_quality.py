"""Measure source-space BraTS Dice across fresh native and padded JAX fits."""

import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import BatchTrace
from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_padded_fit import _recipe
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _CONFIG,
    _CONTROLS,
    _REGIONS,
    _find_cases,
    _folds,
    _read_json,
    _run_medicai,
    _score_means,
    _write_json,
)

_ARMS = ("native_a", "native_b", "padded")
_COHORTS = {0: 19, 1: 31}  # Fold -> seed. Each cohort holds out different cases.
_EPOCHS = 6
_TRAIN_STEPS = 32
_VAL_STEPS = 4


def _run(root: Path, dataset_root: Path, fold: int, arm: str) -> None:
    cases = _find_cases(dataset_root, 12)
    splits = _folds(list(cases))
    args = argparse.Namespace(
        fold=fold,
        seed=_COHORTS[fold],
        epochs=_EPOCHS,
        train_steps=_TRAIN_STEPS,
        val_steps=_VAL_STEPS,
        batch_size=2,
        patch_size=[128, 128, 128],
        trace_jax_fit=False,
        loader_stages=None,
        diagnose_jax_steps=0,
        full_grid_reference=False,
        audit_initial_weights=True,
    )
    fit = {
        "split": splits[fold],
        "configuration": _CONFIG,
        "precision": "mixed_float16",
        **{key: getattr(args, key) for key in _CONTROLS if key not in ("split", "configuration")},
    }
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"fold{fold}_{arm}_", dir=root) as work:
        result = _run_medicai(
            args,
            Path(work),
            cases,
            splits,
            fit,
            trainer=_recipe(arm == "padded"),
            batch_trace=BatchTrace(),
        )
        validation = {
            key: result[key] for key in ("score_space", "window_policy", "tta", "source_provenance")
        }
        scores = {
            case["case_id"]: {key: case[key] for key in ("reference_sha256", "metrics")}
            for case in result["metric_per_case"]
        }
        _write_json(
            root / f"fold{fold}_{arm}.json",
            {
                "arm": arm,
                "fit": fit,
                "validation": validation,
                "scores": scores,
            },
        )


def _dice_delta(left: float | None, right: float | None) -> float | None:
    return right - left if left is not None and right is not None else None


def _dice_summary(dice: dict) -> dict:
    return {
        target: {
            "dice": scores,
            "delta": {
                f"{right}_minus_{left}": _dice_delta(scores[left], scores[right])
                for left, right in combinations(_ARMS, 2)
            },
        }
        for target, scores in dice.items()
    }


def _quality(arms: dict) -> dict:
    dice = {name: {} for name in (*_REGIONS, "foreground_mean")}
    for arm, cases in arms.items():
        regions, foreground = _score_means(cases)
        for target, value in {**regions, "foreground_mean": foreground}.items():
            dice[target][arm] = value["Dice"]
    return _dice_summary(dice)


def _compare_cohort(reports: dict, fold: int, seed: int) -> tuple[dict, dict]:
    baseline = reports["native_a"]
    common = (
        *_CONTROLS,
        "effective_geometry",
        "initial_weights_sha256",
        "precision",
        "backend_version",
        "keras_version",
        "model_parameters",
        "architecture_audit",
    )
    counts = {"train": _EPOCHS * _TRAIN_STEPS, "validation": _EPOCHS * _VAL_STEPS}
    scores = {}
    for arm, report in reports.items():
        fit = report["fit"]
        label = f"fold {fold}/{arm}"
        if report["arm"] != arm or fit["fold"] != fold or fit["seed"] != seed:
            raise ValueError(f"Mislabeled capture: {label}.")
        if bool(fit["padded_decoder_stages"]) != (arm == "padded"):
            raise ValueError(f"Unexpected decoder path: {label}.")
        for key in common:
            if fit[key] != baseline["fit"][key]:
                raise ValueError(f"Unmatched {key}: {label}.")
        device = ("name", "total_bytes")
        if any(fit["gpu"][key] != baseline["fit"]["gpu"][key] for key in device):
            raise ValueError(f"Different GPU: {label}.")
        if not 0 < fit["optimizer_updates"] <= counts["train"]:
            raise ValueError(f"Unexpected optimizer update count: {label}.")
        for split, count in counts.items():
            digests = fit["batch_digests"][split]
            if len(digests) != count or digests != baseline["fit"]["batch_digests"][split]:
                raise ValueError(f"Unmatched consumed {split} batches: {label}.")
        validation = report["validation"]
        if (
            validation != baseline["validation"]
            or validation["source_provenance"] != "verified"
            or validation["score_space"] != "logits"
            or validation["tta"]
        ):
            raise ValueError(f"Unmatched source-space inference policy: {label}.")
        if set(report["scores"]) != set(fit["split"]["val"]):
            raise ValueError(f"Unmatched holdout cases: {label}.")
        for case, result in report["scores"].items():
            if result["reference_sha256"] != baseline["scores"][case]["reference_sha256"]:
                raise ValueError(f"Unmatched reference for {case}: {label}.")
        scores[arm] = {case: value["metrics"] for case, value in report["scores"].items()}

    updates = {arm: report["fit"]["optimizer_updates"] for arm, report in reports.items()}
    return {
        "fold": fold,
        "seed": seed,
        "quality": _quality(scores),
        "case_quality": {
            case: _quality({arm: {case: values[case]} for arm, values in scores.items()})
            for case in baseline["scores"]
        },
        "optimizer_updates": updates,
        "same_optimizer_updates": len(set(updates.values())) == 1,
        "fit_seconds_with_batch_audit": {
            arm: report["fit"]["fit_seconds"] for arm, report in reports.items()
        },
    }, scores


def _compare(root: Path) -> dict:
    cohorts = []
    pooled = {arm: {} for arm in _ARMS}
    for fold, seed in _COHORTS.items():
        reports = {arm: _read_json(root / f"fold{fold}_{arm}.json") for arm in _ARMS}
        report, scores = _compare_cohort(reports, fold, seed)
        for arm, cases in scores.items():
            if pooled[arm].keys() & cases.keys():
                raise ValueError("Expected distinct holdouts across folds.")
            pooled[arm].update(cases)
        cohorts.append(report)
    return {
        "cohorts": cohorts,
        "unique_holdouts": len(pooled["native_a"]),
        "pooled_quality": _quality(pooled),
        "scope": "Short-run regression screen, not a test of quality equivalence.",
    }


def main() -> None:
    """Run one independent fit or summarize all six completed arms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "compare"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--fold", type=int, choices=_COHORTS)
    parser.add_argument("--arm", choices=_ARMS)
    args = parser.parse_args()
    if args.stage == "compare":
        _write_json(args.work_dir / "padded_quality.json", _compare(args.work_dir))
    elif args.dataset_root is None or args.fold is None or args.arm is None:
        parser.error("Fit requires --dataset-root, --fold, and --arm.")
    else:
        _run(args.work_dir, args.dataset_root, args.fold, args.arm)


if __name__ == "__main__":
    main()
