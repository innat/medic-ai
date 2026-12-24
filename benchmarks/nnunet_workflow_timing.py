"""Compare upstream CUDA with MedicAI JAX and Torch workflow timing on BraTS."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.nnunet_jax_compile_comparison import _arm_env, _reused_executable, _step_log
from benchmarks.nnunet_paired_brats import (
    _CONTROLS,
    _find_cases,
    _read_json,
    _score_case,
    _score_means,
    _write_json,
)

_ARMS = ("jax_seed", "upstream_compiled", "jax_reused", "upstream_eager", "jax_cold")
_LONG_ARMS = (
    "upstream_compiled",
    "upstream_eager",
    "medicai_torch",
    "jax_seed",
    "jax_reused",
    "jax_padded_seed",
    "jax_padded_reused",
)
_SEEDS = {"jax_seed", "jax_padded_seed"}
_TORCH_TRAINING_ARMS = ("medicai_torch", "upstream_eager", "upstream_compiled")


def _run_arm(
    name: str,
    dataset: Path,
    work: Path,
    output: Path,
    cases: dict,
    *,
    epochs: int = 3,
    training_only: bool = False,
) -> dict:
    upstream = name.startswith("upstream_")
    jax = name.startswith("jax_")
    padded = name.startswith("jax_padded_")
    engine = "upstream" if upstream else "medicai"
    fold = 0 if name in _SEEDS else 1
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONHASHSEED": "0"}
    with TemporaryDirectory(prefix=f"{name}-", dir=work) as scratch:
        root = Path(scratch)
        command = [
            sys.executable,
            "-m",
            "benchmarks.nnunet_paired_brats",
            engine,
            "--work-dir",
            str(root),
            "--dataset-root",
            str(dataset),
            "--fold",
            str(fold),
            "--cases",
            "12",
            "--seed",
            "19",
            "--epochs",
            str(epochs),
            "--train-steps",
            "32",
            "--val-steps",
            "4",
            "--batch-size",
            "2",
            "--patch-size",
            "128",
            "128",
            "128",
        ]
        if upstream:
            env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor")
            mode = "cuda_default" if name == "upstream_compiled" else "cuda_eager"
            command += ["--upstream-mode", mode]
        elif jax:
            cache_name = "padded-cache" if padded else "shared-cache"
            cache = work / ("cold-cache" if name == "jax_cold" else cache_name)
            cache_arm = "seed_fold0" if name in _SEEDS else "cached_fold1"
            env = _arm_env(env, "cold_fold1" if name == "jax_cold" else cache_arm, cache)
            command += ["--audit-initial-weights", "--diagnose-jax-steps", "1"]
            if padded:
                command.append("--medicai-jax-padding")
        else:
            env["KERAS_BACKEND"] = "torch"
        if training_only:
            command.append("--training-only")

        logfile = output / f"{name}.log"
        print(f"Starting {name}, fold {fold}", flush=True)
        start = perf_counter()
        with logfile.open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        report = {"returncode": proc.returncode, "process_seconds": perf_counter() - start}
        path = root / engine / "fit.json"
        if path.exists():
            report["fit"] = _read_json(path)
        if jax:
            report["train_cache"] = _step_log(
                logfile.read_text(encoding="utf-8", errors="replace"), "train_step"
            )
        if proc.returncode == 0 and not training_only:
            predictions = path.parent / "predictions"
            scores = {
                case: _score_case(
                    cases[case]["label"], predictions / f"{case}.nii.gz", upstream=upstream
                )
                for case in report["fit"]["split"]["val"]
            }
            report["region_mean"], report["foreground_mean"] = _score_means(scores)
        return report


def _summarize(arms: dict) -> dict:
    target = {
        name: arm for name, arm in arms.items() if name not in _SEEDS and arm["returncode"] == 0
    }
    if not target:
        return {"timings": {}, "cross_fold_cache_reuse_verified": False}
    baseline = next(iter(target.values()))["fit"]
    timings = {}
    for name, arm in target.items():
        fit = arm["fit"]
        for key in (*_CONTROLS, "precision", "effective_geometry", "mirroring"):
            if fit[key] != baseline[key]:
                raise ValueError(f"Unmatched {key}: {name}.")
        for key in ("name", "total_bytes"):
            if fit["gpu"][key] != baseline["gpu"][key]:
                raise ValueError(f"Unmatched GPU {key}: {name}.")
        if not 0 < fit["optimizer_updates"] <= fit["epochs"] * fit["train_steps"]:
            raise ValueError(f"Invalid update count: {name}.")
        phases = fit["fit_phases"]
        epochs = phases["training_epoch_batches"]
        if len(epochs) != fit["epochs"] or any(e["count"] != fit["train_steps"] for e in epochs):
            raise ValueError(f"Unmatched training batch schedule: {name}.")
        if phases["validation_batch_interval"]["count"] != fit["epochs"] * fit["val_steps"]:
            raise ValueError(f"Unmatched validation batch schedule: {name}.")
        timings[name] = {
            "preparation_seconds": fit["preparation_seconds"],
            "before_first_epoch_seconds": phases["before_first_epoch"]["total_seconds"],
            "first_training_batch_seconds": phases["training_batch_interval"]["first_seconds"],
            "training_epochs": epochs,
            "patch_validation_seconds": phases["validation_epoch"]["total_seconds"],
            "fit_seconds": fit["fit_seconds"],
            "process_seconds": arm["process_seconds"],
            "optimizer_updates": fit["optimizer_updates"],
        }
        if "prediction_seconds" in fit:
            timings[name]["holdout_prediction_export_seconds"] = fit["prediction_seconds"]
        if "prediction_phases" in fit:
            timings[name]["prediction_phases"] = fit["prediction_phases"]
            timings[name]["prediction_other_seconds"] = fit["prediction_other_seconds"]
        if name == "medicai_torch" and (fit["backend"] != "torch" or fit["jit_compile"]):
            raise ValueError("The MedicAI Torch arm must use the eager Torch backend.")
        if "padded_decoder_stages" in fit and bool(fit["padded_decoder_stages"]) != (
            name == "jax_padded_reused"
        ):
            raise ValueError(f"Unexpected decoder path: {name}.")
    if {"jax_cold", "jax_reused"} <= target.keys():
        if (
            target["jax_cold"]["fit"]["initial_weights_sha256"]
            != target["jax_reused"]["fit"]["initial_weights_sha256"]
        ):
            raise ValueError("Cold and reused target fits must start with the same weights.")

    def verified(seed_name, target_name):
        seed, reused = arms.get(seed_name), target.get(target_name)
        return bool(
            seed
            and reused
            and seed["returncode"] == 0
            and seed["fit"]["fold"] != reused["fit"]["fold"]
            and _reused_executable(seed["train_cache"], reused["train_cache"])
        )

    summary = {
        "timings": timings,
        "cross_fold_cache_reuse_verified": verified("jax_seed", "jax_reused"),
    }
    if "jax_padded_reused" in arms:
        summary["padded_cache_reuse_verified"] = verified("jax_padded_seed", "jax_padded_reused")
    if {"jax_reused", "jax_padded_reused"} <= target.keys():
        if (
            target["jax_reused"]["fit"]["initial_weights_sha256"]
            != target["jax_padded_reused"]["fit"]["initial_weights_sha256"]
        ):
            raise ValueError("Native and padded JAX fits must start with the same weights.")
    return summary


def main() -> None:
    """Run fresh processes and save each arm before comparing speed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--long-warm",
        action="store_true",
        help="Compare six-epoch CUDA/Torch and warm native/padded JAX fits.",
    )
    modes.add_argument(
        "--torch-training",
        action="store_true",
        help="Compare the three Torch fits without running holdout inference.",
    )
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = _find_cases(args.dataset_root, 12)
    arms = {}
    output = args.output_dir / "workflow_timing.json"
    if args.torch_training:
        names, epochs = _TORCH_TRAINING_ARMS, 6
    else:
        names, epochs = (_LONG_ARMS, 6) if args.long_warm else (_ARMS, 3)
    for name in names:
        arms[name] = _run_arm(
            name,
            args.dataset_root,
            args.work_dir,
            args.output_dir,
            cases,
            epochs=epochs,
            training_only=args.torch_training,
        )
        _write_json(output, {"arms": arms})
    summary = _summarize(arms)
    _write_json(output, {"arms": arms, **summary})
    if failures := [name for name, arm in arms.items() if arm["returncode"]]:
        raise RuntimeError(f"Timing arms failed: {failures}. See {output} and the per-arm logs.")


if __name__ == "__main__":
    main()
