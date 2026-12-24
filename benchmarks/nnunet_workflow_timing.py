"""Compare standard upstream CUDA and MedicAI JAX workflow timing on BraTS."""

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


def _run_arm(name: str, dataset: Path, work: Path, output: Path, cases: dict) -> dict:
    upstream = name.startswith("upstream_")
    engine = "upstream" if upstream else "medicai"
    fold = 0 if name == "jax_seed" else 1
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
            "3",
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
        else:
            # Both target arms enable caching; only one starts with seeded executables.
            cache = work / ("cold-cache" if name == "jax_cold" else "shared-cache")
            cache_arm = {
                "jax_seed": "seed_fold0",
                "jax_reused": "cached_fold1",
                "jax_cold": "cold_fold1",
            }
            env = _arm_env(env, cache_arm[name], cache)
            command += ["--audit-initial-weights", "--diagnose-jax-steps", "1"]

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
        if not upstream:
            report["train_cache"] = _step_log(
                logfile.read_text(encoding="utf-8", errors="replace"), "train_step"
            )
        if proc.returncode == 0:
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
        name: arm for name, arm in arms.items() if name != "jax_seed" and arm["returncode"] == 0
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
            "holdout_prediction_export_seconds": fit["prediction_seconds"],
            "process_seconds": arm["process_seconds"],
            "optimizer_updates": fit["optimizer_updates"],
        }
    if {"jax_cold", "jax_reused"} <= target.keys():
        if (
            target["jax_cold"]["fit"]["initial_weights_sha256"]
            != target["jax_reused"]["fit"]["initial_weights_sha256"]
        ):
            raise ValueError("Cold and reused target fits must start with the same weights.")
    seed = arms.get("jax_seed")
    reuse = False
    if seed and seed["returncode"] == 0 and "jax_reused" in target:
        reused = target["jax_reused"]
        reuse = seed["fit"]["fold"] != reused["fit"]["fold"] and _reused_executable(
            seed["train_cache"], reused["train_cache"]
        )
    return {"timings": timings, "cross_fold_cache_reuse_verified": reuse}


def main() -> None:
    """Run five fresh processes and save each arm before comparing speed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = _find_cases(args.dataset_root, 12)
    arms = {}
    output = args.output_dir / "workflow_timing.json"
    for name in _ARMS:
        arms[name] = _run_arm(name, args.dataset_root, args.work_dir, args.output_dir, cases)
        _write_json(output, {"arms": arms})
    summary = _summarize(arms)
    _write_json(output, {"arms": arms, **summary})
    if failures := [name for name, arm in arms.items() if arm["returncode"]]:
        raise RuntimeError(f"Timing arms failed: {failures}. See {output} and the per-arm logs.")


if __name__ == "__main__":
    main()
