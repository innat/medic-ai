"""Compare cold, cached, and no-autotune JAX nnU-Net fits on one GPU."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_loader_stages import (
    summarize_loader_steps,
    summarize_producers,
)

_ARMS = ("cold", "warm_cache", "cold_no_autotune")
_CROSS_FOLD_ARMS = {"seed_fold0": 0, "cached_fold1": 1, "cold_fold1": 1}
_LOADER_ARMS = {"seed_fold0": 0, "loader_async_fold1": 1, "loader_sync_fold1": 1}
_AUGMENTATION_ARMS = {
    "seed_fold0": 0,
    "aug_async_fold1": 1,
    "aug_ready_fold1": 1,
    "aug_substages_fold1": 1,
}
_CENTER_ARMS = {"seed_fold0": 0, "warp_then_crop_fold1": 1, "center_output_fold1": 1}
_FOLDS = _CROSS_FOLD_ARMS | _LOADER_ARMS | _AUGMENTATION_ARMS | _CENTER_ARMS
_STAGING = {
    "loader_async_fold1": "async",
    "loader_sync_fold1": "sync",
    "aug_async_fold1": "aug_async",
    "aug_ready_fold1": "aug_ready",
    "aug_substages_fold1": "aug_substages",
    "warp_then_crop_fold1": "async",
    "center_output_fold1": "async",
}
_SHARED_FIELDS = (
    "split",
    "fold",
    "configuration",
    "effective_geometry",
    "batch_size",
    "epochs",
    "train_steps",
    "val_steps",
    "seed",
    "precision",
    "backend_version",
    "keras_version",
    "architecture_audit",
    "initial_weights_sha256",
    "training_batches",
    "validation_batches",
)


def _arm_env(base: dict[str, str], name: str, cache_dir: Path) -> dict[str, str]:
    if name not in _ARMS and name not in _FOLDS:
        raise ValueError(f"Unknown compilation arm: {name!r}.")
    env = dict(base)
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    flags = env.get("XLA_FLAGS", "")
    if re.search(r"(?:^|\s)--xla_[^\s=]*autotun", flags):
        raise ValueError("Remove user-supplied XLA autotuning flags before the comparison.")
    env.update(
        KERAS_BACKEND="jax",
        PYTHONHASHSEED="0",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES="none",
        JAX_EXPLAIN_CACHE_MISSES="true",
        JAX_ENABLE_COMPILATION_CACHE="true" if name != "cold_no_autotune" else "false",
    )
    if name == "cold_no_autotune":
        env["XLA_FLAGS"] = f"{flags} --xla_gpu_autotune_level=0".strip()
    else:
        env.update(
            JAX_COMPILATION_CACHE_DIR=str(cache_dir),
            JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="1",
            JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
        )
    return env


def _step_log(log: str, step: str) -> dict:
    # JAX can print the same "Finished XLA compilation" message on a cache hit.
    module = rf"(?:jit\({step}\)|jit_{step}|{step})"
    hits = re.findall(rf"Persistent compilation cache hit for '{module}' with key '([^']+)'", log)
    misses = re.findall(
        rf"PERSISTENT COMPILATION CACHE MISS for '{module}' with key '([^']+)'", log
    )
    times = re.findall(rf"Finished XLA compilation of {module} in ([0-9.]+) sec", log)
    return {
        "persistent_cache_hits": list(dict.fromkeys(hits)),
        "persistent_cache_misses": list(dict.fromkeys(misses)),
        "compile_or_load_seconds": [float(value) for value in dict.fromkeys(times)],
    }


def _reused_executable(cold: dict, warm: dict) -> bool:
    return bool(set(cold["persistent_cache_misses"]) & set(warm["persistent_cache_hits"]))


def _compare_controls(cold: dict, candidate: dict, *, different_folds: bool = False) -> list[str]:
    varied = {"fold", "split", "initial_weights_sha256"} if different_folds else set()
    differences = [
        key
        for key in _SHARED_FIELDS
        if key not in varied and (cold.get(key) is None or candidate.get(key) != cold[key])
    ]
    differences.extend(
        f"gpu.{key}"
        for key in ("name", "total_bytes")
        if cold.get("gpu", {}).get(key) is None
        or cold["gpu"][key] != candidate.get("gpu", {}).get(key)
    )
    return differences


def _distinct_holdouts(seed: dict, target: dict) -> bool:
    if seed["fold"] == target["fold"]:
        return False
    left, right = seed["split"], target["split"]
    left_train, left_val = set(left["train"]), set(left["val"])
    right_train, right_val = set(right["train"]), set(right["val"])
    return (
        bool(left_val and right_val)
        and not (left_train & left_val or right_train & right_val or left_val & right_val)
        and (left_train | left_val) == (right_train | right_val)
    )


def _trace_summary(steps: list[dict]) -> list[dict]:
    summary = []
    for epoch in sorted({step["epoch"] for step in steps}):
        group = [step for step in steps if step["epoch"] == epoch]
        totals = {
            key: sum(step[key] for step in group)
            for key in ("input_wait_seconds", "step_wall_seconds", "callback_interval_seconds")
        }
        summary.append(
            {
                "epoch": epoch,
                **totals,
                "outside_step_seconds": totals["callback_interval_seconds"]
                - totals["step_wall_seconds"],
                "slowest_steps": sorted(
                    group, key=lambda step: step["callback_interval_seconds"], reverse=True
                )[:3],
            }
        )
    return summary


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_arm(name: str, *, args, cache: Path, output: Path) -> dict:
    work = args.work_dir / name
    log_path = output / f"{name}.log"
    env = _arm_env(os.environ, name, cache)
    command = [
        sys.executable,
        "-m",
        "benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats",
        "medicai",
        "--dataset-root",
        str(args.dataset_root),
        "--work-dir",
        str(work),
        "--cases",
        "12",
        "--epochs",
        "2",
        "--batch-size",
        "2",
        "--train-steps",
        "32",
        "--val-steps",
        "4",
        "--seed",
        "19",
        "--patch-size",
        "128",
        "128",
        "128",
        "--audit-initial-weights",
    ]
    if name in _FOLDS:
        command += ["--fold", str(_FOLDS[name]), "--trace-jax-fit"]
        if name in _STAGING:
            command += ["--loader-stages", _STAGING[name]]
        if name == "warp_then_crop_fold1":
            command += ["--full-grid-reference"]
    else:
        command += ["--diagnose-jax-steps", "4"]
    print(f"Starting {name}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        child = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    arm = {
        "returncode": child.returncode,
        "train_step_log": _step_log(log_text, "train_step"),
        "log": log_path.name,
    }
    fit = work / "medicai" / "fit.json"
    if fit.is_file():
        arm["fit"] = _read_json(fit)
    if name in _FOLDS:
        arm["test_step_log"] = _step_log(log_text, "test_step")
        if "fit" in arm:
            arm["fit_trace"] = {
                phase: _trace_summary(arm["fit"][f"jax_{phase}_step_probe"])
                for phase in ("training", "validation")
            }
            if name in _STAGING:
                arm["loader_stalls"] = {
                    phase: _loader_stalls(arm["fit"][f"jax_{phase}_step_probe"])
                    for phase in ("training", "validation")
                }
    summary = work / "medicai" / "predictions" / "summary.json"
    if summary.is_file():
        scores = _read_json(summary)
        arm.update(
            foreground_mean=scores["foreground_mean"],
            region_mean=scores["mean"],
            source_provenance=scores["source_provenance"],
        )
    if child.returncode:
        print(
            f"{name} exited with {child.returncode}:\n" + "\n".join(log_text.splitlines()[-20:]),
            flush=True,
        )
    else:
        print(f"Completed {name}: {arm['train_step_log']}", flush=True)
    return arm


def _cross_fold_checks(arms: dict) -> dict:
    seed, cached, cold = (arms[name] for name in _CROSS_FOLD_ARMS)
    return {
        "distinct_holdouts": _distinct_holdouts(seed["fit"], cached["fit"]),
        "seed_to_cached_control_differences": _compare_controls(
            seed["fit"], cached["fit"], different_folds=True
        ),
        "fold1_control_differences": _compare_controls(cold["fit"], cached["fit"]),
        "fold1_same_optimizer_updates": (
            cold["fit"]["optimizer_updates"] == cached["fit"]["optimizer_updates"]
        ),
        "reused_seed_train_executable": _reused_executable(
            seed["train_step_log"], cached["train_step_log"]
        ),
        "reused_seed_validation_executable": _reused_executable(
            seed["test_step_log"], cached["test_step_log"]
        ),
        "cold_fold1_matches_cached_train_key": _reused_executable(
            cold["train_step_log"], cached["train_step_log"]
        ),
    }


def _run_cross_fold(args: argparse.Namespace, cache: Path, output: Path) -> None:
    isolated = args.work_dir / "fold1-private-cache"
    isolated.mkdir(mode=0o700)
    arms = {}
    report = {"arms": arms, "scope": "Cross-fold JAX cache reuse and fit timing on one GPU."}
    path = output / "jax_cross_fold_comparison.json"
    for name in _CROSS_FOLD_ARMS:
        arms[name] = _run_arm(
            name, args=args, cache=isolated if name == "cold_fold1" else cache, output=output
        )
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if any(arm["returncode"] for arm in arms.values()):
        raise RuntimeError(f"A cross-fold arm failed; see {path}.")
    checks = report["checks"] = _cross_fold_checks(arms)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if (
        not checks["distinct_holdouts"]
        or checks["seed_to_cached_control_differences"]
        or checks["fold1_control_differences"]
    ):
        raise RuntimeError(f"The cross-fold control checks did not pass; see {path}.")


def _loader_stalls(steps: list[dict], *, threshold: float = 5.0) -> dict:
    stalls = [step for step in steps if step["input_wait_seconds"] >= threshold]
    return {
        "threshold_seconds": threshold,
        "count": len(stalls),
        "input_wait_seconds": sum(step["input_wait_seconds"] for step in stalls),
        "stages": summarize_loader_steps(stalls),
        "batch_positions": [[step["epoch"], step["batch"]] for step in stalls],
    }


def _producer_key(producer: dict) -> tuple[int, int]:
    return producer["seed"], producer["batch_index"]


def _staged_producers(steps: list[dict]) -> list[dict]:
    return [
        event["producer"]
        for step in steps
        for read in step["loader_reads"]
        for event in read["adapter_reads"]
    ]


def _staged_batch_keys(fit: dict, phase: str) -> list[tuple[int, int]]:
    return [_producer_key(row) for row in _staged_producers(fit[f"jax_{phase}_step_probe"])]


def _aligned_slow_producers(arms: dict, threshold: float = 5.0) -> dict:
    normal = arms["aug_async_fold1"]["fit"]["jax_training_step_probe"]
    selected = set(
        _producer_key(row)
        for row in _staged_producers(
            [step for step in normal if step["input_wait_seconds"] >= threshold]
        )
    )
    return {
        "baseline_input_wait_threshold_seconds": threshold,
        "baseline_producer_keys": sorted(selected),
        "arms": {
            name: summarize_producers(
                [
                    row
                    for row in _staged_producers(arm["fit"]["jax_training_step_probe"])
                    if _producer_key(row) in selected
                ]
            )
            for name, arm in arms.items()
            if name != "seed_fold0"
        },
    }


def _run_loader_stages(args: argparse.Namespace, cache: Path, output: Path, *, mode: str) -> None:
    arms = {}
    settings = {
        "loader_stage": (_LOADER_ARMS, "Normal vs synchronized GPU staging."),
        "augmentation_readiness": (
            _AUGMENTATION_ARMS,
            "Asynchronous vs explicitly synchronized CPU augmentation.",
        ),
        "center_output_fit": (_CENTER_ARMS, "Warp-then-crop vs center-only output in cached fits."),
    }
    arm_names, scope = settings[mode]
    report = {"arms": arms, "scope": scope}
    path = output / f"jax_{mode}_comparison.json"
    for name in arm_names:
        arms[name] = _run_arm(name, args=args, cache=cache, output=output)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if any(arm["returncode"] for arm in arms.values()):
        raise RuntimeError(f"A loader-stage arm failed; see {path}.")
    seed, normal, *diagnostics = arms.values()
    checks = report["checks"] = {
        "distinct_seed_holdouts": _distinct_holdouts(seed["fit"], normal["fit"]),
        "seed_control_differences": _compare_controls(
            seed["fit"], normal["fit"], different_folds=True
        ),
        "fold1_control_differences": sorted(
            {
                difference
                for arm in diagnostics
                for difference in _compare_controls(normal["fit"], arm["fit"])
            }
        ),
        "fold1_same_optimizer_updates": all(
            normal["fit"]["optimizer_updates"] == arm["fit"]["optimizer_updates"]
            for arm in diagnostics
        ),
        "fold1_same_staged_batch_keys": all(
            _staged_batch_keys(normal["fit"], phase) == _staged_batch_keys(arm["fit"], phase)
            for arm in diagnostics
            for phase in ("training", "validation")
        ),
        "training_executable_hits": {
            name: _reused_executable(seed["train_step_log"], arm["train_step_log"])
            for name, arm in arms.items()
            if name != "seed_fold0"
        },
    }
    if mode == "augmentation_readiness":
        report["aligned_slow_producers"] = _aligned_slow_producers(arms)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if (
        not checks["distinct_seed_holdouts"]
        or checks["seed_control_differences"]
        or checks["fold1_control_differences"]
        or not checks["fold1_same_optimizer_updates"]
        or not checks["fold1_same_staged_batch_keys"]
        or not all(checks["training_executable_hits"].values())
    ):
        raise RuntimeError(f"The loader-stage control checks did not pass; see {path}.")
    if mode == "center_output_fit":
        if (
            normal["fit"].get("center_output_enabled") is not False
            or arms["center_output_fold1"]["fit"].get("center_output_enabled") is not True
        ):
            raise RuntimeError("The two fits did not use the expected spatial output paths.")
        audit = output / "center_output_batch_parity.json"
        env = _arm_env(os.environ, "center_output_fold1", cache)
        env["JAX_PLATFORMS"] = "cpu"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_center_fit",
                "--work-dir",
                str(args.work_dir / "warp_then_crop_fold1" / "medicai"),
                "--report",
                str(audit),
            ],
            check=True,
            env=env,
        )
        report["batch_parity"] = _read_json(audit)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    """Run fresh processes and retain both successful and failed experiment reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cross-fold", action="store_true")
    mode.add_argument("--loader-stages", action="store_true")
    mode.add_argument("--augmentation-readiness", action="store_true")
    mode.add_argument("--center-output-fit", action="store_true")
    args = parser.parse_args()
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, mode=0o700)
    # Executables are only reused across our own subprocesses in this fresh private directory.
    cache = args.work_dir / "jax-cache"
    cache.mkdir(mode=0o700)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.cross_fold:
        _run_cross_fold(args, cache, output)
        return
    for flag, name in (
        (args.loader_stages, "loader_stage"),
        (args.augmentation_readiness, "augmentation_readiness"),
        (args.center_output_fit, "center_output_fit"),
    ):
        if flag:
            _run_loader_stages(args, cache, output, mode=name)
            return
    report = {
        "arms": {},
        "scope": "Matched JAX-only compiler diagnosis on one T4, not quality parity.",
    }
    for name in _ARMS:
        arm = _run_arm(name, args=args, cache=cache, output=output)
        if name != "cold" and "fit" in arm and "fit" in report["arms"]["cold"]:
            cold = report["arms"]["cold"]
            arm["control_differences"] = _compare_controls(cold["fit"], arm["fit"])
            arm["same_optimizer_updates"] = (
                cold["fit"]["optimizer_updates"] == arm["fit"]["optimizer_updates"]
            )
        report["arms"][name] = arm
        (output / "jax_compile_comparison.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    cold_log = report["arms"]["cold"]["train_step_log"]
    warm_log = report["arms"]["warm_cache"]["train_step_log"]
    report["warm_reused_cold_training_executable"] = _reused_executable(cold_log, warm_log)
    (output / "jax_compile_comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name in ("cold", "warm_cache"):
        if report["arms"][name]["returncode"]:
            raise RuntimeError(f"{name} failed; see {output / report['arms'][name]['log']}.")
    differences = report["arms"]["warm_cache"]["control_differences"]
    if differences:
        raise RuntimeError(f"The cold and cached runs did not match: {', '.join(differences)}.")


if __name__ == "__main__":
    main()
