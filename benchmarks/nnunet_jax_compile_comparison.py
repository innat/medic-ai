"""Compare cold, cached, and no-autotune JAX nnU-Net fits on one GPU."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

_ARMS = ("cold", "warm_cache", "cold_no_autotune")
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
_TRAIN_MODULE = r"(?:jit\(train_step\)|jit_train_step|train_step)"
_HIT = re.compile(rf"Persistent compilation cache hit for '{_TRAIN_MODULE}' with key '([^']+)'")
_MISS = re.compile(rf"PERSISTENT COMPILATION CACHE MISS for '{_TRAIN_MODULE}' with key '([^']+)'")
_COMPILE = re.compile(rf"Finished XLA compilation of {_TRAIN_MODULE} in ([0-9.]+) sec")


def _arm_env(base: dict[str, str], name: str, cache_dir: Path) -> dict[str, str]:
    if name not in _ARMS:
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


def _train_step_log(log: str) -> dict:
    # JAX can print the same "Finished XLA compilation" message on a cache hit.
    return {
        "persistent_cache_hits": list(dict.fromkeys(_HIT.findall(log))),
        "persistent_cache_misses": list(dict.fromkeys(_MISS.findall(log))),
        "compile_or_load_seconds": [float(value) for value in dict.fromkeys(_COMPILE.findall(log))],
    }


def _reused_training_executable(cold: dict, warm: dict) -> bool:
    return bool(set(cold["persistent_cache_misses"]) & set(warm["persistent_cache_hits"]))


def _compare_controls(cold: dict, candidate: dict) -> list[str]:
    differences = [
        key for key in _SHARED_FIELDS if cold.get(key) is None or candidate.get(key) != cold[key]
    ]
    differences.extend(
        f"gpu.{key}"
        for key in ("name", "total_bytes")
        if cold.get("gpu", {}).get(key) is None
        or cold["gpu"][key] != candidate.get("gpu", {}).get(key)
    )
    return differences


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_arm(name: str, *, args, cache: Path, output: Path) -> dict:
    work = args.work_dir / name
    log_path = output / f"{name}.log"
    env = _arm_env(os.environ, name, cache)
    command = [
        sys.executable,
        "-m",
        "benchmarks.nnunet_paired_brats",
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
        "--diagnose-jax-steps",
        "4",
        "--audit-initial-weights",
    ]
    print(f"Starting {name}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        child = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    arm = {
        "returncode": child.returncode,
        "train_step_log": _train_step_log(log_text),
        "log": log_path.name,
    }
    fit = work / "medicai" / "fit.json"
    if fit.is_file():
        arm["fit"] = _read_json(fit)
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


def main() -> None:
    """Run fresh processes and retain both successful and failed experiment reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, mode=0o700)
    # Executables are only reused across our own subprocesses in this fresh private directory.
    cache = args.work_dir / "jax-cache"
    cache.mkdir(mode=0o700)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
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
    report["warm_reused_cold_training_executable"] = _reused_training_executable(cold_log, warm_log)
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
