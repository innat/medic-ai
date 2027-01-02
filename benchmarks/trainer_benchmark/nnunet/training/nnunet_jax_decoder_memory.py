"""Separate first-call and steady GPU memory for the JAX decoder experiments."""

import argparse
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_compile_comparison import (
    _arm_env,
    _reused_executable,
    _step_log,
)
from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_padded_fit import _run_arm
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _profile_fit,
    _read_json,
    _write_json,
)

_OPERATORS = ("shuffle", "shuffle_all")
_PHASES = ("first_call", "warmup", "steady")


def _measure_phases(
    train,
    ready,
    updates,
    *,
    batches,
    warmup,
    steps,
    memory_phase,
    first_context=nullcontext,
    clock=perf_counter,
) -> dict:
    """Keep one optimizer trajectory while taking separate sampled peaks."""
    elapsed = {}
    for name, indexes in zip(
        _PHASES, (range(1), range(1, warmup), range(warmup, warmup + steps)), strict=True
    ):
        samples = elapsed[name] = []
        if name == "steady":
            before = updates()
        with memory_phase(name), first_context() if name == "first_call" else nullcontext():
            for index in indexes:
                start = clock()
                loss = train(index % batches)
                ready(loss)
                samples.append(clock() - start)
    applied = updates() - before
    if not 0 < applied <= steps or not np.isfinite(float(loss)):
        raise RuntimeError("The memory probe did not produce finite optimizer updates.")
    return {
        "first_call_seconds": elapsed["first_call"][0],
        "warmup_calls": warmup,
        "timed_calls": steps,
        "timed_optimizer_updates": applied,
        "median_seconds": median(elapsed["steady"]),
        "final_loss": float(loss),
        "phase_call_seconds": elapsed,
    }


def _allocator_snapshot(device) -> dict:
    stats = device.memory_stats() or {}
    return {
        key: int(stats[key])
        for key in ("bytes_in_use", "peak_bytes_in_use")
        if stats.get(key) is not None
    }


def _fit(args) -> None:
    import jax
    import keras

    if keras.config.backend() != "jax":
        raise ValueError("Run the decoder memory probe with KERAS_BACKEND=jax.")
    keras.utils.set_random_seed(19)
    keras.mixed_precision.set_global_policy("mixed_float16")

    def measure(train, ready, updates, device, report):
        phases = report["memory_phases"] = {}

        @contextmanager
        def profile(name):
            phase = phases[name] = {"jax_allocator_before": _allocator_snapshot(device)}
            try:
                with _profile_fit(phase, sample_interval_seconds=0.02):
                    yield
            finally:
                phase["jax_allocator_after"] = _allocator_snapshot(device)

        return _measure_phases(
            train,
            ready,
            updates,
            batches=args.batches,
            warmup=args.warmup,
            steps=args.steps,
            memory_phase=profile,
            first_context=lambda: jax.log_compiles(True),
        )

    name = f"{args.arm}_{args.cache_state}"
    args.stage, args.device = args.arm, "gpu"
    _run_arm(
        args, args.work_dir, measure_training=measure, report_path=args.output_dir / f"{name}.json"
    )


def _compare(arms: dict) -> dict:
    reference = arms["shuffle_cold"]["fit"]
    controls = (
        "inputs",
        "targets",
        "weight_digests",
        "model_parameters",
        "geometry",
        "precision",
        "device",
        "runtime",
        "highest_decoder_stage",
    )
    cache_verified = {}
    for operator in _OPERATORS:
        cold, reused = (arms[f"{operator}_{state}"] for state in ("cold", "reused"))
        cache_verified[operator] = _reused_executable(cold["train_cache"], reused["train_cache"])
        if not cache_verified[operator]:
            raise ValueError(
                f"The reused {operator} fit did not load the cold training executable."
            )
    memory = {}
    for name, arm in arms.items():
        fit = arm["fit"]
        for key in controls:
            if fit[key] != reference[key]:
                raise ValueError(f"Mismatched {key}: {name}.")
        expected = reference["padded_decoder_stages"]
        if name.startswith("shuffle_all_"):
            expected = [*expected, reference["highest_decoder_stage"]]
        if fit["padded_decoder_stages"] != expected:
            raise ValueError(f"Unexpected decoder stages: {name}.")
        for key in ("warmup_calls", "timed_calls", "timed_optimizer_updates"):
            if fit["training_step"][key] != reference["training_step"][key]:
                raise ValueError(f"Mismatched {key}: {name}.")
        phases = fit["memory_phases"]
        memory[name] = {}
        for phase in _PHASES:
            gpu = phases[phase]["gpu"]
            if gpu["total_bytes"] != reference["memory_phases"][phase]["gpu"]["total_bytes"]:
                raise ValueError(f"Unmatched device capacity: {name}.")
            memory[name][phase] = {
                key: gpu[key]
                for key in (
                    "baseline_device_bytes",
                    "peak_sampled_device_bytes",
                    "end_device_bytes",
                    "memory_samples",
                )
            }
    deltas = {
        state: {
            phase: memory[f"shuffle_all_{state}"][phase]["peak_sampled_device_bytes"]
            - memory[f"shuffle_{state}"][phase]["peak_sampled_device_bytes"]
            for phase in _PHASES
        }
        for state in ("cold", "reused")
    }
    return {
        "cache_reuse_verified": cache_verified,
        "phase_device_memory": memory,
        "all_minus_lower_peak_device_bytes": deltas,
    }


def _study(args) -> None:
    command = [
        sys.executable,
        "-m",
        "benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_decoder_memory",
        "fit",
        "--work-dir",
        str(args.work_dir),
        "--output-dir",
        str(args.output_dir),
        "--batches",
        str(args.batches),
        "--warmup",
        str(args.warmup),
        "--steps",
        str(args.steps),
    ]
    arms = {}
    output = args.output_dir / "jax_decoder_memory.json"
    for operator in _OPERATORS:
        cache = args.work_dir / f"{operator}-cache"
        cache.mkdir(mode=0o700)
        for state in ("cold", "reused"):
            name = f"{operator}_{state}"
            print(f"Fresh CUDA training process: {name}", flush=True)
            log_path = args.output_dir / f"{name}.log"
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.run(
                    [*command, "--arm", operator, "--cache-state", state],
                    env=_arm_env(os.environ, "cold" if state == "cold" else "warm_cache", cache),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            result = {
                "returncode": process.returncode,
                "train_cache": _step_log(
                    log_path.read_text(encoding="utf-8", errors="replace"), "train_step"
                ),
            }
            path = args.output_dir / f"{name}.json"
            if path.is_file():
                result["fit"] = _read_json(path)
            arms[name] = result
            _write_json(output, {"arms": arms})
    if failures := [name for name, arm in arms.items() if arm["returncode"]]:
        raise RuntimeError(f"Some training arms failed: {failures}. See {output} and per-arm logs.")
    _write_json(output, {"arms": arms, **_compare(arms)})


def main() -> None:
    """Run the cold/reused pairs or profile one isolated CUDA process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "study"))
    parser.add_argument("--arm", choices=_OPERATORS)
    parser.add_argument("--cache-state", choices=("cold", "reused"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    if min(args.batches, args.steps) < 1 or args.warmup < 2:
        parser.error("Use positive batch and timing counts and at least two warmup steps.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "study":
        _study(args)
    elif args.arm and args.cache_state:
        _fit(args)
    else:
        parser.error("The fit stage requires an arm and cache state.")


if __name__ == "__main__":
    main()
