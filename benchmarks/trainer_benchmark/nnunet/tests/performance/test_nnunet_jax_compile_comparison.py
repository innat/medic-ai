import json
import os
import subprocess
import sys
from argparse import Namespace

import pytest

from benchmarks.trainer_benchmark.nnunet.training import (
    nnunet_jax_compile_comparison as compile_comparison,
)
from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_compile_comparison import (
    _SHARED_FIELDS,
    _aligned_slow_producers,
    _arm_env,
    _compare_controls,
    _cross_fold_checks,
    _reused_executable,
    _step_log,
    _trace_summary,
)

pytestmark = pytest.mark.unit


def test_compile_arms_isolate_cache_and_only_disable_autotuning_in_diagnostic(tmp_path):
    base = {"JAX_COMPILATION_CACHE_DIR": "external-cache", "XLA_FLAGS": "--xla_dump_hlo_as_text"}
    cold = _arm_env(base, "cold", tmp_path)
    assert cold == _arm_env(base, "warm_cache", tmp_path)
    assert cold["JAX_COMPILATION_CACHE_DIR"] == str(tmp_path)
    assert cold["JAX_ENABLE_COMPILATION_CACHE"] == "true"
    assert cold["XLA_FLAGS"] == base["XLA_FLAGS"]

    diagnostic = _arm_env(base, "cold_no_autotune", tmp_path)
    assert "JAX_COMPILATION_CACHE_DIR" not in diagnostic
    assert diagnostic["JAX_ENABLE_COMPILATION_CACHE"] == "false"
    assert diagnostic["XLA_FLAGS"] == f"{base['XLA_FLAGS']} --xla_gpu_autotune_level=0"
    assert base["JAX_COMPILATION_CACHE_DIR"] == "external-cache"


@pytest.mark.parametrize(
    "flag", ["--xla_gpu_autotune_level=0", "--xla_gpu_load_autotune_results_from=x"]
)
def test_inherited_autotuning_flags_are_rejected(flag, tmp_path):
    with pytest.raises(ValueError, match="Remove user-supplied XLA autotuning flags"):
        _arm_env({"XLA_FLAGS": flag}, "cold", tmp_path)


def test_compile_timing_is_not_cache_reuse_evidence():
    cold = _step_log(
        "PERSISTENT COMPILATION CACHE MISS for 'jit(train_step)' with key 'shared'\n"
        "Finished XLA compilation of jit(train_step) in 220.0 sec\n",
        "train_step",
    )
    different_key = _step_log(
        "Persistent compilation cache hit for 'jit_train_step' with key 'different'\n"
        "Persistent compilation cache hit for 'jit(predict_step)' with key 'shared'\n"
        "Finished XLA compilation of jit(train_step) in 0.045 sec\n",
        "train_step",
    )
    assert different_key["compile_or_load_seconds"] == [0.045]
    assert different_key["persistent_cache_hits"] == ["different"]
    assert not _reused_executable(cold, different_key)


def test_controls_require_initial_weights_and_gpu_match():
    cold = dict.fromkeys(_SHARED_FIELDS, 1)
    cold.update(gpu={"name": "test", "total_bytes": 1})
    assert _compare_controls(cold, cold.copy()) == []
    changed = {**cold, "gpu": {"name": "other", "total_bytes": 1}}
    changed.pop("initial_weights_sha256")
    assert _compare_controls(cold, changed) == ["initial_weights_sha256", "gpu.name"]


def test_cross_fold_reuse_is_distinct_from_the_same_fold_control():
    base = dict.fromkeys(_SHARED_FIELDS, 1)
    base.update(gpu={"name": "test", "total_bytes": 1}, optimizer_updates=64)
    seed = {**base, "fold": 0, "split": {"train": ["b", "c"], "val": ["a"]}}
    target = {
        **base,
        "fold": 1,
        "split": {"train": ["a", "c"], "val": ["b"]},
        "initial_weights_sha256": "fold1",
    }
    train_miss = _step_log(
        "PERSISTENT COMPILATION CACHE MISS for 'jit_train_step' with key 'trained'", "train_step"
    )
    train_hit = _step_log(
        "Persistent compilation cache hit for 'jit_train_step' with key 'trained'", "train_step"
    )
    val_miss = _step_log(
        "PERSISTENT COMPILATION CACHE MISS for 'jit_test_step' with key 'tested'", "test_step"
    )
    empty = _step_log("", "test_step")
    arms = {
        "seed_fold0": {"fit": seed, "train_step_log": train_miss, "test_step_log": val_miss},
        "cached_fold1": {"fit": target, "train_step_log": train_hit, "test_step_log": empty},
        "cold_fold1": {
            "fit": target.copy(),
            "train_step_log": train_miss,
            "test_step_log": val_miss,
        },
    }
    assert _cross_fold_checks(arms) == {
        "distinct_holdouts": True,
        "seed_to_cached_control_differences": [],
        "fold1_control_differences": [],
        "fold1_same_optimizer_updates": True,
        "reused_seed_train_executable": True,
        "reused_seed_validation_executable": False,
        "cold_fold1_matches_cached_train_key": True,
    }
    arms["cached_fold1"]["fit"] = {**target, "split": seed["split"]}
    checks = _cross_fold_checks(arms)
    assert not checks["distinct_holdouts"]
    assert checks["fold1_control_differences"] == ["split"]


def test_trace_reports_per_epoch_input_waits_and_not_just_first_batch():
    steps = [
        dict(
            epoch=epoch,
            batch=batch,
            input_wait_seconds=wait,
            step_wall_seconds=wait + 1,
            callback_interval_seconds=wait + 2,
        )
        for epoch, batch, wait in ((1, 1, 2), (1, 2, 0), (2, 1, 0), (2, 2, 12))
    ]
    first, second = _trace_summary(steps)
    assert first["input_wait_seconds"] == 2
    assert first["outside_step_seconds"] == 2
    assert second["slowest_steps"][0]["batch"] == 2
    assert second["input_wait_seconds"] == 12
    assert second["outside_step_seconds"] == 2


def test_slow_producers_align_by_sampler_key_even_when_stall_positions_move():
    def step(index, wait, producer_seconds):
        producer = {
            "seed": 19,
            "batch_index": index,
            "producer_seconds": producer_seconds,
            "batch_assembly_seconds": producer_seconds,
            "patches": [],
        }
        return {
            "input_wait_seconds": wait,
            "loader_reads": [{"adapter_reads": [{"producer": producer}]}],
        }

    normal, diagnostic = [step(0, 0, 1), step(1, 8, 9)], [step(0, 9, 10), step(1, 0, 3)]
    result = _aligned_slow_producers(
        {
            "seed_fold0": {},
            "aug_async_fold1": {"fit": {"jax_training_step_probe": normal}},
            "aug_ready_fold1": {"fit": {"jax_training_step_probe": diagnostic}},
        }
    )
    assert result["baseline_producer_keys"] == [(19, 1)]
    assert result["arms"]["aug_async_fold1"]["producer_seconds"] == 9
    assert result["arms"]["aug_ready_fold1"]["producer_seconds"] == 3


def test_cross_fold_cold_control_gets_an_empty_independent_cache(tmp_path, monkeypatch):
    cache = tmp_path / "shared"
    cache.mkdir()
    calls = []

    def run_arm(name, *, args, cache, output):
        calls.append((name, cache))
        assert cache.is_dir()
        if name == "seed_fold0":
            (cache / "seed-executable").touch()
        elif name == "cached_fold1":
            assert (cache / "seed-executable").exists()
        else:
            assert not list(cache.iterdir())
        return {"returncode": 1 if name == "cold_fold1" else 0}

    monkeypatch.setattr(compile_comparison, "_run_arm", run_arm)
    with pytest.raises(RuntimeError, match="A cross-fold arm failed"):
        compile_comparison._run_cross_fold(Namespace(work_dir=tmp_path), cache, tmp_path)
    assert calls == [
        ("seed_fold0", cache),
        ("cached_fold1", cache),
        ("cold_fold1", tmp_path / "fold1-private-cache"),
    ]
    report = json.loads((tmp_path / "jax_cross_fold_comparison.json").read_text())
    assert report["arms"]["cold_fold1"]["returncode"] == 1


def test_train_step_cache_reuse_is_visible_across_fresh_jax_processes(tmp_path):
    pytest.importorskip("jax")
    code = """
import jax
import jax.numpy as jnp

@jax.jit
def train_step(x):
    return x * x + 1

x = jnp.arange(8, dtype=jnp.float32)
with jax.log_compiles(True):
    jax.block_until_ready(train_step(x))
"""
    cache = tmp_path / "private"
    cache.mkdir(mode=0o700)
    reports = []
    for name in ("cold", "warm_cache"):
        env = _arm_env(os.environ, name, cache)
        env.update(JAX_PLATFORMS="cpu", JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0")
        process = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120
        )
        assert process.returncode == 0, process.stderr
        reports.append(_step_log(process.stderr, "train_step"))
    assert _reused_executable(*reports), reports
