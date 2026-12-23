import os
import subprocess
import sys

import pytest

from benchmarks.nnunet_jax_compile_comparison import (
    _SHARED_FIELDS,
    _arm_env,
    _compare_controls,
    _reused_training_executable,
    _train_step_log,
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
    cold = _train_step_log(
        "PERSISTENT COMPILATION CACHE MISS for 'jit(train_step)' with key 'shared'\n"
        "Finished XLA compilation of jit(train_step) in 220.0 sec\n"
    )
    different_key = _train_step_log(
        "Persistent compilation cache hit for 'jit_train_step' with key 'different'\n"
        "Persistent compilation cache hit for 'jit(predict_step)' with key 'shared'\n"
        "Finished XLA compilation of jit(train_step) in 0.045 sec\n"
    )
    assert different_key["compile_or_load_seconds"] == [0.045]
    assert different_key["persistent_cache_hits"] == ["different"]
    assert not _reused_training_executable(cold, different_key)


def test_controls_require_initial_weights_and_gpu_match():
    cold = dict.fromkeys(_SHARED_FIELDS, 1)
    cold.update(gpu={"name": "test", "total_bytes": 1})
    assert _compare_controls(cold, cold.copy()) == []
    changed = {**cold, "gpu": {"name": "other", "total_bytes": 1}}
    changed.pop("initial_weights_sha256")
    assert _compare_controls(cold, changed) == ["initial_weights_sha256", "gpu.name"]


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
        reports.append(_train_step_log(process.stderr))
    assert _reused_training_executable(*reports), reports
