from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmarks import nnunet_workflow_timing as timing

pytestmark = pytest.mark.unit


def _fit():
    return {
        "fold": 1,
        "split": {"train": ["a"], "val": ["b"]},
        "configuration": "3d_fullres",
        "batch_size": 2,
        "epochs": 2,
        "train_steps": 2,
        "val_steps": 1,
        "seed": 19,
        "precision": "mixed_float16",
        "effective_geometry": {"patch_size": [128] * 3},
        "mirroring": False,
        "gpu": {"name": "T4", "total_bytes": 16000},
        "optimizer_updates": 4,
        "initial_weights_sha256": "same",
        "preparation_seconds": 10,
        "fit_seconds": 120,
        "prediction_seconds": 20,
        "fit_phases": {
            "before_first_epoch": {"total_seconds": 5},
            "training_batch_interval": {"first_seconds": 25},
            "validation_batch_interval": {"count": 2},
            "validation_epoch": {"total_seconds": 10},
            "training_epoch_batches": [
                {"count": 2, "total_seconds": 30, "median_seconds": 15},
                {"count": 2, "total_seconds": 10, "median_seconds": 5},
            ],
        },
    }


def test_timing_reports_startup_separately_and_verifies_cache_keys():
    arm = {"fit": _fit(), "returncode": 0, "process_seconds": 160}
    seed = {**deepcopy(arm), "train_cache": {"persistent_cache_misses": ["key"]}}
    seed["fit"]["fold"] = 0
    reused = {**deepcopy(arm), "train_cache": {"persistent_cache_hits": ["key"]}}
    result = timing._summarize({"jax_seed": seed, "jax_reused": reused, "jax_cold": arm})
    assert "jax_seed" not in result["timings"]
    assert result["cross_fold_cache_reuse_verified"]
    assert result["timings"]["jax_cold"]["first_training_batch_seconds"] == 25
    assert result["timings"]["jax_cold"]["training_epochs"][1]["median_seconds"] == 5
    reused["train_cache"]["persistent_cache_hits"] = ["unrelated"]
    assert not timing._summarize({"jax_seed": seed, "jax_reused": reused})[
        "cross_fold_cache_reuse_verified"
    ]


def test_timing_refuses_unmatched_target_folds():
    arm = {"fit": _fit(), "returncode": 0, "process_seconds": 160}
    other = deepcopy(arm)
    other["fit"]["split"] = {"train": ["b"], "val": ["a"]}
    with pytest.raises(ValueError, match="Unmatched split"):
        timing._summarize({"upstream_compiled": arm, "jax_reused": other})


def test_arm_commands_use_fresh_processes_and_separate_cold_cache(tmp_path, monkeypatch):
    calls = []

    def run(command, *, env, stdout, stderr, check):
        calls.append((command, env))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(timing.subprocess, "run", run)
    for name in timing._ARMS:
        timing._run_arm(name, tmp_path, tmp_path, tmp_path, {})

    seed, compiled, reused, eager, cold = calls
    assert compiled[0][-2:] == ["--upstream-mode", "cuda_default"]
    assert eager[0][-2:] == ["--upstream-mode", "cuda_eager"]
    assert "--fold" in seed[0] and seed[0][seed[0].index("--fold") + 1] == "0"
    flag = "JAX_COMPILATION_CACHE_DIR"
    assert seed[1][flag] == reused[1][flag] != cold[1][flag]
