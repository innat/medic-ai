import json

import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_backend_comparison import compare_profiles

pytestmark = pytest.mark.unit


@pytest.fixture
def profile_pair(tmp_path):
    paths = []
    for backend, jit in (("tensorflow", False), ("jax", True)):
        path = tmp_path / backend
        path.mkdir()
        paths.append(path)
        run = {
            "dataset": "BraTS",
            "architecture": "test-architecture",
            "trainer": "test-trainer",
            "output_spec": {"target_type": "regions"},
            "network_config": {"patch_size": [128, 128, 128]},
            "training_config": {"n_epochs": 2},
            "compile_config": {"compile_kwargs": {"jit_compile": jit}},
            "run_metadata": {
                "batch_size": 2,
                "fold_train_cases": ["case2", "case3"],
                "fold_validation_cases": ["case1"],
                "steps_per_epoch": 250,
            },
        }
        profile = {
            "revision": "example-revision",
            "gpu_name": "Tesla T4",
            "configuration": "3d_fullres",
            "fold": 0,
            "keras_version": "3.16",
            "precision": "mixed_float16",
            "backend": backend,
            "runtime_version": "0.0",
            "jit_compile": jit,
            "augmentation_jit_compile": jit,
            "allocator_peak_bytes": 3 * 2**30,
            "fit_wall_seconds": 180.0,
            "optimizer_iterations": {"initial": 0, "final": 500},
            "checkpoint_reload": {"verified": True, "max_abs_error": 0.0},
            "loader_worker_times": {
                "train": {"augmentation": {"calls": 1000, "seconds": 250}, "npz_miss": {"calls": 4}}
            },
            "epochs": [
                {
                    "epoch": index,
                    "epoch_wall_seconds": seconds,
                    "batch_counts": {"train": 250, "validation": 50},
                    "train_loss": 0.5,
                    "val_loss": 0.6,
                }
                for index, seconds in enumerate((100.0, 80.0), start=1)
            ],
        }
        (path / "training_run.json").write_text(json.dumps(run), encoding="utf-8")
        (path / "epoch_profile.json").write_text(json.dumps(profile), encoding="utf-8")
    return paths


def test_backend_comparison_accepts_different_jit_settings(profile_pair):
    result = compare_profiles(*profile_pair)
    assert result["tensorflow"]["model_jit"] is False
    assert result["jax"]["model_jit"] is True
    assert result["jax"]["warm_epoch_seconds"] == 80.0
    assert result["jax"]["allocator_peak_gib"] == 3.0
    assert result["jax"]["optimizer_updates"] == 500


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"revision": "other"}, "revision"),
        ({"epochs": []}, "warm epochs"),
        ({"allocator_peak_bytes": None}, "allocator peak"),
    ],
    ids=["different-revision", "incomplete", "missing-memory"],
)
def test_backend_comparison_rejects_unmatched_or_incomplete_runs(profile_pair, change, error):
    path = profile_pair[1] / "epoch_profile.json"
    profile = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**profile, **change}), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        compare_profiles(*profile_pair)
