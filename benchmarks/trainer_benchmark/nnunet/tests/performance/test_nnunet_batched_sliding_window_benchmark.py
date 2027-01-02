import json
from types import SimpleNamespace

import keras
import numpy as np
import pytest


@pytest.mark.integration
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Tests the JAX timing arms.")
def test_benchmark_reloads_one_checkpoint_and_audits_tail(tmp_path, monkeypatch):
    import jax

    from benchmarks.trainer_benchmark.nnunet.inference.nnunet_batched_sliding_window import (
        run_medicai,
    )

    monkeypatch.setattr(keras.mixed_precision, "set_global_policy", lambda _: None)
    image = np.random.default_rng(7).normal(size=(5, 9, 14, 1)).astype(np.float32)
    np.save(tmp_path / "input.npy", image)
    (tmp_path / "input.json").write_text(
        json.dumps(
            {
                "patch_size": [8, 8, 8],
                "n_classes": 2,
                "preprocessed_shape_cdhw": [1, 5, 9, 14],
                "preprocessed_sha256": "fixture",
                "regions_class_order": [1, 2],
                "architecture": {
                    "features_per_stage": [2, 4],
                    "strides": [[1, 1, 1], [2, 2, 2]],
                    "kernel_sizes": [[3, 3, 3], [3, 3, 3]],
                },
            }
        ),
        encoding="utf-8",
    )
    with jax.default_device(jax.devices("cpu")[0]):
        if jax.default_backend() != "cpu":
            pytest.skip("The timing smoke test requires the CPU backend.")
        reports = {
            arm: run_medicai(
                SimpleNamespace(arm=arm, work=tmp_path, repeats=1, device="cpu", jit_compile=False)
            )
            for arm in ("seed", "baseline", "batch_1", "batch_4")
        }
        compiled = run_medicai(
            SimpleNamespace(
                arm="baseline", work=tmp_path, repeats=1, device="cpu", jit_compile=True
            )
        )
    assert len({report["checkpoint_sha256"] for report in reports.values()}) == 1
    assert reports["batch_4"]["diagnostic"]["logit_devices"] == ["cpu"]
    assert reports["batch_4"]["diagnostic"]["tile_batches"] == [4, 2]
    assert reports["batch_1"]["parity"]["different_mask_voxels"] == 0
    audit = reports["batch_1"]["stitching_audit"]
    assert audit["same_input_tiles"] and audit["tiles"] == 6
    assert audit["replayed_logits"]["scores_outside_tolerance"] == 0
    assert audit["same_process_max_tile_difference"] == 0
    assert reports["batch_4"]["parity"]["scores_outside_tolerance"] == 0
    assert compiled["jit_compile"] and compiled["diagnostic"]["parameter_devices"] == ["cpu"]
    assert compiled["parity"]["max_absolute_error"] < 1e-4
