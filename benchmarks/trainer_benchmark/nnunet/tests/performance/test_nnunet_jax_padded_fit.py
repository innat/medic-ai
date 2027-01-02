from types import SimpleNamespace

import keras
import numpy as np
import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("difference, passes", [(0.001, True), (0.5, False)])
def test_training_comparison_measures_inference_drift(tmp_path, difference, passes):
    from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import _array_digest
    from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_padded_fit import _compare
    from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _write_json

    metadata = {
        key: "same"
        for key in (
            "inputs",
            "targets",
            "weight_digests",
            "model_parameters",
            "geometry",
            "precision",
            "device",
            "runtime",
        )
    }
    for name, offset, stages in (("native", 0, []), ("padded", difference, [0])):
        logits = np.array([1.0 + offset, 2.0], dtype=np.float16)
        _write_json(
            tmp_path / f"padded_fit_{name}.json",
            {
                **metadata,
                "inference_digest": _array_digest(logits),
                "padded_decoder_stages": stages,
                "training_step": {
                    "timed_calls": 2,
                    "warmup_calls": 1,
                    "timed_optimizer_updates": 2,
                    "final_loss": 1.0,
                },
            },
        )
        np.savez(tmp_path / f"{name}_audit.npz", logits=np.ones(2), grad_0=np.ones(2))
        np.save(tmp_path / f"{name}_inference.npy", logits, allow_pickle=False)

    result = _compare(tmp_path)
    assert not result["inference_exact_match"]
    assert result["inference_relative_l2"] > 0
    assert result["inference_max_abs"] == pytest.approx(float(np.float16(1 + difference)) - 1)
    assert result["inference_matches"] is passes
    assert result["passes"] is passes


def test_padded_workaround_runs_compiled_native_training_step(tmp_path):
    if keras.config.backend() != "jax":
        pytest.skip("Requires the JAX backend.")
    from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_padded_fit import (
        _compare,
        _compiled_model,
        _run_arm,
    )
    from benchmarks.trainer_benchmark.nnunet.training.nnunet_matched_backend import _freeze
    from benchmarks.trainer_benchmark.nnunet.training.nnunet_resident_step import _read_batches
    from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _write_json
    from medicai.trainers.nnunet.utils.config import NetworkConfig, nnUNetPlan

    source = tmp_path / "source"
    source.mkdir()
    config = NetworkConfig(
        spatial_dims=3,
        patch_size=[4, 4, 4],
        n_pooling=2,
        base_filters=2,
        max_filters=8,
        pool_op_kernel_sizes=[[2, 2, 2], [2, 2, 2]],
        deep_supervision=True,
        n_classes=3,
        n_modalities=1,
        output_activation="sigmoid",
    )
    nnUNetPlan(
        task_type="region_based",
        plan_3d_fullres=config,
        output_channels=3,
        selected_configuration="3d_fullres",
        regions={"whole": [1, 2, 4], "core": [1, 4], "enhancing": [4]},
        regions_class_order=[2, 1, 4],
    ).to_json(source / "nnunet_plans.json")
    rng = np.random.default_rng(19)
    image = rng.standard_normal((1, 4, 4, 4, 1), dtype=np.float32)
    mask = (rng.random((1, 4, 4, 4, 3)) > 0.8).astype(np.float32)
    np.savez(tmp_path / "batch_0.npz", image=image, final=mask, aux_0=mask[:, ::2, ::2, ::2])
    _, digests = _read_batches(tmp_path, 1)
    _write_json(
        tmp_path / "prepared.json",
        {"inputs": digests, "effective_geometry": {"patch_size": [4, 4, 4]}},
    )
    keras.backend.clear_session()
    _freeze(tmp_path, build_model=_compiled_model)
    for stage in ("native", "padded"):
        keras.backend.clear_session()
        _run_arm(SimpleNamespace(stage=stage, device="cpu", batches=1, warmup=1, steps=2), tmp_path)
    report = _compare(tmp_path)
    assert report["passes"]
    assert report["inference_matches"]
    assert report["arms"]["padded"]["padded_decoder_stages"] == [0]
    assert report["arms"]["padded"]["training_step"]["timed_optimizer_updates"] == 2

    keras.backend.clear_session()
    _run_arm(
        SimpleNamespace(
            stage="shuffle", device="cpu", batches=1, warmup=1, steps=2, training_only=True
        ),
        tmp_path,
    )
    training_report = _compare(tmp_path, candidate="shuffle", training_only=True)
    assert training_report["passes"]
    assert "inference_matches" not in training_report
    assert not (tmp_path / "shuffle_inference.npy").exists()
    assert training_report["arms"]["shuffle"]["training_step"]["timed_optimizer_updates"] == 2

    keras.backend.clear_session()
    _run_arm(
        SimpleNamespace(
            stage="shuffle_all", device="cpu", batches=1, warmup=1, steps=2, training_only=True
        ),
        tmp_path,
    )
    incremental = _compare(
        tmp_path, baseline="shuffle", candidate="shuffle_all", training_only=True
    )
    assert incremental["passes"]
    assert incremental["arms"]["shuffle_all"]["padded_decoder_stages"] == [0, 1]
    assert incremental["arms"]["shuffle_all"]["training_step"]["timed_optimizer_updates"] == 2
    assert not (tmp_path / "shuffle_all_inference.npy").exists()

    candidate = incremental["arms"]["shuffle_all"]
    candidate["padded_decoder_stages"] = [1]
    _write_json(tmp_path / "padded_fit_shuffle_all.json", candidate)
    with pytest.raises(ValueError, match="must be the only added shuffle stage"):
        _compare(tmp_path, baseline="shuffle", candidate="shuffle_all", training_only=True)
