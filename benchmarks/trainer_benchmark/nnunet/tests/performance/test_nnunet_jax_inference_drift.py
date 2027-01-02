import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import _array_digest
from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_inference_drift import _compare
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _write_json

pytestmark = pytest.mark.unit


def _captures(root, phases=("cold", "post_train")):
    original = np.array([[[1.0, 0.0005, -2.0]]], dtype=np.float16)
    near = np.array([[[1.0, -0.0005, -2.0]]], dtype=np.float16)
    for phase in phases:
        for arm in ("native_a", "native_b", "padded"):
            logits = (
                near
                if (phase, arm) in {("post_train", "native_b"), ("cold", "padded")}
                else original
            )
            label = f"{phase}_{arm}"
            _write_json(
                root / f"{label}.json",
                {
                    "controls": {"inputs": ["same"], "weight_digests": ["same"]},
                    "padded_decoder_stages": [0] if arm == "padded" else [],
                    "optimizer_updates": 1 if phase == "post_train" else 0,
                    "training_steps": 1 if phase == "post_train" else 0,
                    "inference_digests": [_array_digest(logits)] * 2,
                },
            )
            for repeat in range(2):
                np.save(root / f"{label}_{repeat}.npy", logits, allow_pickle=False)


def test_inference_drift_compares_independent_and_same_process_controls(tmp_path):
    _captures(tmp_path)
    report = _compare(tmp_path)
    assert report["between_processes"]["cold"]["native_a_vs_native_b"]["inference_exact_match"]
    fresh_native = report["between_processes"]["post_train"]["native_a_vs_native_b"]
    assert not fresh_native["inference_exact_match"]
    assert fresh_native["inference_matches"]
    assert fresh_native["raw_voxels_changed"] == 1
    assert fresh_native["raw_region_entries_changed"] == 1
    assert report["between_processes"]["post_train"]["native_a_vs_padded"]["inference_exact_match"]
    assert not report["cold_vs_post_train"]["native_b"]["inference_exact_match"]
    assert all(row["inference_exact_match"] for row in report["same_process_repeats"].values())


def test_inference_drift_rejects_mislabeled_artifacts(tmp_path):
    _captures(tmp_path)
    np.save(tmp_path / "cold_native_a_1.npy", np.zeros((1, 1, 3), dtype=np.float16))
    with pytest.raises(ValueError, match="artifact for cold_native_a"):
        _compare(tmp_path)


def test_inference_only_and_trainer_builds_are_compared_separately(tmp_path):
    phases = ("cold", "inference_only")
    _captures(tmp_path, phases)
    report = _compare(tmp_path, phases=phases)
    assert not report["between_processes"]["cold"]["native_a_vs_padded"]["inference_exact_match"]
    assert report["between_processes"]["inference_only"]["native_a_vs_padded"][
        "inference_exact_match"
    ]
    assert not report["inference_only_vs_cold"]["padded"]["inference_exact_match"]
    assert report["inference_only_vs_cold"]["native_a"]["inference_exact_match"]


def test_inference_only_loads_frozen_weights_without_a_trainer(tmp_path, monkeypatch):
    import keras

    from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_inference_drift import (
        _inference_only_model,
    )
    from benchmarks.trainer_benchmark.nnunet.training.nnunet_matched_backend import _freeze
    from medicai.trainers.nnunet.models import blocks
    from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
    from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
    from medicai.trainers.nnunet.utils.config import NetworkConfig, nnUNetPlan

    def reject_training(*args, **kwargs):
        pytest.fail("Inference-only weights must load without a training probe.")

    config = NetworkConfig(
        patch_size=[4, 4, 4],
        n_pooling=2,
        base_filters=2,
        max_filters=4,
        n_modalities=1,
        pool_op_kernel_sizes=[[2, 2, 2], [2, 2, 2]],
    )
    (tmp_path / "source").mkdir()
    nnUNetPlan(plan_3d_fullres=config, selected_configuration="3d_fullres").to_json(
        tmp_path / "source" / "nnunet_plans.json"
    )

    def source_model(_):
        model = build_unet_from_config(config)
        model(keras.Input(batch_shape=(1, 4, 4, 4, 1)), training=True)
        return model

    _freeze(tmp_path, build_model=source_model, weights_path=tmp_path / "inference.weights.h5")
    monkeypatch.setattr(nnUNetTrainer, "derive_output_spec", reject_training)
    monkeypatch.setattr(blocks, "padded_conv3d_transpose", reject_training)
    with keras.device("cpu"):
        native, native_digests = _inference_only_model(tmp_path, enabled=False)
        padded, padded_digests = _inference_only_model(tmp_path, enabled=True)
        assert native_digests == padded_digests
        assert not getattr(padded, "compiled", False)
        assert [block.jax_padded_upsampling for block in padded.decoder_blocks] == [True, False]
        image = np.ones((1, 4, 4, 4, 1), dtype=np.float32)
        np.testing.assert_array_equal(
            keras.ops.convert_to_numpy(padded.predict_logits(image)),
            keras.ops.convert_to_numpy(native.predict_logits(image)),
        )
