import numpy as np
import pytest

from benchmarks.nnunet_fit_batches import _array_digest
from benchmarks.nnunet_jax_inference_drift import _compare
from benchmarks.nnunet_paired_brats import _write_json

pytestmark = pytest.mark.unit


def _captures(root):
    original = np.array([[[1.0, 0.0005, -2.0]]], dtype=np.float16)
    near = np.array([[[1.0, -0.0005, -2.0]]], dtype=np.float16)
    for phase in ("cold", "post_train"):
        for arm in ("native_a", "native_b", "padded"):
            logits = near if (phase, arm) == ("post_train", "native_b") else original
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
