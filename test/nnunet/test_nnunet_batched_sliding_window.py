import json
from types import SimpleNamespace

import keras
import numpy as np
import pytest
from keras import ops

from medicai.trainers.nnunet.inference import FinalOutputPredictor, predict_volume


@pytest.mark.unit
@pytest.mark.parametrize(
    ("shape", "patch"), [((5, 14), (8, 8)), ((5, 9, 14), (8, 8, 8))], ids=["2d", "3d"]
)
@pytest.mark.parametrize("tiles_per_call", [1, 2, 4])
def test_batched_sliding_window_matches_reference(shape, patch, tiles_per_call):
    from medicai.trainers.nnunet.sliding_window import stitch_windows

    class PositionSensitiveHead:
        def __init__(self):
            self.batch_sizes = []

        def predict_logits(self, inputs):
            self.batch_sizes.append(len(inputs))
            inputs = ops.convert_to_tensor(inputs)
            # Make overlapping predictions depend on the exact tile contents.
            offset = ops.mean(inputs, axis=tuple(range(1, len(inputs.shape) - 1)), keepdims=True)
            return ops.concatenate((inputs + offset, inputs - offset), axis=-1)

    image = np.random.default_rng(4).normal(size=(*shape, 1)).astype(np.float32)
    network = SimpleNamespace(patch_size=patch, spatial_dims=len(patch), n_classes=2)
    base_model, candidate_model = PositionSensitiveHead(), PositionSensitiveHead()
    baseline = predict_volume(
        base_model, image, network, overlap=0.5, mode="gaussian", padding_mode="constant", cval=0
    )
    candidate = stitch_windows(
        image,
        FinalOutputPredictor(candidate_model),
        patch,
        n_classes=2,
        overlap=0.5,
        tiles_per_call=tiles_per_call,
    )
    np.testing.assert_allclose(candidate, baseline.values, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(candidate > 0, baseline.values > 0)
    n_tiles = sum(base_model.batch_sizes)
    expected = [min(tiles_per_call, n_tiles - i) for i in range(0, n_tiles, tiles_per_call)]
    assert candidate_model.batch_sizes == expected


@pytest.mark.integration
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Tests the JAX timing arms.")
def test_benchmark_reloads_one_checkpoint_and_audits_tail(tmp_path, monkeypatch):
    import jax

    from benchmarks.nnunet_batched_sliding_window import run_medicai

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
            arm: run_medicai(SimpleNamespace(arm=arm, work=tmp_path, repeats=1, device="cpu"))
            for arm in ("seed", "baseline", "batch_1", "batch_4")
        }
    assert len({report["checkpoint_sha256"] for report in reports.values()}) == 1
    assert reports["batch_4"]["diagnostic"]["logit_devices"] == ["cpu"]
    assert reports["batch_4"]["diagnostic"]["tile_batches"] == [4, 2]
    assert reports["batch_1"]["parity"]["different_mask_voxels"] == 0
    assert reports["batch_4"]["parity"]["scores_outside_tolerance"] == 0
