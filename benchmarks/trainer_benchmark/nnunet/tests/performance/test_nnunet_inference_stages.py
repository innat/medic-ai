from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_inference_stages import (
    first_tile,
    run_resident,
    run_transfers,
    run_tta,
    run_windows,
)
from medicai.trainers.nnunet.utils.config import NetworkConfig


@pytest.mark.unit
def test_inference_probe_builds_a_center_padded_channel_last_tile():
    image = np.ones((3, 5, 8, 2), dtype=np.float32)
    tile = first_tile(image, (6, 6, 6))
    assert tile.flags.c_contiguous and tile.shape == (1, 6, 6, 6, 2)
    np.testing.assert_array_equal(tile[0, 1:4, :5], image[..., :6, :])
    assert not tile[0, :1].any() and not tile[0, 4:].any()


@pytest.fixture
def resident_fixture():
    class TileHead(keras.Model):
        def __init__(self):
            super().__init__()
            self.projection = keras.layers.Conv3D(2, 2, padding="same")

        def call(self, x):
            return self.projection(x)

        def predict_logits(self, x):
            return self(x)

    network = NetworkConfig(patch_size=[4, 4, 4], n_classes=2, target_spacing=[1.0] * 3)
    model = TileHead()
    image = np.random.default_rng(21).normal(size=(5, 6, 7, 1)).astype(np.float32)
    tile = first_tile(image, (4, 4, 4))
    model(tile)
    return model, network, image, tile


@pytest.mark.integration
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Tests the JAX inference probes.")
def test_compute_transfer_window_and_tta_probes_have_matching_scores(resident_fixture):
    model, network, image, tile = resident_fixture
    resident = run_resident(model, tile, repeats=1)
    assert resident["scores"]["max_abs"] < 2e-6

    transfers = run_transfers(model, tile, repeats=1)
    assert transfers["input_bytes"] == tile.nbytes
    assert transfers["output_bytes"] == 2 * tile.nbytes
    assert len(transfers["d2h"]["warm_s"]) == 1

    windows = run_windows(model, network, image, SimpleNamespace(repeats=1, device="cpu"))
    assert all(arm["vs_direct"]["max_abs"] < 2e-6 for arm in windows.values())

    tta = run_tta(model, network, tile, {"mirror_axes": [0, 1, 2]}, repeats=1)
    assert [policy["views"] for policy in tta["policies"]] == [8, 4, 16]
    assert all(policy["vs_numpy"]["max_abs"] < 2e-6 for policy in tta["policies"])
    assert tta["policies"][1]["keras_jit_vs_numpy"]["max_abs"] < 2e-6
