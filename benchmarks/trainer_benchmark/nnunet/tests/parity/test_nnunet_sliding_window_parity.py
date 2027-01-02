import json
from types import SimpleNamespace

import keras
import numpy as np
import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(keras.config.backend() != "torch", reason="Runs upstream with Torch."),
]


def test_shared_patch_network_matches_upstream_padding_steps_and_float32_stitching():
    pytest.importorskip("nnunetv2")
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    from benchmarks.trainer_benchmark.nnunet.inference.nnunet_sliding_window_parity import (
        compare_sliding_window,
    )

    predictor = nnUNetPredictor(
        device=torch.device("cpu"),
        use_mirroring=False,
        perform_everything_on_device=False,
        allow_tqdm=False,
    )
    predictor.configuration_manager = SimpleNamespace(patch_size=(8, 8, 8))
    predictor.label_manager = SimpleNamespace(num_segmentation_heads=2)
    # A padded convolution makes patch-local logits disagree at overlapped edges.
    predictor.network = torch.nn.Conv3d(1, 2, kernel_size=3, padding=1)
    with torch.no_grad():
        predictor.network.weight.copy_(torch.arange(54).reshape(2, 1, 3, 3, 3) / 53 - 0.5)
        predictor.network.bias.copy_(torch.tensor([-0.11, 0.23]))
    image = np.random.default_rng(27).normal(size=(1, 9, 14, 5)).astype(np.float32)

    report = compare_sliding_window(predictor, image)

    json.dumps(report, allow_nan=False)
    assert report["matches"]
    assert report["same_padding"]
    assert report["same_tile_starts"]
    assert report["same_gaussian_weights"]
    assert report["padded_shape"] == [9, 14, 8]
    assert report["padding"] == [[0, 0], [0, 0], [1, 2]]
    assert report["tile_starts"] == [[0, 1], [0, 3, 6], [0]]
    assert report["tiles"] == 6
    assert report["float32_reference"]["max_absolute_error"] < 1e-5
    assert report["upstream_native"]["scores_outside_tolerance"] > 0
    assert report["upstream_native"]["dtype"] == "float16"
