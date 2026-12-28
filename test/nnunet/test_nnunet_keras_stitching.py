from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_keras_stitching import (
    KerasVolumeStitcher,
    prepare_windows,
    replay_cpu,
)
from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor, predict_volume
from medicai.trainers.nnunet.inference.tta import TTAConfig

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(keras.config.backend() != "jax", reason="Checks the compiled JAX probe."),
]

WINDOW = dict(overlap=0.5, mode="gaussian", padding_mode="constant", cval=-0.2)


def test_keras_stitch_matches_fp32_replay_with_overlaps_and_padding():
    _, info = prepare_windows(np.zeros((3, 9, 12, 1), np.float32), (6, 7, 8), **WINDOW)
    assert info["pad_size"][1] == [1, 2]
    assert len(info["slices"]) > 1
    tiles = (
        np.random.default_rng(7)
        .standard_normal((len(info["slices"]), 6, 7, 8, 3), dtype=np.float32)
        .astype(np.float16)
    )
    expected = replay_cpu(tiles, info)
    result = KerasVolumeStitcher(info, 3).predict_on_batch(tiles[None])
    assert result.shape == (1, 3, 9, 12, 3)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("tta", [(), ("mirror",)], ids=["no-tta", "mirror"])
def test_keras_stitch_matches_production_with_same_head_and_window_policy(tta):
    patch_size = (4, 5, 6)
    network = SimpleNamespace(patch_size=patch_size, spatial_dims=3, n_classes=2)
    image = np.random.default_rng(11).standard_normal((3, 7, 9, 2), dtype=np.float32)
    inputs = keras.Input((*patch_size, 2))
    # Edge effects make scores depend on tile boundaries and mirroring.
    final = keras.layers.Conv3D(2, 3, padding="same")(inputs)
    model = keras.Model(inputs, {"final": final, "aux_0": inputs})
    policy = TTAConfig.resolve(tta, network, {"run_metadata": {"inference_mirror_axes": [0, 1, 2]}})
    head = FinalOutputPredictor(model, tta=policy, jit_compile=True)
    expected = predict_volume(head, image, network, **WINDOW)
    padded, info = prepare_windows(image, patch_size, **WINDOW)
    stitcher = KerasVolumeStitcher(info, 2, head)

    result = stitcher.predict_on_batch(padded)[0]
    np.testing.assert_allclose(result, expected.values, atol=2e-6, rtol=1e-6)
    predict_function = stitcher.predict_function
    np.testing.assert_array_equal(stitcher.predict_on_batch(padded)[0], result)
    assert stitcher.predict_function is predict_function
