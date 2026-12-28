from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_trained_inference import (
    BareJaxTilePredictor,
    profile_window_pass,
)
from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor, predict_volume
from medicai.trainers.nnunet.inference.tta import TTAConfig


@pytest.mark.unit
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Checks the JAX-only tile candidate.")
@pytest.mark.parametrize(
    "tta",
    [(), ("mirror",), ("rot90",), ("mirror", "rot90")],
    ids=["no-tta", "mirror", "rot90", "combined"],
)
def test_bare_tile_graph_matches_direct_oriented_scores_and_reuses_compilation(tta):
    inputs = keras.Input((4, 4, 4, 1))
    outputs = keras.layers.Conv3D(2, 3, padding="same", kernel_initializer="ones")(inputs)
    model = keras.Model(inputs, {"final": outputs})
    policy = TTAConfig.resolve(
        tta,
        SimpleNamespace(spatial_dims=3, patch_size=(4, 4, 4), target_spacing=(1.0, 1.0, 1.0)),
        {"run_metadata": {"inference_mirror_axes": (0, 1, 2)}},
    )
    direct = FinalOutputPredictor(model, tta=policy, jit_compile=False)
    bare = BareJaxTilePredictor(model, tta=policy, score_space="probabilities")
    tile = np.arange(64, dtype=np.float32).reshape(1, 4, 4, 4, 1)
    np.testing.assert_allclose(bare.predict(tile), direct.predict(tile), rtol=1e-6)
    forward = bare.forward
    np.testing.assert_allclose(bare.predict(tile + 1), direct.predict(tile + 1), rtol=1e-6)
    assert bare.forward is forward


@pytest.mark.unit
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Checks compiled Keras JAX prediction.")
@pytest.mark.parametrize("tta", [(), ("mirror",)], ids=["no-tta", "mirror"])
@pytest.mark.parametrize("steps", [1, 2], ids=["single-step", "grouped-steps"])
def test_bounded_predict_preserves_tile_order_and_short_tail(tta, steps):
    inputs = keras.Input((4, 4, 4, 1))
    # Spatial pattern, not constant scores, exposes an incorrect tile order.
    features = keras.layers.Conv3D(2, 3, padding="same", kernel_initializer="ones")(inputs)
    model = keras.Model(inputs, {"final": features})
    network = SimpleNamespace(
        spatial_dims=3, patch_size=(4, 4, 4), n_classes=2, target_spacing=(1.0, 1.0, 1.0)
    )
    policy = TTAConfig.resolve(tta, network, {"run_metadata": {"inference_mirror_axes": [1]}})
    head = FinalOutputPredictor(model, tta=policy, jit_compile=True)
    # Five spatial starts, ending in a chunk with only one actual tile.
    image = np.arange(4 * 4 * 12, dtype=np.float32).reshape(4, 4, 12, 1)

    def call():
        return predict_volume(
            head, image, network, overlap=0.5, mode="gaussian", padding_mode="constant", cval=0
        )

    expected, baseline = profile_window_pass(head, "keras", call)
    head.compile(optimizer=None, jit_compile=True, steps_per_execution=steps)
    observed, candidate = profile_window_pass(head, "keras_grouped", call)
    np.testing.assert_allclose(observed.values, expected.values, rtol=1e-6)
    assert baseline["predict_api_calls"] == 5
    assert candidate["predict_api_calls"] == 2
