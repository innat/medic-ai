from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_trained_inference import BareJaxTilePredictor
from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor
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
