from types import SimpleNamespace

import keras
import numpy as np
import pytest
from keras import ops

from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor, predict_volume
from medicai.trainers.nnunet.inference.tta import TTAConfig


@pytest.mark.unit
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Checks the JAX predict function.")
def test_inference_compiles_the_final_tile_head_once():
    inputs = keras.Input((4, 4, 1))
    final = keras.layers.Conv2D(2, 1, kernel_initializer="ones")(inputs)
    model = keras.Model(inputs, {"final": final, "aux_0": inputs})
    policy = TTAConfig.resolve(
        ["mirror"],
        SimpleNamespace(spatial_dims=2),
        {"run_metadata": {"inference_mirror_axes": [1]}},
    )
    predictor = FinalOutputPredictor(model, tta=policy)
    image = np.arange(16, dtype=np.float32).reshape(1, 4, 4, 1)

    actual = predictor.predict(image)
    predict_function = predictor.predict_function
    np.testing.assert_allclose(actual, predictor.predict_tensor(image))
    np.testing.assert_allclose(predictor.predict(image + 1), actual + 1)
    assert predictor.jit_compile is True
    assert predict_function is not None and predictor.predict_function is predict_function
    assert not model.compiled


@pytest.mark.unit
@pytest.mark.parametrize(
    ("shape", "patch"), [((5, 14), (8, 8)), ((5, 9, 14), (8, 8, 8))], ids=["2d", "3d"]
)
@pytest.mark.parametrize("tiles_per_call", [1, 2, 4])
def test_batched_sliding_window_matches_reference(shape, patch, tiles_per_call):
    from medicai.trainers.nnunet.inference.sliding_window import stitch_windows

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
