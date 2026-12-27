from types import SimpleNamespace

import keras
import numpy as np
import pytest
from scipy.special import expit

from medicai.trainers.nnunet import TaskSpec
from medicai.trainers.nnunet.inference.predictor import (
    FinalOutputPredictor,
    PreparedVolume,
    VolumePrediction,
    export_prediction,
    predict_volume,
)
from medicai.trainers.nnunet.models.unet import UNet


@pytest.mark.parametrize("rank, activation", [(2, "softmax"), (3, "sigmoid")])
def test_builtin_logits_reuse_the_trained_head(rank, activation):
    model = UNet(
        spatial_dims=rank,
        n_pooling=2,
        base_filters=2,
        max_filters=8,
        n_classes=2,
        output_activation=activation,
    )
    image = np.random.default_rng(2).normal(size=(1, *(8,) * rank, 1)).astype(np.float32)
    probabilities = model(image, training=False)
    logits = model.predict_logits(image)
    actual = keras.ops.convert_to_numpy(keras.activations.get(activation)(logits))
    assert set(probabilities) == {"final", "aux_0"}
    np.testing.assert_allclose(
        actual, keras.ops.convert_to_numpy(probabilities["final"]), atol=1e-6
    )


class _WindowModel:
    def predict_logits(self, x):
        # Only the first position of the flipped or unflipped window matters.
        return keras.ops.ones_like(x) * x[:, :1, :1, :]

    def __call__(self, x, training=False):
        return keras.ops.sigmoid(self.predict_logits(x))


def test_custom_unet_head_does_not_implicitly_opt_in_to_logits():
    class CustomUNet(UNet):
        def call(self, x, training=False):
            return {"final": keras.ops.full_like(x, 0.75)}

    model = CustomUNet(spatial_dims=2, n_pooling=2, base_filters=2, max_filters=8)
    predictor = FinalOutputPredictor(model)
    assert not predictor.from_logits
    result = predictor.predict(np.zeros((1, 8, 8, 1), dtype=np.float32))
    np.testing.assert_allclose(keras.ops.convert_to_numpy(result), 0.75)
    with pytest.raises(ValueError, match="requires a callable predict_logits"):
        FinalOutputPredictor(model, score_space="logits")


def test_logit_windows_and_mirrors_merge_before_activation_and_export(tmp_path):
    from medicai.trainers.nnunet.inference.tta import TTAConfig

    image = np.tile(np.arange(-4, 2, dtype=np.float32)[None, :, None], (4, 1, 1))
    net = SimpleNamespace(spatial_dims=2, patch_size=(4, 4), n_classes=1)
    policy = TTAConfig.resolve(["mirror"], net, {"run_metadata": {"inference_mirror_axes": [1]}})
    prediction = predict_volume(
        _WindowModel(),
        image,
        net,
        overlap=0.5,
        mode="constant",
        padding_mode="constant",
        cval=0,
        tta=policy,
    )
    # First window combines -4 and -1; second combines -2 and 1.
    expected = np.broadcast_to(np.array([-2.5, -2.5, -1.5, -1.5, -0.5, -0.5]), (4, 6))
    assert prediction.from_logits
    np.testing.assert_allclose(prediction.values[..., 0], expected)

    volume = PreparedVolume(
        image,
        (4, 6),
        (slice(0, 4), slice(0, 6)),
        None,
        tmp_path / "input.npy",
        (0, 1),
        (0, 1),
        (1, 1),
    )
    task = TaskSpec("binary", ["MR"], {"background": 0, "foreground": 1})
    scores = tmp_path / "scores.npz"
    export_prediction(volume, prediction, task, tmp_path / "mask.npy", scores)
    with np.load(scores) as archive:
        np.testing.assert_allclose(archive["probabilities"][..., 0], expit(expected), atol=1e-6)


def test_windows_are_evenly_distributed_between_image_edges():
    image = np.broadcast_to(np.arange(110, dtype=np.float32)[None, :, None], (4, 110, 1))
    net = SimpleNamespace(spatial_dims=2, patch_size=(4, 64), n_classes=1)
    prediction = predict_volume(
        _WindowModel(), image, net, overlap=0.5, mode="constant", padding_mode="constant", cval=0
    )
    # Upstream uses [0, 23, 46], not a stride of 32 with the last tile moved to 46.
    np.testing.assert_allclose(
        prediction.values[:, [22, 23, 46, 64, 109], 0], np.tile([0, 11.5, 23, 34.5, 46], (4, 1))
    )
    legacy = predict_volume(
        _WindowModel(),
        image,
        net,
        overlap=0.5,
        mode="constant",
        padding_mode="constant",
        cval=0,
        window_policy="fixed_stride",
    )
    assert legacy.window_policy == "fixed_stride"
    np.testing.assert_array_equal(legacy.values[:, 64, 0], [39] * 4)


def test_gaussian_windows_use_integer_centers_and_unclipped_weights():
    image = np.broadcast_to(np.arange(6, dtype=np.float32)[None, :, None], (4, 6, 1))
    net = SimpleNamespace(spatial_dims=2, patch_size=(4, 4), n_classes=1)
    prediction = predict_volume(
        _WindowModel(), image, net, overlap=0.5, mode="gaussian", padding_mode="constant", cval=0
    )
    # The two tile scores are 0 and 2. At column 2, coefficients come from
    # local columns 2 and 0, relative to a center at 2 and sigma of 0.5.
    expected = 2 * np.exp(-8.0) / (1 + np.exp(-8.0))
    np.testing.assert_allclose(prediction.values[:, 2, 0], expected, rtol=1e-6)


def test_logits_are_resized_before_sigmoid_and_decoding(tmp_path):
    logits = np.broadcast_to(np.array([[[-6.0], [2.0]]], dtype=np.float32), (2, 2, 1))
    volume = PreparedVolume(
        logits,
        (2, 4),
        (slice(0, 2), slice(0, 4)),
        None,
        tmp_path / "input.npy",
        (0, 1),
        (0, 1),
        (1, 1),
    )
    task = TaskSpec("binary", ["MR"], {"background": 0, "foreground": 1})
    mask, archive_path = tmp_path / "mask.npy", tmp_path / "scores.npz"
    export_prediction(
        volume, VolumePrediction(logits, from_logits=True), task, mask, archive_path
    )
    expected = np.broadcast_to(np.array([-6.0, -4.0, 0.0, 2.0]), (2, 4))
    np.testing.assert_array_equal(np.load(mask), expected > 0)
    with np.load(archive_path) as archive:
        np.testing.assert_allclose(archive["probabilities"][..., 0], expit(expected), atol=1e-6)
