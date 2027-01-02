from types import SimpleNamespace

import keras
import numpy as np
import pytest
from scipy.special import expit, softmax

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_logit_precision import (
    reference_resize,
)
from medicai.trainers.nnunet import TaskSpec
from medicai.trainers.nnunet.inference.predictor import (
    FinalOutputPredictor,
    PreparedVolume,
    VolumePrediction,
    export_prediction,
    predict_volume,
)
from medicai.trainers.nnunet.models.unet import UNet
from medicai.trainers.nnunet.training.objectives import nnUNetDiceCELoss
from medicai.trainers.nnunet.transforms.spatial import resampling


@pytest.mark.parametrize("rank, activation", [(2, "softmax"), (3, "sigmoid")])
def test_mixed_precision_keeps_final_and_auxiliary_outputs_in_float32(rank, activation):
    policy = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        model = UNet(
            spatial_dims=rank,
            n_pooling=2,
            base_filters=2,
            max_filters=8,
            n_classes=2,
            output_activation=activation,
        )
        image = np.ones((1, *(8,) * rank, 1), dtype=np.float32)
        model(image, training=False)
        for head in model.seg_heads:
            head.conv.bias.assign([9.0, 0.0])
            head.conv.kernel.assign(np.zeros(head.conv.kernel.shape, dtype=np.float32))
            assert head.conv.compute_dtype == "float32"
        probabilities = model(image, training=True)
        assert model.stem.compute_dtype == "float16"
        assert set(probabilities) == {"final", "aux_0"}
        for result in probabilities.values():
            assert keras.backend.standardize_dtype(result.dtype) == "float32"
            assert np.max(keras.ops.convert_to_numpy(result)) < 1.0
        assert keras.backend.standardize_dtype(model.predict_logits(image).dtype) == "float32"

        task = "multi_class" if activation == "softmax" else "region_based"
        targets = {}
        for name, result in probabilities.items():
            if task == "multi_class":
                targets[name] = np.ones((*result.shape[:-1], 1), dtype=np.int32)
            else:
                targets[name] = np.zeros(result.shape, dtype=np.float32)
        model.compile(
            optimizer=keras.optimizers.SGD(0.1),
            loss={name: nnUNetDiceCELoss(task, 2, batch_dice=False) for name in probabilities},
            auto_scale_loss=False,
            jit_compile=False,
        )
        model.train_on_batch(image, targets)
        for head in model.seg_heads:
            assert keras.ops.convert_to_numpy(head.conv.bias.value)[0] < 9.0
    finally:
        keras.mixed_precision.set_global_policy(policy)


def test_plain_unet_matches_fixed_upstream_parameter_count():
    model = UNet(spatial_dims=2, n_pooling=2, base_filters=8, max_filters=32, n_classes=3)
    model(np.zeros((1, 16, 16, 1), dtype=np.float32))

    assert model.count_params() == 29_710
    blocks = [model.stem, *model.encoder_blocks]
    blocks.extend(decoder.double_conv for decoder in model.decoder_blocks)
    for block in blocks:
        for unit in (block.conv1, block.conv2):
            assert unit.conv.bias is not None
            assert unit.norm.gamma is not None
            assert unit.norm.beta is not None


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
        foreground = keras.ops.ones_like(x) * x[:, :1, :1, :]
        return keras.ops.concatenate((keras.ops.zeros_like(foreground), foreground), axis=-1)

    def __call__(self, x, training=False):
        return keras.ops.softmax(self.predict_logits(x), axis=-1)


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
    net = SimpleNamespace(spatial_dims=2, patch_size=(4, 4), n_classes=2)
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
    np.testing.assert_allclose(prediction.values[..., 1], expected)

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
    task = TaskSpec(["MR"], {"background": 0, "foreground": 1})
    scores = tmp_path / "scores.npz"
    export_prediction(volume, prediction, task, tmp_path / "mask.npy", scores)
    with np.load(scores) as archive:
        np.testing.assert_allclose(archive["probabilities"][..., 1], expit(expected), atol=1e-6)


def test_windows_are_evenly_distributed_between_image_edges():
    image = np.broadcast_to(np.arange(110, dtype=np.float32)[None, :, None], (4, 110, 1))
    net = SimpleNamespace(spatial_dims=2, patch_size=(4, 64), n_classes=2)
    prediction = predict_volume(
        _WindowModel(), image, net, overlap=0.5, mode="constant", padding_mode="constant", cval=0
    )
    # Upstream uses [0, 23, 46], not a stride of 32 with the last tile moved to 46.
    np.testing.assert_allclose(
        prediction.values[:, [22, 23, 46, 64, 109], 1], np.tile([0, 11.5, 23, 34.5, 46], (4, 1))
    )


def test_gaussian_windows_use_integer_centers_and_unclipped_weights():
    image = np.broadcast_to(np.arange(6, dtype=np.float32)[None, :, None], (4, 6, 1))
    net = SimpleNamespace(spatial_dims=2, patch_size=(4, 4), n_classes=2)
    prediction = predict_volume(
        _WindowModel(), image, net, overlap=0.5, mode="gaussian", padding_mode="constant", cval=0
    )
    # The two tile scores are 0 and 2. At column 2, coefficients come from
    # local columns 2 and 0, relative to a center at 2 and sigma of 0.5.
    expected = 2 * np.exp(-8.0) / (1 + np.exp(-8.0))
    np.testing.assert_allclose(prediction.values[:, 2, 1], expected, rtol=1e-6)


def test_two_class_logits_are_resized_before_softmax_and_decoding(tmp_path):
    foreground = np.broadcast_to(np.array([[[-6.0], [2.0]]], dtype=np.float32), (2, 2, 1))
    logits = np.concatenate((np.zeros_like(foreground), foreground), axis=-1)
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
    task = TaskSpec(["MR"], {"background": 0, "foreground": 1})
    mask, archive_path = tmp_path / "mask.npy", tmp_path / "scores.npz"
    export_prediction(volume, VolumePrediction(logits, from_logits=True), task, mask, archive_path)
    expected = np.broadcast_to(np.array([-6.0, -4.0, 0.0, 2.0]), (2, 4))
    np.testing.assert_array_equal(np.load(mask), expected > 0)
    with np.load(archive_path) as archive:
        np.testing.assert_allclose(archive["probabilities"][..., 1], expit(expected), atol=1e-6)


@pytest.mark.parametrize("coarse_axis", [None, 0], ids=["linear-3d", "separate-coarse-axis"])
def test_source_export_probability_matches_fp64_half_pixel_grid(tmp_path, coarse_axis):
    logits = np.random.default_rng(5).normal(0, 25, size=(4, 241, 17, 3)).astype(np.float32)
    shape = (7, 229, 23)
    volume = PreparedVolume(
        logits,
        shape,
        tuple(slice(0, size) for size in shape),
        None,
        tmp_path / "input.npy",
        array_order=(0, 1, 2),
        export_coarse_axis=coarse_axis,
    )
    task = TaskSpec(["MR"], {"background": 0, "rv": 1, "lv": 2})
    mask, scores = tmp_path / "mask.npy", tmp_path / "scores.npz"
    export_prediction(volume, VolumePrediction(logits, from_logits=True), task, mask, scores)

    expected = softmax(reference_resize(logits, shape, coarse_axis), axis=-1)
    np.testing.assert_array_equal(np.load(mask), expected.argmax(axis=-1))
    with np.load(scores) as archive:
        np.testing.assert_allclose(archive["probabilities"], expected, atol=1e-5, rtol=0)


def test_production_export_grid_preserves_fractional_interpolation():
    values = np.random.default_rng(3).normal(size=(4, 241, 17, 2)).astype(np.float32)
    target = (7, 229, 23)
    expected = reference_resize(values, target, axis=0)
    actual = resampling.resize_export_scores(values, target, coarse_axis=0)
    np.testing.assert_allclose(actual, expected, atol=5e-7)


def test_production_export_grid_falls_back_before_integer_overflow(monkeypatch):
    values = np.linspace(-2, 2, 32768, dtype=np.float32).reshape(1, 32768, 1)
    target = (1, 32769)
    resized = np.zeros((*target, 1), dtype=np.float32)

    def legacy_resize(scores, shape, *, coarse_axis=None):
        assert scores is values
        assert shape == target
        assert coarse_axis is None
        return resized

    monkeypatch.setattr(resampling, "resize_spatial", legacy_resize)
    assert resampling.resize_export_scores(values, target) is resized
