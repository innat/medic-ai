import keras
import numpy as np
import pytest
from keras import ops

from medicai.losses.dice import CategoricalDiceLoss, SparseDiceLoss
from medicai.losses.dice_ce import BinaryDiceCELoss, CategoricalDiceCELoss, SparseDiceCELoss


def as_tensor(array, dtype=None):
    return ops.convert_to_tensor(np.asarray(array), dtype=dtype)


@pytest.mark.unit
def test_sparse_dice_ce_loss_is_low_for_good_predictions():
    y_true = as_tensor(np.array([[[[0], [1]], [[1], [2]]]], dtype=np.int32), dtype="int32")
    y_pred = as_tensor(
        np.array(
            [
                [
                    [[0.97, 0.02, 0.01], [0.02, 0.97, 0.01]],
                    [[0.01, 0.98, 0.01], [0.01, 0.01, 0.98]],
                ]
            ],
            dtype=np.float32,
        )
    )
    loss_fn = SparseDiceCELoss(from_logits=False, num_classes=3)
    loss = loss_fn(y_true, y_pred)
    assert float(ops.convert_to_numpy(loss)) < 0.2


@pytest.mark.unit
def test_sparse_dice_ce_passes_integer_class_indices_to_one_hot(monkeypatch):
    original = ops.one_hot
    observed = []

    def check_indices(indices, *args, **kwargs):
        observed.append(ops.convert_to_numpy(indices).dtype)
        return original(indices, *args, **kwargs)

    monkeypatch.setattr(ops, "one_hot", check_indices)
    labels = as_tensor([[[[0], [1]]]], dtype="int32")
    predictions = as_tensor([[[[0.9, 0.1], [0.1, 0.9]]]], dtype="float32")
    SparseDiceCELoss(from_logits=False, num_classes=2)(labels, predictions)

    assert observed == [np.dtype("int32")]


@pytest.mark.unit
def test_categorical_dice_ce_reduction_none_has_batch_class_shape():
    y_true_idx = np.array([[[[0], [1]], [[1], [2]]]], dtype=np.int32)
    y_true = ops.one_hot(as_tensor(np.squeeze(y_true_idx, axis=-1), dtype="int32"), num_classes=3)
    y_pred = as_tensor(ops.convert_to_numpy(y_true), dtype="float32")
    loss_fn = CategoricalDiceCELoss(from_logits=False, num_classes=3, reduction="none")
    loss = loss_fn(y_true, y_pred)
    assert tuple(ops.shape(loss)) == (1, 3)


@pytest.mark.unit
def test_binary_dice_ce_multilabel_logits_is_finite():
    y_true = as_tensor(
        np.array(
            [[[[[1, 0], [0, 1]], [[1, 1], [0, 0]]]]],
            dtype=np.float32,
        )
    )
    y_logit = as_tensor(
        np.array(
            [[[[[3.0, -3.0], [-3.0, 3.0]], [[2.0, 2.0], [-2.0, -2.0]]]]],
            dtype=np.float32,
        )
    )
    loss_fn = BinaryDiceCELoss(from_logits=True, num_classes=2)
    loss = loss_fn(y_true, y_logit)
    assert np.isfinite(float(ops.convert_to_numpy(loss)))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("loss_cls", "reference_cls", "bias", "target"),
    [
        (SparseDiceCELoss, keras.losses.SparseCategoricalCrossentropy, [-90.0, 1.0], [0]),
        (CategoricalDiceCELoss, keras.losses.CategoricalCrossentropy, [-90.0, 1.0], [1, 0]),
        (BinaryDiceCELoss, keras.losses.BinaryCrossentropy, [-90.0], [1]),
    ],
    ids=["sparse", "categorical", "binary"],
)
@pytest.mark.parametrize("policy", ["float32", "mixed_float16"])
@pytest.mark.parametrize("saturated", [False, True], ids=["ordinary", "saturated"])
def test_logits_match_keras_ce_value_and_weight_update(
    loss_cls, reference_cls, bias, target, policy, saturated
):
    bias = bias if saturated else [0.0, *bias[1:]]
    x = np.zeros((1, 1, 1, 1), dtype=np.float32)
    labels = np.array(target, dtype=np.int32).reshape(1, 1, 1, -1)

    def train(loss):
        head = keras.layers.Dense(
            len(bias),
            dtype=policy,
            kernel_initializer="zeros",
            bias_initializer=keras.initializers.Constant(bias),
        )
        model = keras.Sequential([keras.Input((1, 1, 1)), head])
        model.compile(
            optimizer=keras.optimizers.SGD(learning_rate=1.0),
            loss=loss,
            jit_compile=keras.config.backend() == "jax",
        )
        value = model.train_on_batch(x, labels, return_dict=True)["loss"]
        return float(value), ops.convert_to_numpy(head.bias)

    expected, expected_bias = train(reference_cls(from_logits=True, reduction="sum"))
    actual, actual_bias = train(
        loss_cls(from_logits=True, num_classes=len(bias), dice_weight=0, reduction="sum")
    )
    assert actual == pytest.approx(expected)
    if saturated:
        assert actual > 80
    assert actual_bias[0] > bias[0]
    np.testing.assert_allclose(actual_bias, expected_bias, atol=1e-6, rtol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("loss_cls", "dice_cls"),
    [(SparseDiceCELoss, SparseDiceLoss), (CategoricalDiceCELoss, CategoricalDiceLoss)],
    ids=["sparse", "one-hot"],
)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean", "sum_over_batch_size"])
def test_categorical_logits_normalize_all_classes_before_selection(loss_cls, dice_cls, reduction):
    ids = np.array([[[[2], [0], [1]]], [[[0], [2], [1]]]], dtype=np.int32)
    logits = np.array(
        [[[[80, 2, -80], [-3, 0, 3], [0, 7, -4]]], [[[2, 70, -3], [3, 0, -5], [8, 0, 0]]]],
        dtype=np.float32,
    )
    targets = np.eye(3, dtype=np.float32)[ids[..., 0]]
    labels = ids if loss_cls is SparseDiceCELoss else targets
    selected = [2, 0]
    cfg = dict(from_logits=True, num_classes=3, target_class_ids=selected)
    dice = ops.convert_to_numpy(dice_cls(**cfg, reduction="none")(labels, logits))
    log_probs = logits.astype(np.float64)
    log_probs -= np.logaddexp.reduce(log_probs, axis=-1, keepdims=True)
    ce = (-targets[..., selected] * log_probs[..., selected]).mean(axis=(1, 2))
    expected = 0.25 * dice + 0.75 * ce
    if reduction == "sum":
        expected = expected.sum()
    elif reduction == "mean":
        expected = expected.mean()
    elif reduction == "sum_over_batch_size":
        expected = expected.sum() / len(logits)
    actual = loss_cls(**cfg, reduction=reduction, dice_weight=0.25, ce_weight=0.75)(labels, logits)
    np.testing.assert_allclose(ops.convert_to_numpy(actual), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("loss_cls", "logits"),
    [
        (SparseDiceCELoss, [[90, -90], [-80, 80], [-15, 15]]),
        (BinaryDiceCELoss, [[-90], [80], [15]]),
    ],
    ids=["sparse", "binary"],
)
def test_logits_ce_excludes_ignored_voxels_from_values_and_denominator(loss_cls, logits):
    cfg = dict(from_logits=True, num_classes=len(logits[0]), reduction="none", dice_weight=0)
    labels = np.array([1, 9, 0], dtype=np.int32).reshape(1, 1, 1, 3, 1)
    logits = np.array(logits, dtype=np.float32).reshape(1, 1, 1, 3, -1)
    masked = loss_cls(**cfg, ignore_class_ids=9)
    actual = ops.convert_to_numpy(masked(labels, logits))
    expected = ops.convert_to_numpy(loss_cls(**cfg)(labels[..., [0, 2], :], logits[..., [0, 2], :]))
    np.testing.assert_allclose(actual, expected)
    assert np.sum(actual) > 40
    np.testing.assert_array_equal(ops.convert_to_numpy(masked(np.full_like(labels, 9), logits)), 0)


@pytest.mark.unit
def test_multilabel_bce_selects_channels_without_coupling_logits():
    labels = np.array([[[[1, 1, 0], [0, 1, 1]]]], dtype=np.float32)
    logits = np.array([[[[-70, 1, 90], [-1, 2, -3]]]], dtype=np.float32)
    selected = [2, 0]
    loss = BinaryDiceCELoss(
        from_logits=True, num_classes=3, target_class_ids=selected, dice_weight=0, reduction="none"
    )
    signed = np.where(labels[..., selected] == 1, -logits[..., selected], logits[..., selected])
    expected = np.logaddexp(0, signed).mean(axis=(1, 2))
    np.testing.assert_allclose(ops.convert_to_numpy(loss(labels, logits)), expected, rtol=1e-6)


@pytest.mark.unit
def test_probability_ce_keeps_existing_clipping_policy():
    loss = BinaryDiceCELoss(from_logits=False, num_classes=1, smooth=0.01, dice_weight=0)
    value = loss(as_tensor([[[[1.0]]]]), as_tensor([[[[0.0]]]]))
    assert float(ops.convert_to_numpy(value)) == pytest.approx(-np.log(0.01))
