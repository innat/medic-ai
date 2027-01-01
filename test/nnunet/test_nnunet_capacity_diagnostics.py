import keras
import numpy as np
from scipy.special import softmax

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_logit_precision import (
    compare_scores,
    reference_resize,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_drive_memory_stages import (
    load_batch,
    measured_batch,
    save_batch,
)
from medicai.trainers.nnunet.transforms.spatial import resampling


def test_export_probe_separates_resampling_from_softmax():
    upstream = np.array([[0.0, 0.5]], dtype=np.float32)
    medicai = upstream + np.array([[0.0, 0.01]], dtype=np.float32)
    reference = softmax(upstream, axis=-1)
    report = compare_scores(upstream, medicai, reference, 1e-5)
    assert report["max_softmax_only_error"] == 0
    assert report["max_resample_only_probability_error"] == report["max_probability_error"]
    assert report["probability_outliers"] == 2
    assert report["different_hard_voxels"] == 0


def test_fp64_grid_uses_nearest_on_the_coarse_axis():
    planes = np.broadcast_to(np.array([1.0, 3.0, 7.0])[:, None, None, None], (3, 2, 2, 1))
    resized = reference_resize(planes, (5, 3, 3), axis=0)
    assert resized.shape == (5, 3, 3, 1)
    np.testing.assert_array_equal(resized[:, 1, 1, 0], [1, 1, 3, 7, 7])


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


def test_frozen_batches_preserve_heads_and_validation_does_not_update(tmp_path):
    x = np.ones((2, 4, 4, 1), dtype=np.float32)
    y = {"final": np.zeros_like(x), "aux_0": np.ones_like(x[:, ::2, ::2])}
    path = tmp_path / "batch.npz"
    save_batch(path, x, y)
    batch = load_batch(path)
    np.testing.assert_array_equal(batch[0], x)
    for name in y:
        np.testing.assert_array_equal(batch[1][name], y[name])

    inputs = keras.Input((4, 4, 1))
    final = keras.layers.Conv2D(1, 1)(inputs)
    aux = keras.layers.AveragePooling2D(pool_size=2)(final)
    model = keras.Model(inputs, {"final": final, "aux_0": aux})
    model.compile(optimizer="sgd", loss={name: "mse" for name in y}, jit_compile=False)
    assert measured_batch(batch, "train", model)["loss"] >= 0
    assert int(keras.ops.convert_to_numpy(model.optimizer.iterations)) == 1
    assert measured_batch(batch, "validation", model)["loss"] >= 0
    assert int(keras.ops.convert_to_numpy(model.optimizer.iterations)) == 1
