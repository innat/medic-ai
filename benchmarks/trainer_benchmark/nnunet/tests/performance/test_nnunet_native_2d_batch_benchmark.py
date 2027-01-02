import keras
import numpy as np
import pytest

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(keras.config.backend() != "jax", reason="Tests JAX mixed-precision fit"),
]


def test_fit_audit_counts_batches_when_loss_scaling_skips_updates():
    pytest.importorskip("psutil")
    from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_native_2d_batch_augmentation import (
        EpochTimer,
        FitBatchCount,
    )

    model = keras.Sequential(
        [keras.layers.Dense(1, use_bias=False, dtype="mixed_float16", kernel_initializer="ones")]
    )
    optimizer = keras.optimizers.LossScaleOptimizer(
        keras.optimizers.SGD(0.01), initial_scale=2.0**17
    )
    model.compile(optimizer=optimizer, loss="mse", metrics=[FitBatchCount()], jit_compile=True)
    timer = EpochTimer()
    inputs = np.ones((4, 1), dtype=np.float32)
    history = model.fit(
        inputs, np.zeros_like(inputs), batch_size=1, epochs=2, verbose=0, callbacks=[timer]
    )
    report = timer.summarize(history.history, epochs=2, steps_per_epoch=4, mixed_precision=True)
    assert report["fit_batches_per_epoch"] == [4, 4]
    assert report["fit_optimizer_updates_per_epoch"] == [1, 4]
    assert report["fit_skipped_updates_per_epoch"] == [3, 0]
    with pytest.raises(ValueError, match="fit batch counts"):
        timer.summarize(history.history, epochs=2, steps_per_epoch=5, mixed_precision=True)
