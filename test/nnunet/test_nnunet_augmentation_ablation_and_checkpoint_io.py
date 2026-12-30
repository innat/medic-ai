import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_augmentation_ablation import (
    center_patch,
    common_patch_shape,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_drive_checkpoint_io import measure_saves


@pytest.mark.unit
def test_shared_crop_fits_both_policies_without_shifting_the_target_center():
    shape = common_patch_shape((4, 7, 8), (4, 13, 10), (4, 12, 13))
    assert shape == (4, 13, 14)
    image = np.arange(np.prod(shape), dtype=np.float32).reshape((*shape, 1))
    expected = image[:, 3:10, 3:11, :]
    np.testing.assert_array_equal(center_patch(image, (4, 7, 8)), expected)
    with pytest.raises(ValueError, match="central patch"):
        center_patch(image, (4, 15, 8))


@pytest.mark.integration
def test_checkpoint_probe_alternates_file_state_without_model_updates(tmp_path):
    pytest.importorskip("h5py")
    model = keras.Sequential([keras.Input((3,)), keras.layers.Dense(2)])
    model.compile(optimizer=keras.optimizers.SGD(momentum=0.9), loss="mse")
    model.optimizer.build(model.trainable_variables)
    model.optimizer.iterations.assign(9)
    state = model.get_weights()
    report = measure_saves(model, tmp_path / "benchmark", repeats=2)
    assert report["write_order"] == ["fresh", "overwrite", "overwrite", "fresh"]
    (size,) = {row["bytes"] for writes in report["writes"].values() for row in writes}
    assert size > 0
    assert report["file_contents"]["optimizer"]["datasets"] >= 2
    assert int(keras.ops.convert_to_numpy(model.optimizer.iterations)) == 9
    for before, after in zip(state, model.get_weights(), strict=True):
        np.testing.assert_array_equal(before, after)
