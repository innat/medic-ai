import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_frozen_fit import (
    freeze_batches,
    read_batches,
    snapshot_scores,
)


@pytest.mark.unit
def test_frozen_batches_require_each_class_and_distinct_inputs(tmp_path):
    image = np.zeros((2, 4, 8, 6, 1), dtype=np.float32)
    labels = np.broadcast_to(np.arange(4, dtype=np.int32)[None, :, None, None, None], image.shape)
    missing = {"final": np.minimum(labels, 2)}
    targets = {"final": labels, "aux_0": labels[:, ::2, ::2, ::2, :]}
    valid_batches = [(image + 1, targets), (image + 2, targets)]
    stream = iter([(image, missing), valid_batches[0], *valid_batches])
    directory = tmp_path / "batches"
    records = freeze_batches(stream, directory, count=2)
    recovered = read_batches(directory, records)
    for record, (actual_image, actual_targets), (expected_image, expected_targets) in zip(
        records, recovered, valid_batches, strict=True
    ):
        assert record["target_voxels"] == {"RV": 96, "MYO": 96, "LV": 96}
        np.testing.assert_array_equal(actual_image, expected_image)
        assert list(actual_targets) == ["final", "aux_0"]
        for name, expected in expected_targets.items():
            np.testing.assert_array_equal(actual_targets[name], expected)
    (directory / records[0]["file"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen batch bytes changed"):
        read_batches(directory, records)


@pytest.mark.unit
def test_snapshot_scores_pool_foreground_counts():
    targets = [np.array([0, 1, 1, 2]), np.array([1, 2, 3, 3])]
    predicted = [np.array([0, 0, 1, 2]), np.array([1, 2, 2, 3])]
    result = snapshot_scores([np.eye(4)[value] for value in predicted], targets)
    assert result == {
        "RV": {"target_voxels": 3, "predicted_voxels": 2, "dice": 0.8},
        "MYO": {"target_voxels": 2, "predicted_voxels": 3, "dice": 0.8},
        "LV": {"target_voxels": 2, "predicted_voxels": 1, "dice": 2 / 3},
    }
