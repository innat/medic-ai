import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_frozen_fit import read_batches
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_stream_crossover import (
    capture_stream,
    epoch_orders,
    upstream_batch,
)

pytestmark = pytest.mark.unit


def native_batch(value=1, key="train"):
    shape = (2, 1, 4, 6, 8)
    images = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    labels = np.full(shape, value, dtype=np.int16)
    return {"data": images, "target": [labels, labels[:, :, ::2, ::2, ::2]], "keys": [key] * 2}


def test_reference_adapter_keeps_labels_bytes_and_head_order(tmp_path):
    batches = [native_batch(value) for value in (0, 3, 1, 2)]
    directory = tmp_path / "archive"
    records, layout = capture_stream(
        map(upstream_batch, batches), directory, count=4, allowed_cases={"train"}
    )
    assert layout == {
        "image": [2, 4, 6, 8, 1],
        "targets": {"final": [2, 4, 6, 8, 1], "aux_0": [2, 2, 3, 4, 1]},
    }
    assert [record["target_voxels"]["background"] for record in records] == [384, 0, 0, 0]
    assert [record["target_voxels"]["RV"] for record in records] == [0, 0, 384, 0]
    for original, (image, targets) in zip(batches, read_batches(directory, records), strict=True):
        np.testing.assert_array_equal(original["data"], np.moveaxis(image, -1, 1))
        assert list(targets) == ["final", "aux_0"]
        for native, frozen in zip(original["target"], targets.values(), strict=True):
            assert frozen.dtype == np.int32
            np.testing.assert_array_equal(native, np.moveaxis(frozen, -1, 1))


@pytest.mark.parametrize(
    "value,key,error",
    [(1, "held_out", "Unexpected cases"), (-1, "train", "Unexpected label ID")],
)
def test_capture_rejects_holdout_leakage_and_unexpected_labels(tmp_path, value, key, error):
    with pytest.raises(ValueError, match=error):
        capture_stream(
            [upstream_batch(native_batch(value, key))],
            tmp_path / "bad",
            count=1,
            allowed_cases={"train"},
        )


def test_crossover_order_uses_all_native_steps_once():
    assert epoch_orders(epochs=3, steps=3, count=9) == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    with pytest.raises(ValueError, match="Expected 9 captured batches"):
        epoch_orders(epochs=3, steps=3, count=8)
