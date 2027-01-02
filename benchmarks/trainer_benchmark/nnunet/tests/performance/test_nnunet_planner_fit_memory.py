import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_fit_memory import (
    network_pair,
    synthetic_batch,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("configuration", "patches", "batches"),
    [
        ("2d", ([320, 320], [320, 320]), (31, 32)),
        ("3d_fullres", ([112, 160, 160], [128, 160, 160]), (2, 2)),
    ],
)
def test_memory_probe_recreates_audited_boundary_plans(configuration, patches, batches):
    pair = network_pair(configuration)
    assert tuple(config.patch_size for config in pair) == patches
    assert tuple(config.batch_size for config in pair) == batches
    assert all(config.deep_supervision and config.n_classes == 3 for config in pair)


@pytest.mark.unit
@pytest.mark.parametrize("configuration", ["2d", "3d_fullres"])
def test_boundary_pairs_share_identical_input_voxels(configuration):
    pair = network_pair(configuration, smoke=True)
    before, after = pair
    x_small, y_small, small_hash = synthetic_batch(pair, before)
    x_large, y_large, large_hash = synthetic_batch(pair, after)
    overlap = (slice(before.batch_size), *(slice(size) for size in before.patch_size), slice(None))
    assert small_hash == large_hash
    np.testing.assert_array_equal(x_small, x_large[overlap])
    np.testing.assert_array_equal(y_small, y_large[overlap])
    assert set(np.unique(y_small)) == {0, 1, 2}
