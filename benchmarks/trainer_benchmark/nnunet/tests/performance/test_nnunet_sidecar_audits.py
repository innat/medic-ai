import sqlite3

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_cuda_trace import summarize_trace
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_cache_audit import compare_case

pytestmark = pytest.mark.unit


def test_cache_audit_compares_only_corresponding_voxels():
    labels = np.arange(4, dtype=np.int16).reshape(1, 2, 2)
    image = labels[..., None].astype(np.float32)
    geometry = dict(
        shape=[1, 2, 2],
        source_shape=[1, 2, 2],
        bbox=[[0, 1], [0, 2], [0, 2]],
        axes=[0, 1, 2],
        spacing=[3, 1, 1],
    )
    left = (image, labels, geometry)
    right = (image + 1, np.where(labels == 0, -1, labels), dict(geometry))
    matched = compare_case(left, right)
    assert matched["same_grid"] and matched["foreground_image_mae"] == 1.0
    assert matched["categorical_agreement"] == 1.0
    assert matched["outside_label_voxels"] == {"medicai": 0, "upstream": 1}
    assert matched["label_dice"] == {"RV": 1.0, "MYO": 1.0, "LV": 1.0}
    right[-1]["bbox"] = [[1, 2], [0, 2], [0, 2]]
    unmatched = compare_case(left, right)
    assert not unmatched["same_grid"] and "image_mae" not in unmatched


def test_cuda_trace_does_not_double_count_overlap_between_streams(tmp_path):
    path = tmp_path / "profile.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE StringIds(id INT, value TEXT)")
        connection.executemany(
            "INSERT INTO StringIds VALUES (?, ?)", [(0, "conv"), (1, "ncclDevKernel")]
        )
        connection.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId INT, start INT, end INT, demangledName INT)"
        )
        connection.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)",
            [
                (0, 0, 5_000_000, 0),
                (0, 3_000_000, 7_000_000, 1),
                (0, 6_000_000, 8_000_000, 1),
                (1, 0, 8_000_000, 0),
            ],
        )
    report = summarize_trace(path)["devices"]
    assert report["0"] == {
        "kernels": {"nccl": 2, "other": 1},
        "active_ms": {"nccl": 5.0, "other": 5.0},
        "both_active_ms": 2.0,
        "kernel_span_ms": 8.0,
    }
    assert report["1"]["active_ms"] == {"nccl": 0.0, "other": 8.0}


def test_cuda_trace_pairs_collectives_and_excludes_overlapped_work(tmp_path):
    path = tmp_path / "collectives.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE StringIds(id INT, value TEXT)")
        connection.executemany(
            "INSERT INTO StringIds VALUES (?, ?)", [(0, "conv"), (1, "ncclDevKernel_AllReduce")]
        )
        connection.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId INT, start INT, end INT, demangledName INT)"
        )
        events = [(0, 0, 8, 1), (1, 3, 7, 1), (0, 1, 4, 0), (1, 5, 6, 0)]
        connection.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)",
            [
                (gpu, (start + offset) * 10**6, (end + offset) * 10**6, name)
                for offset in (0, 20)
                for gpu, start, end, name in events
            ],
        )

    report = summarize_trace(path, steps=2)["collectives"]
    assert report["kernels_per_step"] == 1
    assert report["pairs_without_joint_activity"] == 0
    assert report["summed_arrival_skew_ms_per_step"] == 3
    assert report["joint_ms_per_step"] == 4
    assert report["devices"] == {
        "0": {
            "ms_per_step": {"pre_peer": 3, "joint": 4, "tail": 1},
            "ms_per_step_without_other_kernels": {"pre_peer": 1, "joint": 3, "tail": 1},
        },
        "1": {
            "ms_per_step": {"pre_peer": 0, "joint": 4, "tail": 0},
            "ms_per_step_without_other_kernels": {"pre_peer": 0, "joint": 3, "tail": 0},
        },
    }

    with pytest.raises(ValueError, match="every captured step"):
        summarize_trace(path, steps=3)
    with sqlite3.connect(path) as connection:
        connection.execute("INSERT INTO StringIds VALUES (2, 'ncclDevKernel_AllGather')")
        connection.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName = 2 "
            "WHERE deviceId = 1 AND start = 3000000"
        )
    with pytest.raises(ValueError, match="do not match"):
        summarize_trace(path, steps=2)
