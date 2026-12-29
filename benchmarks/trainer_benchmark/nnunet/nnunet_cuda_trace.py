"""Summarize a warm CUDA trace exported by Nsight Systems."""

import argparse
import sqlite3
from collections import defaultdict
from pathlib import Path

from benchmarks.trainer_benchmark.nnunet.nnunet_planner_boundaries import save_json


def active_time(intervals: list[tuple[int, int]]) -> int:
    """Return active nanoseconds without double-counting overlapping streams."""
    ordered = sorted(intervals)
    if not ordered:
        return 0
    total = 0
    start, end = ordered[0]
    for left, right in ordered[1:]:
        if left > end:
            total += end - start
            start, end = left, right
        else:
            end = max(end, right)
    return total + end - start


def summarize_trace(path: Path) -> dict:
    """Report named NCCL and other CUDA kernel activity separately on each GPU."""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute(
            "SELECT k.deviceId, k.start, k.end, s.value "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.demangledName=s.id"
        ).fetchall()
    if not rows:
        raise ValueError("No CUDA kernel events in the capture.")
    devices = defaultdict(lambda: {"nccl": [], "other": []})
    for device, start, end, name in rows:
        devices[device]["nccl" if "nccl" in (name or "").lower() else "other"].append((start, end))
    report = {}
    for device, groups in devices.items():
        spans = groups["nccl"] + groups["other"]
        counts = {kind: len(intervals) for kind, intervals in groups.items()}
        times = {kind: active_time(intervals) for kind, intervals in groups.items()}
        report[str(device)] = {
            "kernels": counts,
            "active_ms": {kind: value / 1e6 for kind, value in times.items()},
            "both_active_ms": (sum(times.values()) - active_time(spans)) / 1e6,
            "kernel_span_ms": (max(right for _, right in spans) - min(left for left, _ in spans))
            / 1e6,
        }
    return {"devices": report}


def main() -> None:
    """Read an Nsight SQLite database and write a small JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    save_json(args.output, summarize_trace(args.trace))


if __name__ == "__main__":
    main()
