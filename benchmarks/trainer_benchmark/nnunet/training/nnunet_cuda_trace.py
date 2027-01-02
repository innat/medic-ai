"""Summarize a warm CUDA trace exported by Nsight Systems."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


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


def summarize_collectives(devices: dict, steps: int) -> dict:
    """Pair ordered NCCL kernels from a warmed, single-process two-GPU trace.

    Launch timing is a proxy for replica arrival. The joint interval is not
    a measurement of wire time, and unmatched sequences are not safe to pair.
    """
    if steps < 1 or len(devices) != 2:
        raise ValueError("Collective pairing needs two GPUs and a positive step count.")
    device_ids = sorted(devices)
    sequences = [sorted(devices[device]["collectives"]) for device in device_ids]
    spans = [devices[device]["other"] for device in device_ids]
    names = [[name for _, _, name in events] for events in sequences]
    if not names[0] or names[0] != names[1]:
        raise ValueError("NCCL kernel sequences do not match across GPUs.")
    kernels_per_step, remainder = divmod(len(names[0]), steps)
    if not kernels_per_step or remainder or names[0] != names[0][:kernels_per_step] * steps:
        raise ValueError("Expected the same ordered NCCL kernels in every captured step.")
    if any(
        after[0] < before[1] for events in sequences for before, after in zip(events, events[1:])
    ):
        raise ValueError("Overlapping NCCL kernels cannot be paired by device order.")

    phases = [{"pre_peer": [], "joint": [], "tail": []} for _ in sequences]
    arrival_skews = []
    disjoint_pairs = 0
    for a, b in zip(*sequences):
        late = max(a[0], b[0])
        early_finish = min(a[1], b[1])
        arrival_skews.append(late - min(a[0], b[0]))
        disjoint_pairs += early_finish <= late
        for (start, end, _), device_phases in zip((a, b), phases):
            if start < min(late, end):
                device_phases["pre_peer"].append((start, min(late, end)))
            if late < early_finish:
                device_phases["joint"].append((late, early_finish))
            if max(late, early_finish) < end:
                device_phases["tail"].append((max(late, early_finish), end))

    scale = 1e6 * steps
    return {
        "steps": steps,
        "kernels_per_step": kernels_per_step,
        "pairs_without_joint_activity": disjoint_pairs,
        "summed_arrival_skew_ms_per_step": sum(arrival_skews) / scale,
        "joint_ms_per_step": active_time(phases[0]["joint"]) / scale,
        "devices": {
            str(device): {
                "ms_per_step": {
                    phase: active_time(intervals) / scale for phase, intervals in timing.items()
                },
                "ms_per_step_without_other_kernels": {
                    phase: (active_time(other + intervals) - active_time(other)) / scale
                    for phase, intervals in timing.items()
                },
            }
            for device, timing, other in zip(device_ids, phases, spans)
        },
    }


def summarize_trace(path: Path, *, steps: int | None = None) -> dict:
    """Summarize GPU kernel activity and optionally pair NCCL launch intervals."""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute(
            "SELECT k.deviceId, k.start, k.end, s.value "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.demangledName=s.id"
        ).fetchall()
    if not rows:
        raise ValueError("No CUDA kernel events in the capture.")
    devices = defaultdict(lambda: {"nccl": [], "other": [], "collectives": []})
    for device, start, end, name in rows:
        groups = devices[device]
        if "nccl" in (name or "").lower():
            groups["nccl"].append((start, end))
            groups["collectives"].append((start, end, name))
        else:
            groups["other"].append((start, end))
    report = {}
    for device, groups in devices.items():
        spans = groups["nccl"] + groups["other"]
        counts = {kind: len(groups[kind]) for kind in ("nccl", "other")}
        times = {kind: active_time(groups[kind]) for kind in counts}
        report[str(device)] = {
            "kernels": counts,
            "active_ms": {kind: value / 1e6 for kind, value in times.items()},
            "both_active_ms": (sum(times.values()) - active_time(spans)) / 1e6,
            "kernel_span_ms": (max(right for _, right in spans) - min(left for left, _ in spans))
            / 1e6,
        }
    result = {"devices": report}
    if steps is not None:
        result["collectives"] = summarize_collectives(devices, steps)
    return result


def main() -> None:
    """Read an Nsight SQLite database and write a small JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--steps", type=int, help="Pair two-GPU NCCL kernels across this many updates."
    )
    args = parser.parse_args()
    report = summarize_trace(args.trace, steps=args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
