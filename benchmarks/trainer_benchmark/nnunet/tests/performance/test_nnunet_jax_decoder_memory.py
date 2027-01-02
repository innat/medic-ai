import sys
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace

import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_decoder_memory import (
    _compare,
    _measure_phases,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _profile_fit

pytestmark = pytest.mark.unit


def test_device_samples_are_preserved_when_a_training_phase_fails(monkeypatch):
    used = iter((100, 200))
    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda _: object(),
        nvmlDeviceGetName=lambda _: "T4",
        nvmlDeviceGetMemoryInfo=lambda _: SimpleNamespace(used=next(used), total=1024),
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    report = {}
    with pytest.raises(RuntimeError, match="training failed"):
        with _profile_fit(report, sample_interval_seconds=600):
            raise RuntimeError("training failed")
    assert report["gpu"]["baseline_device_bytes"] == 100
    assert report["gpu"]["peak_sampled_device_bytes"] == 200
    assert report["gpu"]["end_device_bytes"] == 200
    assert report["gpu"]["memory_samples"] == 2


def test_gpu_utilization_poll_records_compute_and_memory_activity(monkeypatch):
    sampled = Event()

    def utilization(_):
        sampled.set()
        return SimpleNamespace(gpu=87, memory=54)

    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda _: object(),
        nvmlDeviceGetName=lambda _: "T4",
        nvmlDeviceGetMemoryInfo=lambda _: SimpleNamespace(used=200, total=1024),
        nvmlDeviceGetUtilizationRates=utilization,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    samples = []
    with _profile_fit({}, sample_interval_seconds=0.001, utilization_samples=samples):
        assert sampled.wait(timeout=2)
    assert samples and all(time > 0 and (gpu, memory) == (87, 54) for time, gpu, memory in samples)


def test_memory_phases_do_not_reset_the_training_trajectory():
    events = []
    applied = 0

    @contextmanager
    def profile(name):
        events.append(f"begin:{name}")
        yield
        events.append(f"end:{name}")

    def train(index):
        nonlocal applied
        events.append(index)
        applied += 1
        return float(applied)

    def ready(_):
        events.append("ready")

    result = _measure_phases(
        train,
        ready,
        lambda: applied,
        batches=2,
        warmup=3,
        steps=2,
        memory_phase=profile,
        first_context=lambda: profile("log"),
    )
    assert events == [
        "begin:first_call",
        "begin:log",
        0,
        "ready",
        "end:log",
        "end:first_call",
        "begin:warmup",
        1,
        "ready",
        0,
        "ready",
        "end:warmup",
        "begin:steady",
        1,
        "ready",
        0,
        "ready",
        "end:steady",
    ]
    assert result["timed_optimizer_updates"] == 2
    assert result["final_loss"] == 5.0


def test_comparison_verifies_cache_hits_and_preserves_phase_specific_peaks():
    arms = {}
    for variant, offset in (("shuffle", 0), ("shuffle_all", 50)):
        for state in ("cold", "reused"):
            compile_peak = 1000 + offset if state == "cold" else 200
            peak = {"first_call": compile_peak, "warmup": 245, "steady": 250 + offset}
            arms[f"{variant}_{state}"] = {
                "train_cache": {
                    ("persistent_cache_misses" if state == "cold" else "persistent_cache_hits"): [
                        variant
                    ]
                },
                "fit": {
                    **dict.fromkeys(
                        (
                            "inputs",
                            "targets",
                            "weight_digests",
                            "model_parameters",
                            "geometry",
                            "precision",
                            "device",
                            "runtime",
                        ),
                        "same",
                    ),
                    "highest_decoder_stage": 1,
                    "padded_decoder_stages": [0] if variant == "shuffle" else [0, 1],
                    "training_step": {
                        "warmup_calls": 3,
                        "timed_calls": 2,
                        "timed_optimizer_updates": 2,
                    },
                    "memory_phases": {
                        phase: {
                            "gpu": {
                                "total_bytes": 2048,
                                "baseline_device_bytes": 50,
                                "peak_sampled_device_bytes": value,
                                "end_device_bytes": value,
                                "memory_samples": 3,
                            }
                        }
                        for phase, value in peak.items()
                    },
                },
            }
    summary = _compare(arms)
    assert summary["all_minus_lower_peak_device_bytes"] == {
        "cold": {"first_call": 50, "warmup": 0, "steady": 50},
        "reused": {"first_call": 0, "warmup": 0, "steady": 50},
    }
    arms["shuffle_all_reused"]["train_cache"]["persistent_cache_hits"] = ["different"]
    with pytest.raises(ValueError, match="did not load the cold training executable"):
        _compare(arms)
