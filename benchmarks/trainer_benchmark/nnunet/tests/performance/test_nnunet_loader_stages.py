import gc
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_loader_stages import (
    LoaderStageProbe,
    summarize_loader_steps,
)
from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import probe_jax_steps
from benchmarks.trainer_benchmark.nnunet.training.nnunet_drive_distributed import (
    summarize_warm_input,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "synchronous", [False, True], ids=["production-overlap", "diagnostic-ready"]
)
def test_loader_probe_tracks_prefetched_work_without_misattributing_the_delivered_batch(
    synchronous,
):
    now = 0
    synchronized = []

    def ready(batch):
        nonlocal now
        now += 5
        synchronized.append(batch)

    probe = LoaderStageProbe(device_ready=ready if synchronous else None, clock=lambda: now)

    def load():
        nonlocal now
        now += 2

    def augment():
        nonlocal now
        now += 3

    traced_load = probe._producer_stage("case_load_seconds", load)
    traced_augment = probe._producer_stage("augmentation_call_seconds", augment)

    def sample_patch():
        nonlocal now
        traced_load()
        traced_augment()
        now += 4

    def sample_batch(dataset, index, *, seed):
        probe._patch(sample_patch)()
        return np.array([[index]]), np.zeros((1, 1))

    def submit(batch):
        nonlocal now
        now += 1
        return batch

    with ThreadPoolExecutor(max_workers=1) as workers:

        def grain_adapter():
            for index in range(2):
                yield workers.submit(probe._producer(sample_batch), None, index, seed=19).result()

        def one_ahead():
            host = probe._adapter(grain_adapter)()
            stage = probe._stage_device(submit)
            current, lookahead = stage(next(host)), stage(next(host))
            yield current
            yield lookahead

        records = []
        consume = probe_jax_steps(
            lambda state, iterator: next(iterator),
            records,
            limit=2,
            ready=lambda _: None,
            input_context=probe.input_read,
            clock=lambda: now,
        )
        iterator = one_ahead()
        assert consume(None, iterator)[0].item() == 0
        assert consume(None, iterator)[0].item() == 1

    assert len(synchronized) == (2 if synchronous else 0)
    assert records[0]["input_wait_seconds"] == (30 if synchronous else 20)
    assert records[1]["input_wait_seconds"] == 0
    first, second = [step["loader_reads"][0] for step in records]
    assert [event["producer"]["batch_index"] for event in first["adapter_reads"]] == [0, 1]
    assert second["adapter_reads"] == second["device_staging_calls"] == []
    stats = summarize_loader_steps(records)
    assert stats["adapter_reads"] == stats["matched_producers"] == stats["staging_calls"] == 2
    assert stats["case_load_seconds"] == 4
    assert stats["augmentation_call_seconds"] == 6
    assert stats["after_augmentation_seconds"] == 8
    assert stats["device_submission_seconds"] == 2
    assert stats["device_readiness_wait_seconds"] == (10 if synchronous else None)


def test_unused_keras_probe_batch_does_not_retain_a_host_array():
    probe = LoaderStageProbe()
    sample = probe._producer(lambda dataset, index, seed: (np.zeros((2, 2)), None))
    image, _ = sample(None, 0, seed=19)
    weak_image = ref(image)
    assert len(probe._produced) == 1
    del image
    gc.collect()
    assert weak_image() is None
    assert not probe._produced


def test_native_batch_augmentation_and_consumer_stall_are_counted_separately():
    now = 0
    probe = LoaderStageProbe(clock=lambda: now)

    def duration(seconds):
        nonlocal now
        now += seconds

    augment = probe._producer_stage(
        "native_2d_augmentation_seconds", lambda: duration(7), patch=False
    )

    def sample(dataset, index, *, seed):
        augment()
        duration(2)
        return np.zeros((2, 2)), None

    prefetched = probe._producer(sample)(None, 0, seed=13)
    adapter = probe._adapter(lambda: iter([prefetched]))()
    with probe.input_read() as read:
        next(adapter)
    producer = read["adapter_reads"][0]["producer"]
    assert producer["batch_assembly_seconds"] == 2
    summaries = summarize_warm_input([{"loader_reads": [read], "input_wait_seconds": 0}])
    assert summaries["batch_producer"]["max_seconds"] == 9
    assert summaries["native_2d_augmentation"]["max_seconds"] == 7
    assert summaries["grain_adapter_wait"]["max_seconds"] == 0
    assert summaries["transfer_submission"]["samples"] == 0


@pytest.mark.parametrize("mode", ["async", "aug-ready", "substage-ready"])
def test_augmentation_readiness_conversion_and_cleanup_are_separate(mode):
    now = 0
    sync_calls = []
    point = SimpleNamespace(transform=object(), patch_transform=object())

    def ready(value):
        nonlocal now
        sync_calls.append(value)
        now += 7

    probe = LoaderStageProbe(
        augmentation_ready=ready if mode != "async" else None,
        split_augmentation=mode == "substage-ready",
        clock=lambda: now,
    )

    def chain(compose):
        nonlocal now
        now += 3 if compose is point.transform else 5
        return SimpleNamespace(data={"image": compose})

    traced_chain = probe._compose(chain)
    image, label = object(), object()

    def augment(obj):
        traced_chain(obj.transform)
        traced_chain(obj.patch_transform)
        return image, label

    def asarray(value):
        nonlocal now
        now += 2
        return value

    def cleanup():
        nonlocal now
        now += 4

    traced_augment = probe._augmentation(augment)
    traced_conversion = probe._materialize(asarray)
    traced_cleanup = probe._producer_stage("padding_cleanup_seconds", cleanup)

    def sample_patch():
        traced_augment(point)
        stray = object()
        assert traced_conversion(stray) is stray
        assert traced_conversion(image) is image
        assert traced_conversion(label) is label
        traced_cleanup()

    row = {"patches": []}
    token = probe._batch.set(row)
    try:
        probe._patch(sample_patch)()
    finally:
        probe._batch.reset(token)
    patch = row["patches"][0]
    assert patch["numpy_conversion_calls"] == 2
    assert patch["numpy_conversion_seconds"] == 4
    assert patch["padding_cleanup_seconds"] == 4
    assert patch["spatial_chain_call_seconds"] == 3
    assert patch["image_and_flip_chain_call_seconds"] == 5
    assert patch["after_augmentation_seconds"] == (10 if mode == "async" else 17)
    assert patch.get("augmentation_readiness_seconds") == (None if mode == "async" else 7)
    assert patch.get("spatial_chain_readiness_seconds") == (7 if mode == "substage-ready" else None)
    assert len(sync_calls) == {"async": 0, "aug-ready": 1, "substage-ready": 3}[mode]
    assert "_conversion_ids" not in patch
