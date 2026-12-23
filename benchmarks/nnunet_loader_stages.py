"""Attribute nnU-Net fit input waits without replacing the production sampler."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter
from weakref import ref


class LoaderStageProbe:
    """Observe Grain producers and Keras staging on their respective threads."""

    def __init__(
        self, *, device_ready: Callable | None = None, clock: Callable[[], float] = perf_counter
    ) -> None:
        self._clock = clock
        self._device_ready = device_ready
        self._batch = ContextVar("producer", default=None)
        self._read = ContextVar("consumer", default=None)
        self._produced = {}

    @contextmanager
    def input_read(self) -> Iterator[dict]:
        """Capture only the loader work performed while Keras reads a model input."""
        read = {"adapter_reads": [], "device_staging_calls": []}
        token = self._read.set(read)
        try:
            yield read
        finally:
            self._read.reset(token)

    def _producer(self, fn):
        @wraps(fn)
        def wrapped(dataset, index, *, seed):
            row = {"batch_index": int(index), "seed": int(seed), "patches": []}
            start = self._clock()
            token = self._batch.set(row)
            try:
                batch = fn(dataset, index, seed=seed)
            finally:
                self._batch.reset(token)
            end = self._clock()
            row["producer_seconds"] = end - start
            row["batch_assembly_seconds"] = (
                end
                - start
                - sum(p["patch_seconds"] for p in row["patches"])
                - row.get("target_pyramid_seconds", 0.0)
            )
            image = batch[0]
            # Do not hold on to large arrays, including probes Keras never trains on.
            key = id(image)

            def forget(image_ref):
                entry = self._produced.get(key)
                if entry is not None and entry[0] is image_ref:
                    self._produced.pop(key, None)

            self._produced[key] = (ref(image, forget), start, end, row)
            return batch

        return wrapped

    def _patch(self, fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            batch = self._batch.get()
            if batch is None:
                return fn(*args, **kwargs)
            row = {}
            batch["patches"].append(row)
            start = self._clock()
            patch = fn(*args, **kwargs)
            end = self._clock()
            after_augmentation = row.pop("_augmentation_returned", None)
            row["patch_seconds"] = end - start
            if after_augmentation is not None:
                # Includes the sampler's NumPy materialization, region encoding and cleanup.
                row["after_augmentation_seconds"] = end - after_augmentation
            return patch

        return wrapped

    def _producer_stage(self, name, fn, *, patch=True):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            batch = self._batch.get()
            if batch is None:
                return fn(*args, **kwargs)
            row = batch["patches"][-1] if patch else batch
            start = self._clock()
            value = fn(*args, **kwargs)
            end = self._clock()
            row[name] = row.get(name, 0.0) + (end - start)
            if name == "augmentation_call_seconds":
                row["_augmentation_returned"] = end
            return value

        return wrapped

    def _adapter(self, fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            source = iter(fn(*args, **kwargs))
            while True:
                read = self._read.get()
                start = self._clock()
                try:
                    batch = next(source)
                except StopIteration:
                    return
                end = self._clock()
                image = batch[0]
                producer = self._produced.pop(id(image), None)
                if read is not None:
                    event = {"adapter_next_seconds": end - start}
                    if producer is not None and producer[0]() is image:
                        _, producer_start, producer_end, stages = producer
                        event.update(
                            producer=stages,
                            producer_start_relative_to_read_seconds=producer_start - start,
                            producer_end_relative_to_read_seconds=producer_end - start,
                        )
                    read["adapter_reads"].append(event)
                yield batch

        return wrapped

    def _stage_device(self, fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            read = self._read.get()
            if read is None:
                return fn(*args, **kwargs)
            start = self._clock()
            data = fn(*args, **kwargs)
            submitted = self._clock()
            timing = {"submission_seconds": submitted - start}
            if self._device_ready is not None:
                self._device_ready(data)
                timing["readiness_wait_seconds"] = self._clock() - submitted
            read["device_staging_calls"].append(timing)
            return data

        return wrapped

    @contextmanager
    def install(self) -> Iterator[None]:
        """Temporarily instrument the pinned JAX/Grain benchmark stack."""
        from unittest.mock import patch

        from keras.src.backend.jax import trainer
        from keras.src.trainers.data_adapters.grain_dataset_adapter import GrainDatasetAdapter

        from medicai.trainers.nnunet.data.augmentation.transforms import AugmentationPipeline
        from medicai.trainers.nnunet.data.sampling.dataset import nnUNetDataset

        with ExitStack() as hooks:
            hooks.enter_context(
                patch.object(
                    nnUNetDataset, "_sample_batch", self._producer(nnUNetDataset._sample_batch)
                )
            )
            hooks.enter_context(
                patch.object(
                    nnUNetDataset, "_sample_patch", self._patch(nnUNetDataset._sample_patch)
                )
            )
            for name, timing in (
                ("_load_case", "case_load_seconds"),
                ("_crop_and_pad", "crop_and_pad_seconds"),
                ("_make_deep_supervision_targets", "target_pyramid_seconds"),
            ):
                hook = self._producer_stage(
                    timing,
                    getattr(nnUNetDataset, name),
                    patch=name != "_make_deep_supervision_targets",
                )
                if name == "_crop_and_pad":
                    hook = staticmethod(hook)
                hooks.enter_context(patch.object(nnUNetDataset, name, hook))
            hooks.enter_context(
                patch.object(
                    AugmentationPipeline,
                    "__call__",
                    self._producer_stage(
                        "augmentation_call_seconds", AugmentationPipeline.__call__
                    ),
                )
            )
            hooks.enter_context(
                patch.object(
                    GrainDatasetAdapter,
                    "get_jax_iterator",
                    self._adapter(GrainDatasetAdapter.get_jax_iterator),
                )
            )
            hooks.enter_context(
                patch.object(
                    trainer,
                    "_data_to_jax_arrays_on_devices",
                    self._stage_device(trainer._data_to_jax_arrays_on_devices),
                )
            )
            yield


def summarize_loader_steps(steps: list[dict]) -> dict:
    """Summarize consumer waits and matched producer work without adding them together."""
    reads = [read for step in steps for read in step.get("loader_reads", ())]
    adapters = [event for read in reads for event in read["adapter_reads"]]
    staging = [event for read in reads for event in read["device_staging_calls"]]
    producers = [event["producer"] for event in adapters if "producer" in event]
    patches = [patch for batch in producers for patch in batch["patches"]]
    return {
        "step_reads": len(reads),
        "adapter_reads": len(adapters),
        "matched_producers": len(producers),
        "staging_calls": len(staging),
        "adapter_next_seconds": sum(event["adapter_next_seconds"] for event in adapters),
        "device_submission_seconds": sum(event["submission_seconds"] for event in staging),
        "device_readiness_wait_seconds": (
            sum(event.get("readiness_wait_seconds", 0.0) for event in staging)
            if staging and all("readiness_wait_seconds" in event for event in staging)
            else None
        ),
        "producer_seconds": sum(batch["producer_seconds"] for batch in producers),
        "batch_assembly_seconds": sum(batch["batch_assembly_seconds"] for batch in producers),
        "target_pyramid_seconds": sum(
            batch.get("target_pyramid_seconds", 0) for batch in producers
        ),
        **{
            name: sum(patch.get(name, 0) for patch in patches)
            for name in (
                "case_load_seconds",
                "crop_and_pad_seconds",
                "augmentation_call_seconds",
                "after_augmentation_seconds",
            )
        },
    }
