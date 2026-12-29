"""Attribute nnU-Net fit input waits without replacing the production sampler."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter
from weakref import ref


class _SamplerNumpy:
    """Wrap just the sampler's NumPy binding, not the shared NumPy module."""

    def __init__(self, module, asarray, where):
        self._module = module
        self.asarray = asarray
        self.where = where

    def __getattr__(self, name):
        return getattr(self._module, name)


class LoaderStageProbe:
    """Observe Grain producers and Keras staging on their respective threads."""

    def __init__(
        self,
        *,
        device_ready: Callable | None = None,
        augmentation_ready: Callable | None = None,
        split_augmentation: bool = False,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        self._clock = clock
        self._device_ready = device_ready
        self._augmentation_ready = augmentation_ready
        self._split_augmentation = split_augmentation
        self._batch = ContextVar("producer", default=None)
        self._read = ContextVar("consumer", default=None)
        self._augmentor = ContextVar("augmentor", default=None)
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
                - row.get("native_2d_augmentation_seconds", 0.0)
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
            row.pop("_conversion_ids", None)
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
            if batch is None or (patch and not batch["patches"]):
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

    def _augmentation(self, fn):
        timed = self._producer_stage("augmentation_call_seconds", fn)

        @wraps(fn)
        def wrapped(augmentor, *args, **kwargs):
            batch = self._batch.get()
            if batch is None:
                return fn(augmentor, *args, **kwargs)
            row = batch["patches"][-1]
            token = self._augmentor.set(augmentor)
            try:
                value = timed(augmentor, *args, **kwargs)
            finally:
                self._augmentor.reset(token)
            if self._augmentation_ready is not None:
                start = self._clock()
                self._augmentation_ready(value)
                row["augmentation_readiness_seconds"] = self._clock() - start
            row["_conversion_ids"] = {id(array) for array in value}
            return value

        return wrapped

    def _compose(self, fn):
        @wraps(fn)
        def wrapped(compose, *args, **kwargs):
            augmentor = self._augmentor.get()
            if augmentor is None:
                return fn(compose, *args, **kwargs)
            if compose is augmentor.transform:
                stage = "spatial_chain"
            elif compose is augmentor.patch_transform:
                stage = "image_and_flip_chain"
            else:
                return fn(compose, *args, **kwargs)
            row = self._batch.get()["patches"][-1]
            start = self._clock()
            result = fn(compose, *args, **kwargs)
            returned = self._clock()
            row[f"{stage}_call_seconds"] = returned - start
            if self._split_augmentation:
                self._augmentation_ready(result.data)
                row[f"{stage}_readiness_seconds"] = self._clock() - returned
            return result

        return wrapped

    def _materialize(self, fn):
        @wraps(fn)
        def wrapped(array, *args, **kwargs):
            batch = self._batch.get()
            if batch is None:
                return fn(array, *args, **kwargs)
            row = batch["patches"][-1]
            pending = row.get("_conversion_ids")
            key = id(array)
            if pending is None or key not in pending:
                return fn(array, *args, **kwargs)
            pending.remove(key)
            start = self._clock()
            result = fn(array, *args, **kwargs)
            row["numpy_conversion_seconds"] = row.get("numpy_conversion_seconds", 0.0) + (
                self._clock() - start
            )
            row["numpy_conversion_calls"] = row.get("numpy_conversion_calls", 0) + 1
            return result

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

        from medicai.trainers.nnunet.sampling import dataset as sampling
        from medicai.trainers.nnunet.sampling.dataset import nnUNetDataset
        from medicai.trainers.nnunet.transforms.augmentation import AugmentationPipeline
        from medicai.trainers.nnunet.transforms.native_2d_batch import Native2DBatchAugmentor
        from medicai.transforms import Compose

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
                    self._augmentation(AugmentationPipeline.__call__),
                )
            )
            hooks.enter_context(
                patch.object(
                    Native2DBatchAugmentor,
                    "__call__",
                    self._producer_stage(
                        "native_2d_augmentation_seconds",
                        Native2DBatchAugmentor.__call__,
                        patch=False,
                    ),
                )
            )
            hooks.enter_context(patch.object(Compose, "__call__", self._compose(Compose.__call__)))
            hooks.enter_context(
                patch.object(
                    sampling,
                    "np",
                    _SamplerNumpy(
                        sampling.np,
                        self._materialize(sampling.np.asarray),
                        self._producer_stage("padding_cleanup_seconds", sampling.np.where),
                    ),
                )
            )
            hooks.enter_context(
                patch.object(
                    sampling,
                    "encode_regions",
                    self._producer_stage("region_encoding_seconds", sampling.encode_regions),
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
    return {
        "step_reads": len(reads),
        "adapter_reads": len(adapters),
        "staging_calls": len(staging),
        "adapter_next_seconds": sum(event["adapter_next_seconds"] for event in adapters),
        "device_submission_seconds": sum(event["submission_seconds"] for event in staging),
        "device_readiness_wait_seconds": (
            sum(event.get("readiness_wait_seconds", 0.0) for event in staging)
            if staging and all("readiness_wait_seconds" in event for event in staging)
            else None
        ),
        **summarize_producers(producers),
    }


def summarize_producers(producers: list[dict]) -> dict:
    """Aggregate producer work for a selected set of sampler batches."""
    patches = [patch for batch in producers for patch in batch["patches"]]
    augmented = [patch for patch in patches if "after_augmentation_seconds" in patch]
    return {
        "matched_producers": len(producers),
        "producer_seconds": sum(batch["producer_seconds"] for batch in producers),
        "augmented_patches": len(augmented),
        "numpy_conversion_calls": sum(patch.get("numpy_conversion_calls", 0) for patch in patches),
        "batch_assembly_seconds": sum(batch["batch_assembly_seconds"] for batch in producers),
        "native_2d_augmentation_seconds": sum(
            batch.get("native_2d_augmentation_seconds", 0.0) for batch in producers
        ),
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
                "numpy_conversion_seconds",
                "padding_cleanup_seconds",
                "region_encoding_seconds",
                "spatial_chain_call_seconds",
                "image_and_flip_chain_call_seconds",
            )
        },
        **{
            name: (
                sum(patch[name] for patch in augmented if name in patch)
                if any(name in patch for patch in augmented)
                else None
            )
            for name in (
                "augmentation_readiness_seconds",
                "spatial_chain_readiness_seconds",
                "image_and_flip_chain_readiness_seconds",
            )
        },
    }
