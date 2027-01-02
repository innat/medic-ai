"""Trace the actual batches consumed by a JAX fit and replay them with Grain."""

import hashlib
from contextlib import nullcontext
from functools import wraps
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np


def _batch_arrays(batch: Any) -> dict[str, np.ndarray]:
    images, targets = batch
    flat_targets = (
        {f"target_{name}": value for name, value in sorted(targets.items())}
        if isinstance(targets, dict)
        else {"target": targets}
    )
    return {key: np.asarray(value) for key, value in {"image": images, **flat_targets}.items()}


def _array_digest(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    digest = hashlib.sha256(f"{contiguous.dtype.str}:{contiguous.shape}:".encode("ascii"))
    digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


class BatchTrace:
    """Record the JAX step inputs, excluding Keras dataset probes."""

    def __init__(self, capture_dir: Path | None = None) -> None:
        self.digests: dict[str, list[dict[str, str]]] = {"train": [], "validation": []}
        self.capture_dir = capture_dir
        if capture_dir is not None:
            capture_dir.mkdir(parents=True, exist_ok=False)

    def wrap(self, step: Any, split: str) -> Any:
        """Record the batches pulled by a Keras JAX step function."""
        digests = self.digests[split]

        def audited(state, iterator):
            def consume():
                for batch in iterator:
                    arrays = _batch_arrays(batch)
                    if self.capture_dir is not None:
                        np.savez(self.capture_dir / f"{split}-{len(digests):05d}.npz", **arrays)
                    digests.append({key: _array_digest(value) for key, value in arrays.items()})
                    yield batch

            return step(state, consume())

        return audited


def probe_jax_steps(
    step,
    records,
    *,
    limit,
    ready,
    first_context=nullcontext,
    input_context=nullcontext,
    observe_first_input=None,
    clock=perf_counter,
):
    """Time actual JAX step input waits separately from the rest of the step.

    The input wait includes adapter work and transfer submission. The remaining
    wall time includes any pending transfer, tracing, compilation, and executing
    the model, optimizer, and metrics when ``ready`` synchronizes the result.
    With ``ready=None``, the timing only covers host work and dispatch.
    An optional input context captures work that happens inside each read.
    An optional observer runs only for the first consumed batch, outside its
    input wait timer but inside the first step's wall time.
    """

    @wraps(step)
    def timed(state, iterator):
        if len(records) >= limit:
            return step(state, iterator)
        input_times = []
        loader_reads = []

        def consume():
            source = iter(iterator)
            while True:
                with input_context() as read:
                    started = clock()
                    try:
                        batch = next(source)
                    except StopIteration:
                        return
                    input_times.append(clock() - started)
                if read is not None:
                    loader_reads.append(read)
                if observe_first_input is not None and not records and len(input_times) == 1:
                    observe_first_input(batch)
                yield batch

        with first_context() if not records else nullcontext():
            start = clock()
            result = step(state, consume())
            returned = clock()
            if ready is not None:
                ready(result)
            end = clock()
        records.append(
            {
                "batches_read": len(input_times),
                "input_wait_seconds": sum(input_times),
                "dispatch_excluding_input_seconds": returned - start - sum(input_times),
                "wait_after_dispatch_seconds": end - returned,
                "step_wall_seconds": end - start,
            }
        )
        if loader_reads:
            records[-1]["loader_reads"] = loader_reads
        return result

    return timed


def probe_warm_jax_steps(
    step, records, *, stride, limit, position, ready, input_context=nullcontext, clock=perf_counter
):
    """Sample later steps, or trace input only without added fences if ``ready=None``."""
    timed = probe_jax_steps(
        step, records, limit=limit, ready=ready, input_context=input_context, clock=clock
    )

    @wraps(step)
    def selected(state, iterator):
        epoch, batch = position()
        if epoch < 2 or batch % stride or len(records) >= limit:
            return step(state, iterator)
        if ready is not None:
            started = clock()
            ready(state)
            preceding_wait = clock() - started
        result = timed(state, iterator)
        records[-1].update(epoch=epoch, batch=batch)
        if ready is not None:
            records[-1]["preceding_wait_seconds"] = preceding_wait
        return result

    return selected


class _CapturedBatches:
    def __init__(self, paths: tuple[Path, ...]) -> None:
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray | dict[str, np.ndarray]]:
        with np.load(self.paths[index], allow_pickle=False) as batch:
            image = batch["image"]
            if "target" in batch:
                return image, batch["target"]
            return image, {
                key.removeprefix("target_"): batch[key]
                for key in batch.files
                if key.startswith("target_")
            }


def replay_dataset(capture_dir: Path, split: str, batch_count: int, num_threads: int) -> Any:
    """Build an ordered Grain dataset from the recorded batches on disk."""
    import grain.python as pygrain

    paths = tuple(sorted(capture_dir.glob(f"{split}-*.npz")))
    expected = tuple(capture_dir / f"{split}-{index:05d}.npz" for index in range(batch_count))
    if paths != expected:
        raise ValueError(
            f"Expected {batch_count} consecutive captured {split} batches in {capture_dir}."
        )
    return pygrain.MapDataset.source(_CapturedBatches(paths)).to_iter_dataset(
        read_options=pygrain.ReadOptions(num_threads=num_threads)
    )
