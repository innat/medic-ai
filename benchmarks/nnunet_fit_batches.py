"""Trace the actual batches consumed by a JAX fit and replay them with Grain."""

import hashlib
from pathlib import Path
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
