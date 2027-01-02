"""Resolve the fit-time batch for a caller-provided Keras device mesh."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

import keras

BatchPolicy = Literal["global", "per_device"]


def active_data_parallel(
    batch_policy: BatchPolicy | None,
) -> keras.distribution.DataParallel | None:
    """Validate the supported single-process JAX distribution scope."""
    if batch_policy not in (None, "global", "per_device"):
        raise ValueError("batch_policy must be None, 'global', or 'per_device'.")
    distribution = keras.distribution.distribution()
    if distribution is None:
        if batch_policy == "per_device":
            raise ValueError(
                "batch_policy='per_device' requires an active Keras DataParallel scope."
            )
        return None

    if keras.config.backend() != "jax" or not isinstance(
        distribution, keras.distribution.DataParallel
    ):
        raise ValueError("Distributed nnU-Net fit requires Keras DataParallel with JAX.")
    if distribution.num_processes != 1 or len(distribution.device_mesh.shape) != 1:
        raise ValueError("Distributed nnU-Net fit requires a single process and a 1D device mesh.")
    return distribution


def resolve_training_batch(
    planned_batch_size: int,
    batch_policy: BatchPolicy | None,
    distribution: keras.distribution.DataParallel | None,
) -> tuple[int, dict[str, Any] | None]:
    """Return the effective global batch and its resumable mesh metadata."""
    if type(planned_batch_size) is not int or planned_batch_size < 1:
        raise ValueError("The planned batch size must be a positive integer.")
    if distribution is None:
        return planned_batch_size, None

    if batch_policy is None:
        batch_policy = "per_device"
    devices = [str(device) for device in distribution.device_mesh.devices]
    replicas = len(devices)
    batch_size = (
        planned_batch_size * replicas if batch_policy == "per_device" else planned_batch_size
    )
    if batch_size % replicas:
        raise ValueError(
            f"The planned global batch size ({batch_size}) must be divisible by the number "
            f"of devices ({replicas}). Select a compatible mesh or use batch_policy='per_device' "
            "if each device can fit the planned batch."
        )
    return batch_size, {
        "strategy": "keras_data_parallel",
        "devices": devices,
        "batch_policy": batch_policy,
        "planned_batch_size": planned_batch_size,
        "per_device_batch_size": batch_size // replicas,
    }


@contextmanager
def host_sampling_scope() -> Iterator[None]:
    """Keep augmentation state off the training mesh during stream construction."""
    distribution = keras.distribution.distribution()
    if distribution is None:
        yield
        return
    keras.distribution.set_distribution(None)
    try:
        yield
    finally:
        keras.distribution.set_distribution(distribution)
