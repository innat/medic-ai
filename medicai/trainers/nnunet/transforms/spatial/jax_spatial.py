"""JAX-specific categorical sampling kernels for nnU-Net training patches."""

from itertools import product
from math import prod
from typing import Any


def shared_neighbor_vote(
    labels: Any,
    matrix: Any,
    class_ids: tuple[int, ...],
    fill_id: int,
    *,
    output_window: tuple[slice, ...] | None,
) -> Any:
    """Gather corners once and preserve the reference membership arithmetic."""
    import jax
    from jax import numpy as jnp

    rank = labels.ndim
    shape = labels.shape
    axes = (
        [jnp.arange(size, dtype=jnp.float32) for size in shape]
        if output_window is None
        else [jnp.arange(window.start, window.stop, dtype=jnp.float32) for window in output_window]
    )
    grid = jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1)
    coordinates = jnp.einsum("...j,ij->...i", grid, matrix[:rank, :rank]) + matrix[:rank, rank]
    coordinates = jnp.moveaxis(coordinates, -1, 0)
    lower = jnp.floor(coordinates)
    fractions = coordinates - lower
    lower = lower.astype(jnp.int32)
    axis_weights = (1.0 - fractions, fractions)
    strides = tuple(prod(shape[axis + 1 :]) for axis in range(rank))
    flat = labels.ravel()

    def gather(indices):
        linear = indices[0] * strides[0]
        valid = (indices[0] >= 0) & (indices[0] < shape[0])
        for axis in range(1, rank):
            index = indices[axis]
            linear += index * strides[axis]
            valid &= (index >= 0) & (index < shape[axis])
        return jnp.take(flat, linear, mode="clip"), valid

    # Gather each corner once, rather than resampling a membership map for every
    # class. Both label scores and tie-breaking follow the portable reference.
    corners = []
    for offsets in product((0, 1), repeat=rank):
        indices = tuple(lower[axis] + offset for axis, offset in enumerate(offsets))
        values, valid = gather(indices)
        weight = axis_weights[offsets[0]][0]
        for axis in range(1, rank):
            weight *= axis_weights[offsets[axis]][axis]
        corners.append((values, jnp.where(valid, weight, 0.0)))

    values, valid = gather(jnp.round(coordinates).astype(jnp.int32))
    nearest = jnp.where(valid, values, fill_id)
    ids = jnp.asarray(class_ids, dtype=labels.dtype)

    def score_for(label_id):
        outside = (label_id == fill_id).astype(jnp.float32)
        # Retain the reference corner order and shifted zero-fill score.
        terms = [
            (weight * ((value == label_id).astype(jnp.float32) - outside))
            for value, weight in corners
        ]
        score = sum(terms[1:], terms[0]) + outside
        return (score * 1000.0).astype(jnp.float16).astype(jnp.float32)

    if len(class_ids) == 2:
        score = score_for(ids[1])
        return jnp.where(score == 500.0, nearest, jnp.where(score > 500.0, ids[1], ids[0]))

    def vote(index, state):
        best, winner = state
        label_id = ids[index]
        score = score_for(label_id)
        preferred = (label_id == nearest) | ((winner != nearest) & (label_id < winner))
        take = (score > best) | ((score == best) & preferred)
        return jnp.maximum(score, best), jnp.where(take, label_id, winner)

    return jax.lax.fori_loop(
        0, len(class_ids), vote, (jnp.zeros_like(nearest, dtype=jnp.float32), nearest)
    )[1]
