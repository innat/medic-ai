"""Benchmark an exact shared-neighbor categorical vote on JAX CPU."""

from contextlib import contextmanager
from functools import wraps
from itertools import product
from math import prod
from unittest.mock import patch

import numpy as np

from benchmarks.nnunet_spatial_warp import _profile


def _shared_neighbor_vote(
    labels, matrix, class_ids: tuple[int, ...], fill_id: int, *, output_window
):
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
        # Retain the corner accumulation order and shifted zero-fill score.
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


@contextmanager
def live_shared_neighbor_vote():
    """Enable the benchmark candidate only for JAX center-output 3D labels."""
    import keras

    from medicai.trainers.nnunet.data.augmentation.spatial import _center_window, _LabelAwareAffine

    if keras.config.backend() != "jax":
        raise ValueError("The shared-neighbor benchmark path requires JAX.")
    original = _LabelAwareAffine._apply_tensor
    proof = {"shared_vote_traced": False}

    @wraps(original)
    def apply(affine, tensor, key, matrix):
        if (
            key != "label"
            or key not in affine._categorical_ids
            or affine._output_size is None
            or len(tensor.shape) != 4
        ):
            return original(affine, tensor, key, matrix)
        proof["shared_vote_traced"] = True
        return _shared_neighbor_vote(
            tensor[..., 0],
            matrix[0],
            affine._categorical_ids[key],
            int(affine.fill_value[key]),
            output_window=_center_window(tensor.shape[:-1], affine._output_size),
        )[..., None]

    with patch.object(_LabelAwareAffine, "_apply_tensor", apply):
        yield proof


def vote_kernels(affine, output_window: tuple[slice, ...]) -> dict:
    """Compile matched isolated label votes and joint warps."""
    import jax

    keys = tuple(affine.keys)
    class_ids = affine._categorical_ids["label"]
    fill_id = int(affine.fill_value["label"])

    def reference_vote(inputs, matrix):
        return affine._apply_tensor(inputs["label"], "label", matrix)

    def candidate_vote(inputs, matrix):
        return _shared_neighbor_vote(
            inputs["label"][..., 0], matrix[0], class_ids, fill_id, output_window=output_window
        )[..., None]

    def joint(vote):
        def run(inputs, matrix):
            return {
                key: (
                    vote(inputs, matrix)
                    if key == "label"
                    else affine._apply_tensor(inputs[key], key, matrix)
                )
                for key in keys
            }

        return run

    return {
        "reference_vote": jax.jit(reference_vote),
        "shared_neighbor_vote": jax.jit(candidate_vote),
        "reference_joint": jax.jit(joint(reference_vote)),
        "shared_neighbor_joint": jax.jit(joint(candidate_vote)),
    }


def profile_vote_kernels(
    kernels: dict, inputs: dict, matrix, workers, repeats, *, reverse=False
) -> dict:
    """Check exact outputs before interpreting warm timings."""
    reference = kernels["reference_vote"](inputs, matrix)
    np.testing.assert_array_equal(kernels["shared_neighbor_vote"](inputs, matrix), reference)
    baseline = kernels["reference_joint"](inputs, matrix)
    candidate = kernels["shared_neighbor_joint"](inputs, matrix)
    for key in baseline:
        if key == "image":
            np.testing.assert_allclose(candidate[key], baseline[key], rtol=2e-5, atol=2e-5)
        else:
            np.testing.assert_array_equal(candidate[key], baseline[key])
    np.testing.assert_array_equal(candidate["label"], reference)
    del reference, baseline, candidate
    order = dict(reversed(tuple(kernels.items()))) if reverse else kernels
    return {
        "labels_match_exactly": True,
        "timings": _profile(order, inputs, matrix, workers, repeats, rate_key="calls_per_second"),
    }
