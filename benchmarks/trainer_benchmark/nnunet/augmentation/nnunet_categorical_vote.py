"""Benchmark an exact shared-neighbor categorical vote on JAX CPU."""

from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_spatial_warp import _profile
from medicai.trainers.nnunet.transforms.spatial.jax_spatial import shared_neighbor_vote


@contextmanager
def live_shared_neighbor_vote():
    """Enable the benchmark candidate only for JAX center-output 3D labels."""
    import keras

    from medicai.trainers.nnunet.transforms.random.random_affine import LabelAwareAffine
    from medicai.trainers.nnunet.transforms.spatial.affine import center_window

    if keras.config.backend() != "jax":
        raise ValueError("The shared-neighbor benchmark path requires JAX.")
    original = LabelAwareAffine._apply_tensor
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
        return shared_neighbor_vote(
            tensor[..., 0],
            matrix[0],
            affine._categorical_ids[key],
            int(affine.fill_value[key]),
            output_window=center_window(tensor.shape[:-1], affine._output_size),
        )[..., None]

    with patch.object(LabelAwareAffine, "_apply_tensor", apply):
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
        return shared_neighbor_vote(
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
