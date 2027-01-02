import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_categorical_vote import (
    profile_vote_kernels,
    vote_kernels,
)
from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.transforms.spatial.affine import (
    center_window,
    warp_categorical_patch,
)
from medicai.trainers.nnunet.transforms.spatial.jax_spatial import shared_neighbor_vote

pytestmark = pytest.mark.unit


@pytest.fixture
def jax_cpu():
    if keras.config.backend() != "jax":
        pytest.skip("The shared-neighbor prototype requires JAX CPU.")
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        yield jax


@pytest.mark.parametrize("shape", [(5, 6), (5, 6, 7)], ids=["bilinear", "trilinear"])
@pytest.mark.parametrize(
    ("ids", "fill_id"),
    [((1, 4), 4), ((-1, 0, 1, 4), -1), ((0, 2, 4, 19), 0)],
    ids=["binary", "synthetic-padding", "background-fill"],
)
def test_shared_neighbors_preserve_reference_labels(jax_cpu, shape, ids, fill_id):
    jax = jax_cpu
    rank = len(shape)
    rng = np.random.default_rng(19)
    labels = jax.device_put(rng.choice(ids, size=shape).astype(np.float32))
    windows = (None, center_window(shape, tuple(size - 3 for size in shape)))
    for window in windows:
        old = jax.jit(
            lambda values, matrix: warp_categorical_patch(
                values, matrix, ids, fill_id, output_window=window
            )
        )
        new = jax.jit(
            lambda values, matrix: shared_neighbor_vote(
                values, matrix, ids, fill_id, output_window=window
            )
        )
        matrices = []
        for offset in (0.0, 0.5, -0.5, -0.5001, -0.4999, 30.0):
            matrix = np.eye(rank + 1, dtype=np.float32)
            matrix[:rank, -1] = offset
            matrices.append(matrix)
        for _ in range(5):
            matrix = np.eye(rank + 1, dtype=np.float32)
            matrix[:rank] += rng.uniform(-0.4, 0.4, (*matrix[:rank].shape,)).astype(np.float32)
            matrices.append(matrix)
        for matrix in matrices:
            np.testing.assert_array_equal(new(labels, matrix), old(labels, matrix))


def test_binary_vote_keeps_round_to_even_and_padding_ties(jax_cpu):
    jax = jax_cpu
    labels = jax.device_put(np.array([[1, 4], [1, 4]], dtype=np.float32))
    vote = jax.jit(lambda x, m: shared_neighbor_vote(x, m, (1, 4), 4, output_window=None))
    for coordinate, expected in ((0.5, 1), (0.5001, 4), (-0.5, 1), (-0.5001, 4)):
        matrix = np.eye(3, dtype=np.float32)
        matrix[1, 2] = coordinate
        assert np.asarray(vote(labels, matrix))[0, 0] == expected


def test_multiclass_vote_breaks_equal_non_nearest_votes_by_lowest_id(jax_cpu):
    jax = jax_cpu
    labels = jax.device_put(np.array([[[9, 1], [2, 1]], [[2, 1], [2, 4]]], dtype=np.float32))
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, 3] = 0.5
    layers = jax.jit(
        lambda x: shared_neighbor_vote(x, matrix, (9, 4, 2, 1), 9, output_window=None)
    )
    assert np.asarray(layers(labels))[0, 0, 0] == 1


def test_vote_profile_checks_joint_and_isolated_outputs(jax_cpu):
    jax = jax_cpu
    augmentor = AugmentationPipeline(
        AugmentationConfig(intensity_augmentation=True, label_fill_value=-1),
        patch_size=(4, 6, 8),
        spacing=(1, 1, 1),
        seed=19,
        label_ids=(0, 1, 2, 4),
        center_output=True,
    )
    affine = augmentor.transform.transforms[0].transforms[-1]
    shape = augmentor.initial_patch_size
    rng = np.random.default_rng(19)
    inputs = {
        "image": jax.device_put(rng.standard_normal((*shape, 4), dtype=np.float32)),
        "label": jax.device_put(rng.choice([-1, 0, 1, 2, 4], size=(*shape, 1)).astype(np.float32)),
    }
    with augmentor._patch_random_state((19, 6, 1)):
        _, matrix, _ = affine._matrices(shape, 1)
    kernels = vote_kernels(affine, center_window(shape, augmentor.patch_size))
    result = profile_vote_kernels(kernels, inputs, matrix, [1, 2], 1, reverse=True)
    assert result["labels_match_exactly"]
    assert result["timings"].keys() == kernels.keys()
    assert result["timings"]["shared_neighbor_joint"]["warm"]["2"]["calls_per_second"] > 0
