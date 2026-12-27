from concurrent.futures import ThreadPoolExecutor

import keras
import numpy as np
import pytest
from keras import ops
from scipy.ndimage import label as scipy_label

from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.transforms.random.random_cascade_components import (
    RandomCascadeComponentRemoval,
    component_roots,
    sample_small_component,
)
from medicai.transforms import Compose


@pytest.mark.parametrize("kind", ["empty", "full", "corners", "winding", "sparse", "dense"])
def test_component_roots_agree_with_26_connected_reference(kind):
    mask = np.zeros((14, 16, 18), dtype=bool)
    if kind == "full":
        mask[:] = True
    elif kind == "corners":
        mask[0, 0, 0] = mask[1, 1, 1] = True
        mask[3, 3, 17] = mask[3, 4, 0] = True  # Raster neighbors are not spatial neighbors.
    elif kind == "winding":
        mask[0, 1:15:3, 1:17] = True
        for index, row in enumerate(range(1, 12, 3)):
            mask[0, row : row + 4, 16 if index % 2 == 0 else 1] = True
        mask[7:10, 3:5, 3:5] = True
    elif kind in ("sparse", "dense"):
        mask = np.random.default_rng(7).random(mask.shape) < (0.04 if kind == "sparse" else 0.25)
    reference, count = scipy_label(mask, structure=np.ones((3, 3, 3)))
    roots = ops.convert_to_numpy(component_roots(ops.convert_to_tensor(mask)))
    expected = np.full(mask.size, mask.size, dtype=np.int32)
    for component in range(1, count + 1):
        locations = np.flatnonzero(reference.ravel() == component)
        expected[locations] = locations[0]
    np.testing.assert_array_equal(roots.ravel(), expected)


def test_component_sampling_is_uniform_by_component_and_strict_at_limit():
    mask = np.zeros((5, 4, 5), dtype=bool)  # Exactly 15 voxels is not eligible.
    mask[0, :3, :] = True
    mask[2, 0, 0] = True
    mask[4, 2:4, 2:5] = True
    for draw, expected in ((0.49, 1), (0.5, 6)):
        selected = ops.convert_to_numpy(sample_small_component(ops.convert_to_tensor(mask), draw))
        assert selected.sum() == expected
        assert not selected[0].any()
    mask[2:] = False
    assert not ops.convert_to_numpy(sample_small_component(ops.convert_to_tensor(mask), 0.5)).any()


def test_component_removal_changes_only_one_component_per_selected_prior_channel():
    prior = np.zeros((8, 8, 8, 1), dtype=np.float32)
    prior[1, 1, 1, 0] = prior[5, 5, 5, 0] = 1
    prior[1, 1, 6, 0] = prior[5, 5, 1, 0] = 4
    transform = RandomCascadeComponentRemoval((1, 4), prob=1, channel_prob=1, seed=5)
    data = {"image": np.ones_like(prior), "label": prior, "previous_stage": prior}
    out = transform(data)
    result = ops.convert_to_numpy(out["previous_stage"])
    np.testing.assert_array_equal(ops.convert_to_numpy(out["label"]), prior)
    np.testing.assert_array_equal(ops.convert_to_numpy(out["image"]), data["image"])
    assert np.count_nonzero(result == 1) == np.count_nonzero(result == 4) == 1
    assert np.all((result == 0) | (result == prior))


def test_component_removal_runs_after_morphology_and_replays_by_patch_key():
    shape = (11, 11, 11)
    image = np.ones((*shape, 1), dtype=np.float32)
    prior = np.zeros(shape, dtype=np.int32)
    prior[1:3, 1:3, 1:3] = prior[7:9, 7:9, 7:9] = 1
    augmentor = AugmentationPipeline(
        AugmentationConfig(
            prob_rotation=0, prob_scale=0, prob_mirror=0, prob_cascade_component_removal=1
        ),
        patch_size=shape,
        seed=7,
        cascade=True,
        previous_stage_ids=(0, 1),
    )
    assert [type(transform).__name__ for transform in augmentor.patch_transform.transforms] == [
        "RandomCascadeMorphology",
        "RandomCascadeComponentRemoval",
    ]

    def read(key):
        actual_image, actual_label, actual_prior = augmentor(
            image, prior, previous_stage=prior, patch_key=key
        )
        np.testing.assert_array_equal(ops.convert_to_numpy(actual_image), image)
        np.testing.assert_array_equal(ops.convert_to_numpy(actual_label), prior)
        return ops.convert_to_numpy(actual_prior)

    keys = [(5, batch, 0) for batch in range(8)]
    expected = [read(key) for key in keys]
    assert any(not np.array_equal(prior, value) for value in expected)
    for key, value in reversed(list(zip(keys, expected, strict=True))):
        np.testing.assert_array_equal(read(key), value)
    with ThreadPoolExecutor(max_workers=3) as readers:
        for value, reference in zip(readers.map(read, keys), expected, strict=True):
            np.testing.assert_array_equal(value, reference)


@pytest.mark.gpu
def test_train_size_component_removal_runs_on_gpu():
    prior = np.zeros((128, 128, 128, 1), dtype=np.float32)
    prior[8:88, 8:88, 8:88, 0] = 1  # More than 15% of the patch.
    prior[100:102, 100:102, 100:102, 0] = 1
    with keras.device("gpu:0"):
        transform = RandomCascadeComponentRemoval((1,), prob=1, channel_prob=1, seed=5)
        augmentor = Compose([transform], jit_compile=keras.config.backend() == "jax")
        result = augmentor({"previous_stage": ops.convert_to_tensor(prior)})["previous_stage"]
    assert any(key in str(result.device).lower() for key in ("gpu", "cuda"))
    prior[100:102, 100:102, 100:102, 0] = 0
    np.testing.assert_array_equal(ops.convert_to_numpy(result), prior)
