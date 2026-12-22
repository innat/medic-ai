import json
from random import Random

import numpy as np
import pytest

from medicai.trainers.nnunet.data.metadata.labels import _collect_annotated_locations
from medicai.trainers.nnunet.data.sampling.dataset import nnUNetDataset
from medicai.trainers.nnunet.utils.config import TrainingConfig


@pytest.mark.parametrize(
    ("shape", "patch"),
    [((11, 11), (3, 3)), ((11, 11, 11), (3, 3, 3)), ((11, 11, 11), (3, 3))],
    ids=["native-2d", "native-3d", "slice-2d"],
)
@pytest.mark.parametrize("stored", [False, True], ids=["existing-cache", "indexed-cache"])
def test_ignore_aware_sampling_centers_patches_on_annotations(tmp_path, shape, patch, stored):
    label = np.full(shape, 9, dtype=np.int32)
    center = (6,) * len(shape)
    label[center] = 0
    label[(2,) * len(shape)] = -1  # A second ignore ID must also be excluded.
    image = np.arange(label.size).reshape(shape)[..., None].astype(np.float32)
    path = tmp_path / "case.npz"
    indexed = {"annotated_locations": np.flatnonzero(label == 0)} if stored else {}
    np.savez(path, image=image, label=label, **indexed)
    for augment in (False, True):
        loader = nnUNetDataset(
            [path],
            2,
            patch,
            None,
            TrainingConfig(),
            None,
            augment=augment,
            ignore_class_ids=[9, -1],
            oversample_foreground_percent=0.5,
        )
        for slot in (0, 1):  # Forced slots also fall back to annotations with no foreground.
            x, y = loader._sample_patch(Random(8), path, slot)
            assert x[(*((1,) * len(patch)), 0)] == image[(*center, 0)]
            assert y[(1,) * len(patch)] == 0


def test_foreground_forcing_still_prefers_foreground_over_annotations(tmp_path):
    label = np.full((11, 11), 9, dtype=np.int32)
    label[2, 2] = 1
    label[7, 7] = 0
    path = tmp_path / "case.npz"
    np.savez(path, image=label[..., None], label=label, annotated_locations=np.array([84]))
    properties = tmp_path / "properties"
    properties.mkdir()
    (properties / "case.json").write_text(json.dumps({"class_locations": {"1": [[2, 2]]}}))
    loader = nnUNetDataset(
        [path],
        2,
        (3, 3),
        None,
        TrainingConfig(),
        None,
        ignore_class_ids=[9],
        oversample_foreground_percent=0.5,
    )
    _, ordinary = loader._sample_patch(Random(8), path, 0)
    _, forced = loader._sample_patch(Random(8), path, 1)
    assert ordinary[1, 1] == 0
    assert forced[1, 1] == 1


def test_no_annotations_falls_back_to_the_same_random_crop_sequence(tmp_path):
    label = np.full((4, 7, 8), 9, dtype=np.int32)
    image = np.arange(label.size, dtype=np.float32).reshape((*label.shape, 1))
    path = tmp_path / "case.npz"
    np.savez(path, image=image, label=label, annotated_locations=np.array([], dtype=np.int32))
    random_loader = nnUNetDataset([path], 1, (3, 3), None, TrainingConfig(), None)
    ignore_loader = nnUNetDataset(
        [path], 1, (3, 3), None, TrainingConfig(), None, ignore_class_ids=[9]
    )
    rng, ignore_rng = Random(8), Random(8)
    for _ in range(5):
        expected = random_loader._sample_patch(rng, path, 0)
        actual = ignore_loader._sample_patch(ignore_rng, path, 0)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])


def test_annotation_index_retains_one_percent_of_large_label_maps():
    labels = np.zeros((1_100_001,), dtype=np.int16)
    labels[:2] = (9, -1)
    locations = _collect_annotated_locations(labels, (9, -1))
    assert locations.dtype == np.int32
    assert locations.size == np.unique(locations).size == 11_000
    assert (labels[locations] == 0).all()
    np.testing.assert_array_equal(locations, _collect_annotated_locations(labels, (9, -1)))
