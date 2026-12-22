from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from random import Random
from threading import Event

import numpy as np
import pytest

from medicai.trainers.nnunet.data.sampling import dataset as sampling
from medicai.trainers.nnunet.data.sampling.dataset import nnUNetDataset
from medicai.trainers.nnunet.utils.config import TrainingConfig


def _save_cases(tmp_path):
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    for path, value in ((first, 1), (second, 2)):
        image = np.full((2, 2, 2, 1), value, dtype=np.float32)
        np.savez_compressed(path, image=image, label=image[..., 0].astype(np.int32))
    return first, second


@pytest.mark.unit
def test_default_cache_reuses_two_cases(tmp_path):
    first, second = _save_cases(tmp_path)
    dataset = nnUNetDataset([first, second], 1, [2, 2], None, TrainingConfig(), None)

    first_case = dataset._load_case(first)
    second_case = dataset._load_case(second)

    assert dataset._load_case(first) is first_case
    assert dataset._load_case(second) is second_case


@pytest.mark.unit
def test_cache_falls_back_to_one_case_over_budget(tmp_path, monkeypatch):
    first, second = _save_cases(tmp_path)
    monkeypatch.setattr(sampling, "_CASE_CACHE_MAX_BYTES", 1)
    dataset = nnUNetDataset([first, second], 1, [2, 2], None, TrainingConfig(), None)

    first_case = dataset._load_case(first)
    second_case = dataset._load_case(second)

    assert dataset._load_case(second) is second_case
    assert list(dataset._case_cache) == [second]
    assert dataset._load_case(first) is not first_case


@pytest.mark.unit
def test_cache_hit_remains_valid_during_concurrent_eviction(tmp_path):
    first, second = _save_cases(tmp_path)

    dataset = nnUNetDataset(
        [first, second], 1, [2, 2], None, TrainingConfig(), None, case_cache_size=1
    )
    paused = Event()
    inserted = Event()

    class _InterleavingCache(OrderedDict):
        def move_to_end(self, key, last=True):
            if key == first:
                paused.set()
                # On the old implementation the other worker can evict
                # this entry before move_to_end or the following read.
                inserted.wait(timeout=1)
            super().move_to_end(key, last=last)
            if key == second:
                inserted.set()

    dataset._load_case(first)
    dataset._case_cache = _InterleavingCache(dataset._case_cache)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_load = pool.submit(dataset._load_case, first)
        assert paused.wait(timeout=5)
        second_load = pool.submit(dataset._load_case, second)
        for future, expected in ((first_load, 1), (second_load, 2)):
            image, label, mask, annotated_locations = future.result(timeout=5)
            assert np.all(image == expected)
            assert np.all(label == expected)
            assert mask is None
            assert annotated_locations is None

    assert list(dataset._case_cache) == [second]


@pytest.mark.unit
def test_normalization_mask_follows_the_sampled_slice_and_false_padding(tmp_path):
    mask = np.zeros((2, 3, 4), dtype=bool)
    mask[0, 1, :] = True
    mask[1, :, 2] = True
    image = np.where(mask, 3.0, 9.0).astype(np.float32)[..., None]
    path = tmp_path / "case.npz"
    np.savez_compressed(path, image=image, label=np.zeros(mask.shape), normalization_mask=mask)

    class CaptureMask:
        normalization_mask_channels = (0,)

        def __call__(self, image, label, *, normalization_mask, **kwargs):
            assert normalization_mask.dtype == np.bool_
            assert normalization_mask.any() and not normalization_mask.all()
            np.testing.assert_array_equal(normalization_mask, image[..., 0] == 3)
            np.testing.assert_array_equal(label == -1, image[..., 0] == 0)
            return image, label

    dataset = nnUNetDataset([path], 1, (5, 6), CaptureMask(), TrainingConfig(), None)
    for seed in (1, 2, 3):
        _, label = dataset._sample_patch(Random(seed), path, 0)
        assert not label.any()
