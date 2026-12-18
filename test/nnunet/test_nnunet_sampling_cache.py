from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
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
            image, label = future.result(timeout=5)
            assert np.all(image == expected)
            assert np.all(label == expected)

    assert list(dataset._case_cache) == [second]
