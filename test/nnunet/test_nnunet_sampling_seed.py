import json
import random

import numpy as np
import pytest

from medicai.trainers.nnunet.data.sampling.dataset import build_pygrain_dataset, nnUNetDataset
from medicai.trainers.nnunet.utils.config import TrainingConfig

pytestmark = pytest.mark.unit


def _dataset(tmp_path, patch_size, foreground):
    shape = (12, 13, 14)
    coordinates = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    properties = tmp_path / "properties"
    properties.mkdir(exist_ok=True)
    cases = []
    for index in range(3):
        path = tmp_path / f"case_{index}.npz"
        voxels = [(3, 4, 5 + index), (8, 8, 9 + index)]
        labels = np.zeros(shape, dtype=np.int32)
        labels[voxels[0]] = 1
        labels[voxels[1]] = 2
        image = (coordinates + 10000 * index)[..., None].astype(np.float32)
        np.savez(path, image=image, label=labels)
        (properties / f"{path.stem}.json").write_text(
            json.dumps({"class_locations": {"1": [voxels[0]], "2": [voxels[1]]}}),
            encoding="utf-8",
        )
        cases.append(path)
    return nnUNetDataset(
        cases,
        batch_size=2,
        patch_size=patch_size,
        augmentor=None,
        train_cfg=TrainingConfig(iters_per_epoch=4),
        net_cfg=None,
        augment=False,
        oversample_foreground_percent=float(foreground),
    )


@pytest.mark.parametrize("patch_size", [(5, 6), (4, 5, 6)], ids=["slice", "volume"])
@pytest.mark.parametrize("foreground", [False, True], ids=["random", "foreground"])
def test_random_access_batch_keeps_its_case_and_crop(tmp_path, patch_size, foreground):
    dataset = _dataset(tmp_path, patch_size, foreground)
    expected = dataset[0]
    dataset[1]
    random.random()
    repeated = dataset[0]
    for actual, original in zip(repeated, expected, strict=True):
        np.testing.assert_array_equal(actual, original)
    if foreground:
        assert np.all(np.any(repeated[1] > 0, axis=tuple(range(1, repeated[1].ndim))))


def test_seeded_grain_batches_survive_probes_and_change_across_epochs(tmp_path):
    pytest.importorskip("grain")
    dataset = _dataset(tmp_path, (4, 5, 6), foreground=True)
    expected = list(
        build_pygrain_dataset(dataset, shuffle=True, seed=27, num_threads=1, num_epochs=2)
    )
    stream = build_pygrain_dataset(dataset, shuffle=True, seed=27, num_threads=3, num_epochs=2)
    probe = iter(stream)
    next(probe)
    del probe
    random.random()
    actual = list(stream)
    for observed, reference in zip(actual, expected, strict=True):
        for value, expected_value in zip(observed, reference, strict=True):
            np.testing.assert_array_equal(value, expected_value)
    assert len(actual) == 2 * len(dataset)
    assert {images.tobytes() for images, _ in actual[: len(dataset)]} != {
        images.tobytes() for images, _ in actual[len(dataset) :]
    }
    different_seed = build_pygrain_dataset(dataset, shuffle=True, seed=28, num_threads=1)
    assert any(
        not np.array_equal(a[0], b[0])
        for a, b in zip(actual[: len(dataset)], different_seed, strict=True)
    )
