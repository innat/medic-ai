import json
import random

import numpy as np
import pytest

from medicai.trainers.nnunet.data.augmentation.transforms import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.data.sampling.dataset import build_pygrain_dataset, nnUNetDataset
from medicai.trainers.nnunet.utils.config import TrainingConfig

pytestmark = pytest.mark.unit


def _dataset(tmp_path, patch_size, foreground, augmentor=None):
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
        np.savez(path, image=image, label=labels, normalization_mask=coordinates % 7 != 0)
        (properties / f"{path.stem}.json").write_text(
            json.dumps({"class_locations": {"1": [voxels[0]], "2": [voxels[1]]}}),
            encoding="utf-8",
        )
        cases.append(path)
    return nnUNetDataset(
        cases,
        batch_size=2,
        patch_size=patch_size if augmentor is None else augmentor.initial_patch_size,
        final_patch_size=patch_size,
        augmentor=augmentor,
        train_cfg=TrainingConfig(iters_per_epoch=4),
        net_cfg=None,
        augment=augmentor is not None,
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


@pytest.mark.parametrize("augmentation", ["spatial", "intensity"])
def test_resumed_grain_stream_skips_earlier_epochs(tmp_path, monkeypatch, augmentation):
    pytest.importorskip("grain")
    patch_size = (5, 6)
    augmentor = AugmentationPipeline(
        AugmentationConfig(intensity_augmentation=augmentation == "intensity"),
        patch_size=patch_size,
        seed=27,
        normalization_mask_channels=(0,) if augmentation == "intensity" else (),
    )
    dataset = _dataset(tmp_path, patch_size, foreground=True, augmentor=augmentor)
    baseline = list(build_pygrain_dataset(dataset, shuffle=True, seed=27, num_epochs=3))
    requested = []
    sample = dataset._sample_batch

    def observe(index, *, seed):
        requested.append(index)
        return sample(index, seed=seed)

    monkeypatch.setattr(dataset, "_sample_batch", observe)
    resumed = build_pygrain_dataset(dataset, shuffle=True, seed=27, num_epochs=3, start_epoch=1)
    for observed, expected in zip(resumed, baseline[len(dataset) :], strict=True):
        for value, reference in zip(observed, expected, strict=True):
            np.testing.assert_array_equal(value, reference)
    assert sorted(requested) == list(range(len(dataset), 3 * len(dataset)))


def test_bounded_grain_prefetch_preserves_shuffled_samples(tmp_path, monkeypatch):
    grain = pytest.importorskip("grain.python")
    convert = grain.MapDataset.to_iter_dataset
    observed = []

    def record_options(self, read_options=None, **kwargs):
        observed.append(read_options)
        return convert(self, read_options=read_options, **kwargs)

    monkeypatch.setattr(grain.MapDataset, "to_iter_dataset", record_options)
    dataset = _dataset(tmp_path, (5, 6), foreground=True)
    settings = dict(shuffle=True, seed=27, num_threads=4, num_epochs=2)
    baseline = list(build_pygrain_dataset(dataset, **settings))
    bounded = list(build_pygrain_dataset(dataset, prefetch_buffer_size=4, **settings))

    assert len(baseline) == 2 * len(dataset)
    assert observed == [
        grain.ReadOptions(num_threads=4),
        grain.ReadOptions(num_threads=4, prefetch_buffer_size=4),
    ]
    for actual, expected in zip(bounded, baseline, strict=True):
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(value, reference)


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_grain_prefetch_rejects_nonpositive_or_noninteger_size(size):
    with pytest.raises(ValueError, match="prefetch_buffer_size must be a positive integer"):
        build_pygrain_dataset(None, prefetch_buffer_size=size)


@pytest.mark.parametrize("patch_size", [(5, 6), (4, 5, 6)], ids=["slice", "volume"])
@pytest.mark.parametrize("intensity", [False, True], ids=["spatial", "intensity"])
def test_seeded_augmentation_survives_probes_and_reader_changes(tmp_path, patch_size, intensity):
    pytest.importorskip("grain")
    augmentor = AugmentationPipeline(
        AugmentationConfig(p_rotation=1, p_scale=0.5, intensity_augmentation=intensity),
        patch_size=patch_size,
        seed=27,
        normalization_mask_channels=(0,) if intensity else (),
    )
    dataset = _dataset(tmp_path, patch_size, foreground=True, augmentor=augmentor)
    expected = list(build_pygrain_dataset(dataset, shuffle=True, seed=27, num_threads=1))
    stream = build_pygrain_dataset(dataset, shuffle=True, seed=27, num_threads=3)
    probe = iter(stream)
    next(probe)
    del probe
    actual = list(stream)
    for observed, reference in zip(actual, expected, strict=True):
        for value, expected_value in zip(observed, reference, strict=True):
            np.testing.assert_array_equal(value, expected_value)
