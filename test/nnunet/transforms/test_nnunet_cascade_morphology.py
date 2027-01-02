import keras
import numpy as np
import pytest
from keras import ops
from scipy.signal import correlate

from medicai.trainers.nnunet.sampling.dataset import build_pygrain_dataset, nnUNetDataset
from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.transforms.random.random_cascade_morphology import (
    _CLOSE,
    _DILATE,
    _ERODE,
    _OPEN,
    RandomCascadeMorphology,
    ball_morphology,
)
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig
from medicai.transforms import Compose


@pytest.mark.parametrize(
    "radius", [1, 1.75, 2.5, 3.25, 8], ids=["r1", "r1.75", "r2.5", "r3.25", "r8"]
)
@pytest.mark.parametrize(
    "operation", [_DILATE, _ERODE, _OPEN, _CLOSE], ids=["dilate", "erode", "open", "close"]
)
def test_ball_morphology_matches_noninteger_reference_footprint(radius, operation):
    mask = np.zeros((17, 16, 15), dtype=bool)
    mask[0:10, 0:13, 2:13] = True
    mask[5:7, 5:7, 5:7] = False
    mask[15, 14, 14] = True
    coordinates = np.linspace(-radius, radius, int(2 * radius + 1))
    z, y, x = np.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
    # Keep mathematically on-sphere points even if the linspace rounds outwards.
    footprint = (x**2 + y**2 + z**2 <= radius**2 + 1e-12).astype(np.int32)
    width = footprint.shape[0] - 1

    def dilate(value):
        padded = np.pad(value.astype(np.int32), [(width // 2, (width + 1) // 2)] * 3)
        return correlate(padded, footprint, mode="valid", method="direct") > 0

    def erode(value):
        return ~dilate(~value)

    reference = (dilate, erode, lambda x: dilate(erode(x)), lambda x: erode(dilate(x)))[operation]
    actual = ball_morphology(
        ops.convert_to_tensor(mask), radius, 8, ops.convert_to_tensor(operation)
    )
    np.testing.assert_array_equal(ops.convert_to_numpy(actual), reference(mask))


def test_cascade_morphology_reassigns_gained_voxels_and_touches_only_prior(monkeypatch):
    prior = np.zeros((5, 5, 5, 1), dtype=np.int32)
    prior[2, 2, 2, 0] = 4
    prior[2, 2, 3, 0] = 1
    transform = RandomCascadeMorphology((4, 1), prob=1, radius_range=(1, 1), seed=2)
    monkeypatch.setattr(keras.random, "shuffle", lambda x, **_: x)
    monkeypatch.setattr(
        transform, "random_integers", lambda **_: ops.convert_to_tensor([_DILATE, _ERODE])
    )
    monkeypatch.setattr(
        transform,
        "random_uniform",
        lambda shape, **_: (
            ops.convert_to_tensor([0.0, 1.0]) if shape else ops.convert_to_tensor(0.0)
        ),
    )
    image = np.ones(prior.shape, dtype=np.float32)
    result = transform({"image": image, "label": prior, "previous_stage": prior})
    np.testing.assert_array_equal(ops.convert_to_numpy(result["image"]), image)
    np.testing.assert_array_equal(ops.convert_to_numpy(result["label"]), prior)
    changed = ops.convert_to_numpy(result["previous_stage"])
    assert changed[2, 2, 3, 0] == 4
    assert np.count_nonzero(changed) == 7


def test_cascade_training_priors_replay_but_validation_does_not_perturb(tmp_path):
    pytest.importorskip("grain")
    shape = (9, 9, 9)
    image = np.full((*shape, 1), 2, dtype=np.float32)
    prior = np.zeros(shape, dtype=np.int32)
    prior[2:5, 2:5, 2:5] = 1
    prior[5:8, 5:8, 5:8] = 4
    case, prior_path = tmp_path / "case.npz", tmp_path / "prior.npz"
    np.savez(case, image=image, label=prior)
    np.savez(prior_path, segmentation=prior)
    augmentor = AugmentationPipeline(
        AugmentationConfig(
            prob_rotation=0,
            prob_scale=0,
            prob_mirror=0,
            prob_cascade_morphology=1,
            prob_cascade_component_removal=0,
        ),
        patch_size=shape,
        seed=11,
        cascade=True,
        previous_stage_ids=(0, 1, 4),
    )

    def dataset(augment):
        return nnUNetDataset(
            [case],
            1,
            shape,
            augmentor,
            TrainingConfig(iters_per_epoch=5, deep_supervision=False),
            NetworkConfig(cascade_labels=[1, 4]),
            augment=augment,
            previous_stage={"case": prior_path},
        )

    valid, valid_targets = dataset(augment=False)[0]
    np.testing.assert_array_equal(valid[0, ..., 1:], prior[..., None] == [1, 4])
    train = dataset(augment=True)
    expected = list(build_pygrain_dataset(train, shuffle=True, seed=27, num_threads=1))
    threaded = build_pygrain_dataset(train, shuffle=True, seed=27, num_threads=3)
    probe = iter(threaded)
    next(probe)
    del probe
    assert any(not np.array_equal(images, valid) for images, _ in expected)
    for (images, targets), (reference, _) in zip(threaded, expected, strict=True):
        np.testing.assert_array_equal(images, reference)
        np.testing.assert_array_equal(images[..., :1], image[None])
        np.testing.assert_array_equal(targets, valid_targets)
        assert (images[..., 1:].sum(axis=-1) <= 1).all()


@pytest.mark.gpu
def test_train_size_morphology_runs_on_gpu(monkeypatch):
    prior = np.zeros((128, 128, 128, 1), dtype=np.float32)
    prior[32:96, 32:96, 32:96, 0] = 1
    with keras.device("gpu:0"):
        transform = RandomCascadeMorphology(
            (1,), prob=1, channel_prob=1, radius_range=(8, 8), seed=2
        )
        monkeypatch.setattr(
            transform, "random_integers", lambda **_: ops.convert_to_tensor([_DILATE])
        )
        augment = Compose([transform], jit_compile=keras.config.backend() == "jax")
        result = augment({"previous_stage": ops.convert_to_tensor(prior)})["previous_stage"]
    device = str(result.device).lower()
    assert "cuda" in device or "gpu" in device
    result = ops.convert_to_numpy(result)[..., 0]
    assert result[24, 45, 45] == 1
    assert result[23, 45, 45] == 0
