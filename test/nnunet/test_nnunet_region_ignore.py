import json

import keras
import numpy as np
import pytest

from medicai.trainers.nnunet import preprocessing as preprocess_module
from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
from medicai.trainers.nnunet.preprocessing import preprocess_case
from medicai.trainers.nnunet.sampling.dataset import nnUNetDataset
from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig, nnUNetPlan


def _config():
    return NetworkConfig(
        spatial_dims=3,
        patch_size=[8, 8, 8],
        batch_size=1,
        n_pooling=2,
        pool_op_kernel_sizes=[[2, 2, 2], [2, 2, 2]],
        base_filters=4,
        max_filters=8,
        n_classes=2,
        output_activation="sigmoid",
    )


def _dataset(case_file):
    config = _config()
    return nnUNetDataset(
        case_files=[case_file],
        batch_size=1,
        patch_size=config.patch_size,
        augmentor=None,
        train_cfg=TrainingConfig(),
        net_cfg=config,
        task_type="region_based",
        augment=False,
        ignore_class_ids=[4, 9],
        regions=((1, 4), (1,)),
    )


def test_region_ignore_mask_survives_preprocessing_and_sampling(tmp_path):
    image = np.ones((4, 4, 4), dtype=np.float32)
    label = np.zeros(image.shape, dtype=np.int16)
    label[1, 1, 1] = 1
    label[2, 2, 2] = 4
    label[3, 3, 3] = 9
    image_path, label_path = tmp_path / "image.npy", tmp_path / "label.npy"
    np.save(image_path, image)
    np.save(label_path, label)
    cache = tmp_path / "case.npz"
    properties_path = tmp_path / "properties" / "case.json"
    preprocess_case(
        image_paths=[str(image_path)],
        label_paths=str(label_path),
        target_spacing=[1.0, 1.0, 1.0],
        normalization_schemes=["z_score"],
        intensity_stats={},
        modalities=["T1"],
        output_path=cache,
        properties_output_path=properties_path,
        item_type="multi-label",
        label_output="regions",
        regions=[[1, 4], [1]],
        ignore_class_ids=[4, 9],
        original_spacing_override=[1.0, 1.0, 1.0],
        image_layout="DHW",
        label_layout="DHW",
        do_crop=False,
    )

    with np.load(cache) as archive:
        cached = archive["label"]
        annotated_locations = archive["annotated_locations"]
    np.testing.assert_array_equal(cached, label)
    np.testing.assert_array_equal(annotated_locations, np.flatnonzero(~np.isin(label, [4, 9])))
    locations = json.loads(properties_path.read_text())["class_locations"]
    assert locations == {"1": [[1, 1, 1]], "2": [[1, 1, 1]]}

    images, targets = _dataset(cache)[0]
    final = targets["final"]
    assert final.shape == (1, 8, 8, 8, 3)
    assert targets["aux_0"].shape == (1, 4, 4, 4, 3)
    assert (final[..., -1] == 0).sum() == 2
    assert (final[..., :-1][final[..., -1] == 0] == 0).all()
    np.testing.assert_array_equal(final[final[..., 0] > 0], [[1, 1, 1]])
    assert final[0, 0, 0, 0, -1] == 1

    config = _config()
    plan = nnUNetPlan(task_type="region_based", plan_3d_fullres=config, ignore_class_ids=[4, 9])
    trainer = nnUNetTrainer(
        model=build_unet_from_config(config),
        train_dataset=None,
        val_dataset=None,
        plan=plan,
        train_config=TrainingConfig(checkpoint_dir=str(tmp_path)),
        configuration="3d_fullres",
        auto_compile=False,
    )
    trainer.compile(jit_compile=False)
    train = trainer.model.train_on_batch(images, targets, return_dict=True)
    validation = trainer.model.test_on_batch(images, targets, return_dict=True)
    assert np.isfinite(train["loss"])
    assert np.isfinite(validation["final_foreground_dice"])


@pytest.mark.parametrize("channels", [2, 3], ids=["regions", "regions-with-validity"])
def test_region_sampler_rejects_a_pre_encoded_cache(tmp_path, channels):
    cache = tmp_path / "old_case.npz"
    np.savez(
        cache,
        image=np.zeros((4, 4, 4, 1), dtype=np.float32),
        label=np.zeros((4, 4, 4, channels), dtype=np.int16),
    )
    with pytest.raises(ValueError, match=r"categorical region labels.*pipeline\.preprocess"):
        _dataset(cache)[0]


@pytest.mark.parametrize("shape", [(5, 5), (5, 5, 5)], ids=["2d", "3d"])
def test_region_memberships_are_encoded_after_categorical_warp(tmp_path, monkeypatch, shape):
    rank = len(shape)
    layout = "HW" if rank == 2 else "DHW"
    image = np.ones(shape, dtype=np.float32)
    label = np.ones(shape, dtype=np.int32)
    boundary = (1,) * rank
    center = (2,) * rank
    label[boundary] = 4
    label[center] = 9
    image_path, label_path = tmp_path / "image.npy", tmp_path / "label.npy"
    np.save(image_path, image)
    np.save(label_path, label)
    cache = tmp_path / "case.npz"
    regions = ((1, 4), (4,))
    # Keep the full source patch so the expected affine sample coordinates stay fixed.
    monkeypatch.setattr(
        preprocess_module, "collect_annotated_locations", lambda *_: np.array([0], dtype=np.int32)
    )
    preprocess_case(
        image_paths=[image_path],
        label_paths=label_path,
        target_spacing=[1] * rank,
        normalization_schemes=["z_score"],
        intensity_stats={},
        modalities=["T1"],
        output_path=cache,
        configuration="2d" if rank == 2 else "3d_fullres",
        item_type="region_based",
        label_output="regions",
        regions=regions,
        ignore_class_ids=[9],
        original_spacing_override=[1] * rank,
        image_layout=layout,
        label_layout=layout,
        do_crop=False,
    )
    augmentor = AugmentationPipeline(
        AugmentationConfig(
            prob_rotation=0,
            prob_scale=1,
            prob_mirror=0,
            scale_range=(0.6, 0.6),
            label_fill_value=-1,
        ),
        patch_size=shape,
        label_ids=(0, 1, 4, 9),
    )
    dataset = nnUNetDataset(
        [cache],
        1,
        shape,
        augmentor,
        TrainingConfig(deep_supervision=False),
        None,
        task_type="region_based",
        ignore_class_ids=[9],
        regions=regions,
    )
    _, target = dataset[0]
    # Label 4 is closest, but label 1 has the most interpolation support.
    np.testing.assert_array_equal(target[(0, *boundary)], [1, 0, 1])
    np.testing.assert_array_equal(target[(0, *center)], [0, 0, 0])


def test_region_ignore_masks_default_loss_and_metric(tmp_path):
    config = _config()
    plan = nnUNetPlan(task_type="region_based", plan_3d_fullres=config, ignore_class_ids=[4, 9])
    trainer = nnUNetTrainer(
        model=keras.Sequential(),
        train_dataset=None,
        val_dataset=None,
        plan=plan,
        train_config=TrainingConfig(checkpoint_dir=str(tmp_path), deep_supervision=False),
        configuration="3d_fullres",
        auto_compile=False,
    )
    loss, _ = trainer.create_loss()
    (metric,) = trainer.create_metrics()

    target = np.zeros((1, 2, 2, 2, 3), dtype=np.float32)
    target[:, 0, ..., -1] = 1
    target[:, 0, ..., :-1] = 1
    prediction = target[..., :-1].copy()
    ignored_changed = prediction.copy()
    ignored_changed[:, 1] = 1
    baseline_loss = keras.ops.convert_to_numpy(loss(target, prediction))
    assert baseline_loss < 1e-5
    np.testing.assert_allclose(loss(target, ignored_changed), baseline_loss)
    metric.update_state(target, prediction)
    baseline_dice = keras.ops.convert_to_numpy(metric.result())
    np.testing.assert_allclose(baseline_dice, 1.0)
    metric.reset_state()
    metric.update_state(target, ignored_changed)
    np.testing.assert_allclose(metric.result(), baseline_dice)

    completely_ignored = np.zeros_like(target)
    np.testing.assert_allclose(loss(completely_ignored, ignored_changed), 0.0)
    metric.reset_state()
    metric.update_state(completely_ignored, ignored_changed)
    assert np.isnan(keras.ops.convert_to_numpy(metric.result()))
