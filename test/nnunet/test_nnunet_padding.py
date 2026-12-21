from dataclasses import replace

import numpy as np
import pytest

from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.data.augmentation.transforms import AugmentationPipeline
from medicai.trainers.nnunet.data.preprocessing import pipeline as preprocess_module


@pytest.mark.integration
@pytest.mark.parametrize("rank", [2, 3], ids=["2d", "3d"])
@pytest.mark.parametrize("padding", ["crop", "affine"])
@pytest.mark.parametrize(
    ("task_type", "ignore_id"),
    [("binary", 9), ("multi_class", 9), ("region_based", 9), ("region_based", -1)],
)
def test_padding_becomes_background_without_removing_annotated_ignore_ids(
    tmp_path, monkeypatch, task_type, ignore_id, padding, rank
):
    pytest.importorskip("grain")
    shape = (11 if padding == "crop" else 13,) * rank
    center = (0, *((6,) * rank))
    corner = (0, *((0,) * rank))
    configuration, layout = ("2d", "HW") if rank == 2 else ("3d_fullres", "DHW")
    label = np.ones(shape, dtype=np.int16)
    label[tuple(size // 2 for size in shape)] = ignore_id
    image_path, label_path = tmp_path / "image.npy", tmp_path / "label.npy"
    np.save(image_path, np.arange(1, label.size + 1, dtype=np.float32).reshape(shape))
    np.save(label_path, label)
    labels = {"background": 0, "outer": 1}
    if task_type == "multi_class":
        labels["core"] = 2
    if task_type == "region_based":
        labels["core"] = 4
    task = TaskSpec(
        task_type,
        ["image"],
        labels,
        ignore_class_ids=[ignore_id],
        **(
            {"regions": {"whole": [1, 4], "core": [4]}, "regions_class_order": [1, 4]}
            if task_type == "region_based"
            else {}
        ),
    )
    pipeline = nnUNetPipeline(tmp_path / "run")
    DatasetManifest(
        task,
        [CaseRecord(case, image_path, label_path, layout, (1,) * rank) for case in ("a", "b")],
    ).to_json(pipeline.manifest_file)
    pipeline.analyze().raise_if_errors()
    plan = pipeline.plan()
    network = plan.get_configuration(configuration)
    network.patch_size, network.batch_size, network.deep_supervision = [13] * rank, 1, False
    plan.to_json(pipeline.plan_path)
    # Anchor the crop at its lower bound so this fixture isolates padding semantics.
    monkeypatch.setattr(
        preprocess_module, "_collect_annotated_locations", lambda *_: np.array([0], dtype=np.int32)
    )
    pipeline.preprocess(configurations=configuration, num_workers=1)

    def fixed_augmentor(config, **kwargs):
        config = replace(
            config,
            p_mirror=0.0,
            p_rotation=0.0,
            p_scale=float(padding == "affine"),
            scale_range=(2.0, 2.0),
        )
        augmentor = AugmentationPipeline(config, **kwargs)
        # Isolate affine fill from crop padding in the affine fixture.
        augmentor.initial_patch_size = augmentor.patch_size
        return augmentor

    monkeypatch.setattr(pipeline_module, "AugmentationPipeline", fixed_augmentor)
    cv = CrossValidationConfig(n_folds=2)
    for split in ("train", "validation") if padding == "crop" else ("train",):
        stream = pipeline.dataset(
            split=split, cross_validation=cv, configuration=configuration, num_threads=1
        )
        _, target = next(iter(stream))
        if task_type == "region_based":
            np.testing.assert_array_equal(target[corner], [0, 0, 1])
            np.testing.assert_array_equal(target[center], [0, 0, 0])
            assert (target[0, ..., -1] == 0).sum() == 1
        else:
            assert target[(*corner, 0)] == 0
            assert target[(*center, 0)] == ignore_id
            assert (target == ignore_id).sum() == 1
