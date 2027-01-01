import json

import keras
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


@pytest.mark.integration
@pytest.mark.parametrize("task_type", ["binary", "multi_class", "region_based"])
def test_native_2d_from_raw_dataset_to_source_prediction(tmp_path, monkeypatch, task_type):
    pytest.importorskip("grain")
    monkeypatch.setattr(pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", 2)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_VALIDATION_STEPS", 1)
    shape = (20, 26)
    packed = task_type == "region_based"
    layout = {"binary": "HW", "multi_class": "HWC", "region_based": "WHC"}[task_type]
    output_channels = {"binary": 1, "multi_class": 3, "region_based": 2}[task_type]
    task = (
        TaskSpec(
            "region_based",
            [f"band_{i}" for i in range(5)],
            {"background": 0, "outer": 1, "core": 4},
            regions={"whole": [1, 4], "core": [4]},
            regions_class_order=[1, 4],
            ignore_class_ids=[9],
        )
        if packed
        else TaskSpec(
            task_type,
            ["image"],
            {"background": 0, "object": 1, **({"center": 2} if task_type == "multi_class" else {})},
        )
    )
    cases = []
    rng = np.random.default_rng(25)
    for i in range(3):
        label = np.zeros(shape, dtype=np.int16)
        label[6:14, 8:17] = 1
        if packed:
            label[8:12, 11:15] = 4
            label[5, 6] = 9
        elif task_type == "multi_class":
            label[8:12, 11:15] = 2
        channels = len(task.channel_names)
        image = np.zeros((*shape, channels), dtype=np.float32)
        image[3:17, 5:23] = rng.uniform(0.2, 1.3, (14, 18, channels))
        image += (label > 0)[..., None]
        source = {"HW": image[..., 0], "HWC": image, "WHC": image.transpose(1, 0, 2)}[layout]
        image_path, label_path = tmp_path / f"image_{i}.npy", tmp_path / f"label_{i}.npy"
        np.save(image_path, source)
        np.save(label_path, label)
        spacing = (1.0, 2.0) if packed and i == 0 else (2.0, 1.0) if i == 0 else (1.0, 1.0)
        cases.append(
            CaseRecord(
                f"case_{i}", image_path, label_path, {"image": layout, "label": "HW"}, spacing
            )
        )

    pipeline = nnUNetPipeline(tmp_path / "run")
    manifest = DatasetManifest(task=task, cases=cases, name="Native2D")
    manifest.to_json(pipeline.manifest_file)
    analysis = pipeline.analyze()
    analysis.raise_if_errors()
    fingerprint = analysis.fingerprint
    assert fingerprint.spatial_dims == 2
    assert fingerprint.median_size == [14, 18]
    assert fingerprint.median_spacing == [1, 1]
    assert fingerprint.spacings[0] == [2, 1]
    assert set(fingerprint.intensity_stats) == set(task.channel_names)

    plan = pipeline.plan()
    assert list(plan.configurations) == ["2d"]
    network = plan.plan_2d
    network.base_filters, network.max_filters, network.batch_size = 4, 8, 2
    plan.to_json(pipeline.plan_path)
    assert pipeline.preprocess(num_workers=1)["configurations"]["2d"]["processed_cases"] == [
        case.id for case in cases
    ]
    cache = pipeline.preprocessed_dir / "2d"
    with np.load(cache / "case_0.npz") as archive:
        assert archive["image"].shape == (28, 18, channels)
        assert archive["label"].shape == (28, 18)
    props = json.loads((cache / "properties" / "case_0.json").read_text())
    assert props["bbox"] == [[3, 17], [5, 23]]
    assert all(len(coord) == 2 for coords in props["class_locations"].values() for coord in coords)

    reopened = nnUNetPipeline(pipeline.input_path)
    cv = CrossValidationConfig(
        splits=[{"train": [c.id for c in cases if c != val], "val": [val.id]} for val in cases]
    )
    streams = []
    build_stream = pipeline_module.build_pygrain_dataset

    def record_augmentation(dataset, **kwargs):
        streams.append((dataset.augment, dataset._batch_augmentor is not None))
        return build_stream(dataset, **kwargs)

    monkeypatch.setattr(pipeline_module, "build_pygrain_dataset", record_augmentation)
    use_batch_augmentor = keras.config.backend() == "jax"
    images, targets = next(iter(reopened.dataset(cross_validation=cv)))
    assert streams == [(True, use_batch_augmentor)]
    assert images.shape == (2, *network.patch_size, channels)
    assert targets["final"].shape == (2, *network.patch_size, 3 if packed else 1)
    reopened.compile(jit_compile=False)
    history = reopened.fit(cross_validation=cv, epochs=1, verbose=0)
    assert (True, use_batch_augmentor) in streams[1:]
    assert (False, False) in streams[1:]
    assert (False, True) not in streams
    assert np.isfinite(history["val_loss"]).all()
    assert {key for key in history if key.startswith("val_dice_")} == {
        "binary": {"val_dice_object"},
        "multi_class": {"val_dice_object", "val_dice_center"},
        "region_based": {"val_dice_whole", "val_dice_core"},
    }[task_type]
    assert (
        reopened.load_model(checkpoint="final").nnunet_output_spec["channels"]["final"]
        == output_channels
    )

    evaluated = reopened.evaluate(save_probabilities=True)
    (held_out,) = evaluated["metric_per_case"]
    assert held_out["case_id"] == "case_0"
    expected_shape = shape[::-1] if packed else shape
    assert np.load(held_out["prediction_file"]).shape == expected_shape
    with np.load(held_out["probabilities_file"]) as archive:
        assert archive["probabilities"].shape == (*expected_shape, output_channels)
        assert "affine" not in archive

    new_image = tmp_path / "unseen.npy"
    np.save(new_image, source * 2)
    prediction = reopened.predict(
        new_image,
        tmp_path / "prediction.npy",
        input_layout=layout,
        checkpoint="final",
    )
    predicted = np.load(prediction)
    assert predicted.shape == expected_shape
    assert np.all(predicted[:3] == 0)
    assert set(np.unique(predicted)) <= set(task.class_names.values())


@pytest.mark.parametrize("invalid", ["image-channels", "label-channels"])
def test_native_2d_analysis_rejects_mismatched_channels(tmp_path, invalid):
    image_path, label_path = tmp_path / "image.npy", tmp_path / "label.npy"
    np.save(
        image_path, np.ones((12, 16, 2 if invalid == "image-channels" else 1), dtype=np.float32)
    )
    np.save(label_path, np.ones((12, 16, 2 if invalid == "label-channels" else 1), dtype=np.int16))
    pipeline = nnUNetPipeline(tmp_path)
    DatasetManifest(
        task=TaskSpec("binary", ["image"], {"background": 0, "lesion": 1}),
        cases=[CaseRecord("a", image_path, label_path, {"image": "HWC", "label": "HWC"})],
    ).to_json(pipeline.manifest_file)
    errors = pipeline.analyze().errors
    assert len(errors) == 1
    assert (
        "TaskSpec.channel_names" if invalid == "image-channels" else "one categorical ID"
    ) in errors[0]
