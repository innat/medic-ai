import json

import numpy as np
import pytest
from scipy.ndimage import zoom

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline
from medicai.trainers.nnunet.inference.predictor import prepare_volume
from medicai.trainers.nnunet.transforms.spatial.resampling import resample_channels
from medicai.trainers.nnunet.utils.config import (
    DatasetFingerprint,
    PreprocessedCaseProperties,
    nnUNetPlan,
)


def _reference(data, shape):
    factors = tuple(target / source for target, source in zip(shape, data.shape, strict=True))
    result = zoom(data, factors, order=3, mode="nearest", grid_mode=True)
    return np.clip(result, data.min(), data.max())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("configuration", "spacing", "target_spacing", "shape", "output_shape", "coarse_axis"),
    [
        ("2d", (1, 1), (1, 0.5), (3, 4), (3, 8), None),
        ("2d", (1, 1, 1), (3, 1, 0.5), (3, 4, 5), (3, 4, 10), 0),
        ("3d_fullres", (1, 1, 1), (0.6, 1, 0.5), (3, 4, 5), (5, 4, 10), None),
        ("3d_fullres", (1, 4, 1), (1, 2, 0.5), (3, 4, 5), (3, 8, 10), 1),
    ],
    ids=["native-2d", "slice-wise-2d", "isotropic-3d", "nonleading-coarse-axis"],
)
def test_spline_image_resampling_matches_reference(
    configuration, spacing, target_spacing, shape, output_shape, coarse_axis
):
    data = np.random.default_rng(13).normal(size=shape).astype(np.float32)
    (actual,) = resample_channels(
        [data],
        spacing,
        target_spacing,
        configuration,
        separate_coarse_axis=configuration != "2d",
        image_resampling="cubic_spline",
    )
    if coarse_axis is None:
        expected = _reference(data, output_shape)
    else:
        plane_shape = tuple(size for axis, size in enumerate(output_shape) if axis != coarse_axis)
        planes = np.stack(
            [_reference(plane, plane_shape) for plane in np.moveaxis(data, coarse_axis, 0)]
        )
        count = output_shape[coarse_axis]
        indices = (2 * np.arange(count) + 1) * len(planes) // (2 * count)
        expected = np.moveaxis(planes[indices], 0, coarse_axis)
    np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=5e-6)


@pytest.mark.integration
def test_default_spline_updates_cache_and_prediction_input(tmp_path):
    raw_image = np.ones((5, 6), dtype=np.float32)
    raw_image[1, 2] = 20
    raw_label = np.zeros((5, 6), dtype=np.int32)
    raw_label[1, 2] = 1
    image_path, label_path = tmp_path / "image.npy", tmp_path / "label.npy"
    np.save(image_path, raw_image)
    np.save(label_path, raw_label)
    task = TaskSpec("binary", ["T1"], {"background": 0, "lesion": 1})
    manifest = DatasetManifest(
        task, [CaseRecord("case", image_path, label_path, input_layout="HW")]
    )
    pipeline = nnUNetPipeline(tmp_path / "work")
    manifest.to_json(pipeline.manifest_file)
    linear_plan = pipeline.plan()
    assert linear_plan.image_resampling == "cubic_spline"
    linear_plan.image_resampling = "linear"
    linear_plan.get_configuration("2d").target_spacing = [0.5, 0.5]
    linear_plan.to_json(pipeline.plan_path)
    cache_dir = pipeline.preprocessed_dir / "2d"
    pipeline.preprocess(configurations="2d", num_workers=1)
    with np.load(cache_dir / "case.npz", allow_pickle=False) as old:
        linear_image, linear_label = old["image"], old["label"]
    properties_path = cache_dir / "properties" / "case.json"
    for path in (pipeline.plan_path, properties_path):
        legacy = json.loads(path.read_text(encoding="utf-8"))
        del legacy["image_resampling"]
        path.write_text(json.dumps(legacy), encoding="utf-8")
    assert nnUNetPlan.from_json(pipeline.plan_path).image_resampling == "linear"
    reports = pipeline.preprocess(configurations="2d", num_workers=1)["configurations"]
    assert reports["2d"]["skipped_cases"] == ["case"]

    new_plan = pipeline.plan()
    new_plan.get_configuration("2d").target_spacing = [0.5, 0.5]
    new_plan.to_json(pipeline.plan_path)
    saved_plan = nnUNetPlan.from_json(pipeline.plan_path)
    assert saved_plan.image_resampling == "cubic_spline"
    with pytest.raises(ValueError, match="different resampling policy"):
        pipeline.dataset()
    reports = pipeline.preprocess(configurations="2d", num_workers=1)["configurations"]
    assert reports["2d"]["processed_cases"] == ["case"]
    properties = PreprocessedCaseProperties.from_json(properties_path)
    assert properties.image_resampling == "cubic_spline"
    with np.load(cache_dir / "case.npz", allow_pickle=False) as new:
        cached_image = new["image"]
        assert not np.allclose(cached_image, linear_image)
        np.testing.assert_array_equal(new["label"], linear_label)

    volume = prepare_volume(
        [image_path],
        manifest=manifest,
        plan=saved_plan,
        network=saved_plan.get_configuration("2d"),
        fingerprint=DatasetFingerprint.from_json(pipeline.fingerprint_path),
        configuration="2d",
        input_layout="HW",
    )
    np.testing.assert_array_equal(volume.image, cached_image)
    reports = pipeline.preprocess(configurations="2d", num_workers=1)["configurations"]
    assert reports["2d"]["skipped_cases"] == ["case"]
