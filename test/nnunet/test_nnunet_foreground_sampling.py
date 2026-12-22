import json

import numpy as np
import pytest

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline
from medicai.trainers.nnunet.data.preprocessing.pipeline import _collect_class_locations


def test_foreground_location_pool_is_uniform_reproducible_and_keeps_one_percent():
    label = np.ones((1100, 1000), dtype=np.int16)
    label[0, 0] = 9
    label[0, 1] = 0
    locations = _collect_class_locations(label, ignore_class_ids=[9])
    assert set(locations) == {"1"}
    coordinates = np.asarray(locations["1"])
    flat = np.ravel_multi_index(tuple(coordinates.T), label.shape)
    assert flat.size == np.unique(flat).size == 11_000
    assert (flat >= 2).all()
    assert (np.diff(flat) < 0).any()  # The sample is not a strided raster walk.
    assert _collect_class_locations(label, ignore_class_ids=[9]) == locations


def test_small_overlapping_regions_keep_all_valid_locations_in_order():
    labels = np.array([[0, 1, 4, 9], [4, 9, 1, 0]], dtype=np.int32)
    result = _collect_class_locations(
        labels, task_type="region_based", regions=((1, 4, 9), (4,)), ignore_class_ids=[9]
    )
    assert result == {
        "1": [[0, 1], [0, 2], [1, 0], [1, 2]],
        "2": [[0, 2], [1, 0]],
    }


@pytest.mark.integration
@pytest.mark.parametrize("task_type", ["multi_class", "region_based"])
def test_incremental_preprocessing_refreshes_sampling_without_rewriting_case(tmp_path, task_type):
    image_path, label_path = tmp_path / "image.npy", tmp_path / "label.npy"
    image = np.ones((7, 9), dtype=np.float32)
    label = np.zeros(image.shape, dtype=np.int16)
    label[1, 2] = 1
    label[2, 3] = 2
    label[3, 4] = 9
    np.save(image_path, image)
    np.save(label_path, label)
    regions = {"whole": [1, 2], "core": [2]} if task_type == "region_based" else {}
    task = TaskSpec(
        task_type,
        ["image"],
        {"background": 0, "outer": 1, "core": 2},
        regions=regions,
        regions_class_order=[1, 2] if regions else None,
        ignore_class_ids=[9],
    )
    pipeline = nnUNetPipeline(tmp_path / "run")
    DatasetManifest(task, [CaseRecord("sample", image_path, label_path, "HW", (1, 1))]).to_json(
        pipeline.manifest_file
    )
    pipeline.analyze().raise_if_errors()
    pipeline.plan()
    pipeline.preprocess(configurations="2d", num_workers=1)
    folder = pipeline.preprocessed_dir / "2d"
    properties = folder / "properties" / "sample.json"
    payload = json.loads(properties.read_text(encoding="utf-8"))
    before = payload.copy()
    payload.pop("foreground_sampling_version", None)
    payload["class_locations"] = {"1": [[6, 8]]}
    properties.write_text(json.dumps(payload), encoding="utf-8")
    case = folder / "sample.npz"
    previous_mtime = case.stat().st_mtime_ns
    previous_bytes = case.read_bytes()

    report = pipeline.preprocess(configurations="2d", num_workers=1)["configurations"]["2d"]
    refreshed = json.loads(properties.read_text(encoding="utf-8"))
    assert report["skipped_cases"] == report["refreshed_sampling_cases"] == ["sample"]
    assert report["processed_cases"] == []
    assert refreshed == before
    assert case.stat().st_mtime_ns == previous_mtime
    assert case.read_bytes() == previous_bytes
    again = pipeline.preprocess(configurations="2d", num_workers=1)["configurations"]["2d"]
    assert again["skipped_cases"] == ["sample"]
    assert again["refreshed_sampling_cases"] == []
