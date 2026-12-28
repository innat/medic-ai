import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_real_planner_memory import (
    compare_estimates,
    drive_manifest,
)
from medicai.trainers.nnunet.planning import planners
from medicai.trainers.nnunet.utils.config import DatasetFingerprint


def test_native_2d_estimate_comparison_keeps_production_activation_count():
    shape, spacing = [584, 565], [1.0, 1.0]
    fingerprint = DatasetFingerprint(
        n_cases=20,
        n_classes=2,
        modalities=["R", "G", "B"],
        spacings=[spacing] * 20,
        sizes=[shape] * 20,
        median_size=shape,
        median_spacing=spacing,
        task_type="binary",
        spatial_dims=2,
    )
    count = planners.patch_activation_count
    result = compare_estimates(fingerprint, [8.0])
    assert planners.patch_activation_count is count
    assert result["configuration"] == "2d"
    assert result["presets"]["plain"]["nearest_fit_change"] is None
    transition = result["presets"]["resenc_m"]["nearest_fit_change"]
    assert transition["changed"] == ["batch_size"]
    assert (
        transition["current"]["patch_size"] == transition["final_head"]["patch_size"] == [512, 512]
    )
    assert (transition["current"]["batch_size"], transition["final_head"]["batch_size"]) == (12, 13)


def test_drive_preparation_packs_native_rgb_and_binary_training_masks(tmp_path):
    image_module = pytest.importorskip("PIL.Image")
    images = tmp_path / "DRIVE" / "training" / "images"
    manual = images.parent / "1st_manual"
    images.mkdir(parents=True)
    manual.mkdir()
    image = np.zeros((8, 12, 3), dtype=np.uint8)
    image[..., 0] = 100
    mask = np.zeros((8, 12), dtype=np.uint8)
    mask[2:4, 3:5] = 255
    for index in range(21, 41):
        image_module.fromarray(image).save(images / f"{index:02d}_training.tif")
        image_module.fromarray(mask).save(manual / f"{index:02d}_manual1.gif")

    manifest = drive_manifest(tmp_path, tmp_path / "raw")
    assert manifest.spatial_dims == 2
    assert len(manifest.cases) == 20
    assert manifest.cases[0].id == "drive_21"
    np.testing.assert_array_equal(np.load(manifest.cases[0].image), image)
    np.testing.assert_array_equal(np.load(manifest.cases[0].label), mask > 0)
