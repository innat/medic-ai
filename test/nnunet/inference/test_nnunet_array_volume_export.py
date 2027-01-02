import json
from pathlib import Path

import numpy as np
import pytest

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline
from medicai.trainers.nnunet.training.provenance import snapshot_validation_sources


@pytest.mark.parametrize("file_format", ["npy", "tiff"])
@pytest.mark.parametrize("configuration", ["2d", "3d_fullres"])
def test_predict_and_evaluate_array_volume(tmp_path, monkeypatch, file_format, configuration):
    shape = (11, 13, 17)
    extent = (slice(1, 9), slice(3, 11), slice(4, 15))
    spacing = (1, 4, 2)
    image = np.zeros(shape, dtype=np.float32)
    target = np.zeros(shape, dtype=np.int16)
    image[extent] = np.arange(image[extent].size).reshape(image[extent].shape) + 1
    target[extent] = 1
    cases = []
    for case in ("train", "holdout"):
        image_path = tmp_path / f"{case}.{file_format}"
        target_path = tmp_path / f"{case}_label.{file_format}"
        if file_format == "npy":
            np.save(image_path, image.transpose(2, 0, 1)[..., None])
            np.save(target_path, target)
            layout, source_spacing = {"image": "WDHC", "label": "DHW"}, (2, 1, 4)
            ordered_target = target.transpose(2, 0, 1)
        else:
            tifffile = pytest.importorskip("tifffile")
            tifffile.imwrite(image_path, image, photometric="minisblack")
            tifffile.imwrite(target_path, target, photometric="minisblack")
            image_path.with_suffix(".json").write_text(json.dumps({"spacing": spacing}))
            layout, source_spacing = {"image": "DHW", "label": "DHW"}, None
            ordered_target = target
        cases.append(CaseRecord(case, image_path, target_path, layout, source_spacing))

    pipeline = nnUNetPipeline(tmp_path / "work")
    DatasetManifest(task=TaskSpec(["MR"], {"background": 0, "object": 1}), cases=cases).to_json(
        pipeline.manifest_file
    )
    if file_format == "tiff":
        # Keep this manifest sidecar-backed instead of freezing the spacing in it.
        original_manifest = pipeline.manifest_file.read_text(encoding="utf-8")
        data = json.loads(original_manifest)
        for case in data["cases"]:
            case["spacing"] = None
        pipeline.manifest_file.write_text(json.dumps(data), encoding="utf-8")
    pipeline.analyze().raise_if_errors()
    plan = pipeline.plan()
    assert plan.transpose_forward == [1, 0, 2]
    network = plan.get_configuration(configuration)
    network.patch_size = [4] * network.spatial_dims
    network.target_spacing = [1.0] * network.spatial_dims
    plan.to_json(pipeline.plan_path)
    pipeline.set_configuration(configuration)
    if configuration == "3d_fullres" and file_format == "npy":
        # A cache built with a different resampling policy must be rebuilt.
        alternate_plan = plan.to_dict()
        alternate_plan["separate_coarse_axis"] = False
        pipeline.plan_path.write_text(json.dumps(alternate_plan), encoding="utf-8")
        pipeline.preprocess(configurations=configuration, num_workers=1)
        plan.to_json(pipeline.plan_path)
        with pytest.raises(ValueError, match="different resampling policy"):
            pipeline.dataset()
    report = pipeline.preprocess(configurations=configuration, num_workers=1)
    assert report["configurations"][configuration]["processed_cases"] == ["train", "holdout"]
    with np.load(pipeline.preprocessed_dir / configuration / "holdout.npz") as cache:
        if configuration == "3d_fullres":
            image_planes = cache["image"]
            np.testing.assert_array_equal(image_planes[::4], image_planes[3::4])

    class ConstantModel:
        def __call__(self, image, training=False):
            assert image.ndim == network.spatial_dims + 2 and image.shape[-1] == 1
            return np.broadcast_to(np.array([0.25, 0.75], dtype=np.float32), (*image.shape[:-1], 2))

    provenance = {
        "run_metadata": {"fold_train_cases": ["train"], "fold_validation_cases": ["holdout"]}
    }
    provenance["run_metadata"]["validation_sources"] = snapshot_validation_sources(
        DatasetManifest.from_json(pipeline.manifest_file),
        [pipeline.preprocessed_dir / configuration / "holdout.npz"],
        plan.preprocessed_properties_dirname,
    )
    monkeypatch.setattr(
        pipeline,
        "_load_fold_model",
        lambda *_: (
            ConstantModel(),
            tmp_path / "final_model.weights.h5",
            provenance,
        ),
    )
    held_out = cases[1]
    archive_path = tmp_path / "scores.npz"
    prediction = pipeline.predict(
        held_out.image,
        tmp_path / "prediction.npy",
        checkpoint="final",
        probabilities_path=archive_path,
        input_layout=layout["image"],
        spacing=source_spacing,
    )
    np.testing.assert_array_equal(np.load(prediction), ordered_target)
    with np.load(archive_path) as archive:
        assert "affine" not in archive
        assert archive["spatial_layout"].item() == layout["image"].replace("C", "")
        np.testing.assert_array_equal(archive["spacing"], source_spacing or spacing)
        np.testing.assert_allclose(
            archive["probabilities"][..., 1], 0.75 * ordered_target, atol=1e-6
        )

    result = pipeline.evaluate(save_probabilities=True)
    assert result["source_provenance"] == "verified"
    assert result["foreground_mean"]["Dice"] == 1.0
    (evaluated,) = result["metric_per_case"]
    np.testing.assert_array_equal(np.load(evaluated["prediction_file"]), ordered_target)
    assert evaluated["array_geometry"] == {
        "spatial_layout": layout["image"].replace("C", ""),
        "spacing": list(source_spacing or spacing),
    }
    merged_path, merged_scores = tmp_path / "merged.npy", tmp_path / "merged.npz"
    pipeline.ensemble_predictions(
        [archive_path, evaluated["probabilities_file"]],
        merged_path,
        probabilities_path=merged_scores,
    )
    np.testing.assert_array_equal(np.load(merged_path), ordered_target)
    with np.load(merged_scores) as merged:
        assert merged["spatial_layout"].item() == evaluated["array_geometry"]["spatial_layout"]
        np.testing.assert_array_equal(merged["spacing"], source_spacing or spacing)

    if file_format == "tiff":
        sidecar = Path(held_out.image).with_suffix(".json")
        sidecar.write_text(json.dumps({"spacing": [1, 3, 2]}), encoding="utf-8")
        with pytest.raises(ValueError, match="holdout.*spacing.*changed"):
            pipeline.evaluate(output_path=tmp_path / "drifted_eval")
        assert not (tmp_path / "drifted_eval").exists()
        pipeline.manifest_file.write_text(original_manifest, encoding="utf-8")
        sidecar.unlink()
        with pytest.raises(ValueError, match="TIFF prediction requires spacing"):
            pipeline.predict(held_out.image, tmp_path / "missing_spacing.npy", input_layout="DHW")
    else:
        data = json.loads(pipeline.manifest_file.read_text(encoding="utf-8"))
        data["cases"][1]["input_layout"]["label"] = "HWD"
        pipeline.manifest_file.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="holdout.*label_layout.*changed"):
            pipeline.evaluate(output_path=tmp_path / "drifted_eval")
        assert not (tmp_path / "drifted_eval").exists()
        with pytest.raises(ValueError, match="requires an explicit input_layout"):
            pipeline.predict(held_out.image, tmp_path / "missing_layout.npy")
