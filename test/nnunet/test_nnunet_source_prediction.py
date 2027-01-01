from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.special import expit

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline
from medicai.trainers.nnunet.inference.predictor import (
    PreparedVolume,
    VolumePrediction,
    export_prediction,
)
from medicai.trainers.nnunet.utils.config import PreprocessedCaseProperties


def test_anisotropic_probability_export_preserves_planes_and_affine(tmp_path):
    affine = np.diag([1.0, 1.0, 4.0, 1.0])
    source = tmp_path / "thick.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 3, 2), dtype=np.float32), affine), source)
    volume = PreparedVolume(
        np.empty((4, 3, 2, 1)),
        (2, 3, 4),
        (slice(0, 2), slice(0, 3), slice(1, 3)),
        affine,
        source,
        transpose_backward=(0, 2, 1),
        export_coarse_axis=0,
    )
    probabilities = np.broadcast_to(
        np.array([0.05, 0.1, 0.7, 0.8], dtype=np.float32)[:, None, None, None], (4, 2, 3, 1)
    )
    task = TaskSpec("binary", ["CT"], {"background": 0, "lesion": 1})
    mask_path, score_path = tmp_path / "mask.nii.gz", tmp_path / "scores.npz"
    export_prediction(volume, VolumePrediction(probabilities, False), task, mask_path, score_path)

    result = nib.load(mask_path)
    np.testing.assert_array_equal(result.affine, affine)
    expected = np.zeros((4, 3, 2), dtype=np.float32)
    expected[1:3, :, 0] = 0.1
    expected[1:3, :, 1] = 0.8
    with np.load(score_path) as archive:
        np.testing.assert_array_equal(archive["probabilities"][..., 0], expected)
    np.testing.assert_array_equal(np.asarray(result.dataobj), expected > 0.5)


class _ConstantRegionModel:
    def __init__(self, expected_rank, scores=(0.8, 0.4, 0.9)):
        self.expected_rank = expected_rank
        self.scores = scores
        self.calls = 0

    def __call__(self, images, training=False):
        assert training is False
        assert images.ndim == self.expected_rank
        assert images.shape[-1] == 2
        images = np.asarray(images)
        np.testing.assert_allclose(images[..., 0], -images[..., 1], atol=1e-5)
        assert np.max(np.abs(images)) < 3.0  # Raw intensities are much larger.
        self.calls += 1
        final = np.broadcast_to(self.scores, (*images.shape[:-1], 3)).astype(np.float32)
        return {"final": final, "aux_0": np.zeros((1, 1))}


@pytest.fixture
def nifti_case(tmp_path):
    # Unequal dimensions, voxel spacing, a flipped axis, and an off-center crop.
    shape = (13, 17, 9)
    extent = (slice(2, 11), slice(4, 15), slice(1, 8))
    affine = np.array([[-4, 0, 0, 21], [0, 1.5, 0, -10], [0, 0, 3, 8], [0, 0, 0, 1]])
    crop = np.arange(9 * 11 * 7, dtype=np.float32).reshape(9, 11, 7) + 5
    first = np.zeros(shape, dtype=np.float32)
    second = first.copy()
    first[extent] = crop
    second[extent] = crop.max() + 5 - crop
    images = [tmp_path / name for name in ("t1.nii.gz", "t2.nii.gz")]
    for path, image in zip(images, [first, second], strict=True):
        nib.save(nib.Nifti1Image(image, affine), path)
    mask = np.zeros(shape, dtype=np.int16)
    mask[extent] = 4
    label = tmp_path / "seg.nii.gz"
    nib.save(nib.Nifti1Image(mask, affine), label)

    task = TaskSpec(
        task_type="region_based",
        channel_names=["T1", "T2"],
        class_names={"background": 0, "core": 1, "edema": 2, "enhancing": 4},
        regions={"whole": [1, 2, 4], "core": [1, 4], "enhancing": [4]},
        regions_class_order=[2, 1, 4],
    )
    manifest_path = tmp_path / "manifest.json"
    DatasetManifest(
        task=task, cases=[CaseRecord("case", images, label)], name="InferenceTest"
    ).to_json(manifest_path)
    pipeline = nnUNetPipeline(input_path=tmp_path)
    pipeline.analyze().raise_if_errors()
    plan = pipeline.plan()
    return pipeline, plan, images, affine, extent, mask


@pytest.mark.integration
@pytest.mark.parametrize("configuration", ["2d", "3d_fullres"])
def test_predict_multimodal_volume_restores_geometry(
    nifti_case, tmp_path, monkeypatch, configuration
):
    pipeline, plan, images, affine, extent, mask = nifti_case
    assert plan.transpose_forward == [2, 0, 1]
    network = plan.configurations[configuration]
    if configuration == "2d":
        network.patch_size = [8, 8]
        network.target_spacing = [1.0, 1.0]
    else:
        network.patch_size = [8, 8, 8]
        network.target_spacing = [1.5, 1.0, 1.0]
    plan.to_json(pipeline.plan_path)
    pipeline.set_configuration(configuration)
    model = _ConstantRegionModel(network.spatial_dims + 2)

    def load_fold_model(fold, checkpoint):
        assert (fold, checkpoint) == (1, "final")
        provenance = {"run_metadata": {"inference_mirror_axes": list(range(network.spatial_dims))}}
        return model, tmp_path / "final_model.weights.h5", provenance

    monkeypatch.setattr(pipeline, "_load_fold_model", load_fold_model)
    segmentation_path = tmp_path / "prediction.nii.gz"
    probabilities_path = tmp_path / "probabilities.npz"
    pipeline.predict(
        {"T2": images[1], "T1": images[0]},
        segmentation_path,
        folds=1,
        checkpoint="final",
        probabilities_path=probabilities_path,
        tta=["mirror"],
    )
    assert model.calls > 1
    result = nib.load(segmentation_path)
    assert result.shape == mask.shape
    assert result.get_data_dtype().kind in "ui"
    np.testing.assert_allclose(result.affine, affine)
    np.testing.assert_array_equal(np.asarray(result.dataobj), mask)
    with np.load(probabilities_path) as archive:
        assert archive["channel_names"].tolist() == ["whole", "core", "enhancing"]
        np.testing.assert_allclose(archive["affine"], affine)
        probabilities = archive["probabilities"]
    assert probabilities.shape == (*mask.shape, 3)
    expected = np.broadcast_to([0.8, 0.4, 0.9], probabilities[extent].shape)
    np.testing.assert_allclose(probabilities[extent], expected, atol=1e-5)
    assert not probabilities[mask == 0].any()


def test_predict_rejects_unregistered_modalities(nifti_case, tmp_path):
    pipeline, _, images, affine, _, mask = nifti_case
    shifted = affine.copy()
    shifted[0, 3] += 10
    nib.save(nib.Nifti1Image(np.ones(mask.shape, dtype=np.float32), shifted), images[1])
    with pytest.raises(ValueError, match="affine that does not match"):
        pipeline.predict(images, tmp_path / "prediction.nii.gz")


def test_2d_cache_uses_source_thick_axis_and_inverse_export_preserves_voxels(nifti_case, tmp_path):
    pipeline, plan, images, affine, extent, mask = nifti_case
    pipeline.preprocess(configurations="2d", num_workers=1)
    directory = pipeline.preprocessed_dir / "2d"
    props = PreprocessedCaseProperties.from_json(directory / "properties/case.json")
    assert props.transpose_forward == plan.transpose_forward == [2, 0, 1]
    assert props.shape_after_cropping == props.shape_after_resampling == [9, 7, 11]
    assert props.original_spacing == [3.0, 1.5, 4.0]
    with np.load(directory / "case.npz") as case:
        assert case["image"].shape == (9, 7, 11, 2)
        np.testing.assert_array_equal(case["label"], mask[extent].transpose(0, 2, 1))
        np.testing.assert_array_equal(case["spacing"], [4.0, 3.0, 1.5])

    reference = nib.load(images[0]).get_fdata()[extent].astype(np.float32)
    reference /= reference.max()
    planned = reference.transpose(0, 2, 1)
    probabilities = np.repeat(planned[..., None], 3, axis=-1)
    source_bbox = tuple(reversed(extent))
    volume = PreparedVolume(
        np.empty((0,)),
        mask.shape[::-1],
        source_bbox,
        affine,
        images[0],
        tuple(plan.transpose_backward),
    )
    output = tmp_path / "restored.npz"
    task = DatasetManifest.from_json(pipeline.manifest_file).task
    export_prediction(
        volume, VolumePrediction(probabilities, False), task, tmp_path / "out.nii.gz", output
    )
    with np.load(output) as archive:
        np.testing.assert_array_equal(archive["probabilities"][extent][..., 0], reference)


@pytest.mark.parametrize("configuration", ["2d", "3d_fullres"])
def test_ensemble_averages_window_probabilities_before_source_export(
    nifti_case, tmp_path, monkeypatch, configuration
):
    from medicai.trainers.nnunet import pipeline as pipeline_module
    from medicai.trainers.nnunet.inference.predictor import ensemble_contract
    from medicai.trainers.nnunet.utils.config import DatasetFingerprint

    pipeline, plan, images, affine, extent, mask = nifti_case
    pipeline.set_configuration(configuration)
    rank = plan.configurations[configuration].spatial_dims + 2
    models = {
        0: _ConstantRegionModel(rank, (0.65, 0.60, 0.25)),
        2: _ConstantRegionModel(rank, (0.60, 0.30, 0.65)),
    }
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    contract = ensemble_contract(manifest, plan, fingerprint, configuration)
    loaded = []
    prepared = []
    prepare_volume = pipeline_module.prepare_volume

    def prepare_once(*args, **kwargs):
        prepared.append(True)
        return prepare_volume(*args, **kwargs)

    def load_fold_model(fold, checkpoint):
        assert checkpoint == "final"
        loaded.append(fold)
        provenance = {"run_metadata": {"ensemble_contract": contract, "inference_mirror_axes": [1]}}
        return models[fold], tmp_path / f"fold_{fold}" / "final_model.weights.h5", provenance

    monkeypatch.setattr(pipeline, "_load_fold_model", load_fold_model)
    monkeypatch.setattr(pipeline_module, "prepare_volume", prepare_once)
    output = tmp_path / "ensemble.nii.gz"
    probabilities_path = tmp_path / "ensemble.npz"
    pipeline.predict(
        images,
        output,
        folds=[0, 2],
        checkpoint="final",
        probabilities_path=probabilities_path,
        tta=["mirror"],
    )
    assert loaded == [0, 2]
    assert prepared == [True]
    assert models[0].calls == models[2].calls and models[0].calls > 1
    expected = np.zeros_like(mask)
    expected[extent] = 2  # Neither single fold predicts this ID in the crop.
    segmentation = nib.load(output)
    np.testing.assert_array_equal(np.asarray(segmentation.dataobj), expected)
    np.testing.assert_allclose(segmentation.affine, affine)
    with np.load(probabilities_path) as archive:
        assert archive["folds"].tolist() == [0, 2]
        np.testing.assert_allclose(
            archive["probabilities"][extent],
            np.broadcast_to([0.625, 0.45, 0.45], (*expected[extent].shape, 3)),
            atol=1e-5,
        )

    contract["region_names"] = list(reversed(contract["region_names"]))
    incompatible = tmp_path / "incompatible.nii.gz"
    with pytest.raises(ValueError, match="ensemble contract"):
        pipeline.predict(images, incompatible, folds=[0, 2], checkpoint="final")
    assert not incompatible.exists()


def test_ensemble_merges_fold_logits_and_rejects_mixed_scores(nifti_case, tmp_path, monkeypatch):
    from medicai.trainers.nnunet.inference.predictor import ensemble_contract
    from medicai.trainers.nnunet.utils.config import DatasetFingerprint

    class ConstantLogits:
        def __init__(self, scores):
            self.scores = np.asarray(scores, dtype=np.float32)

        def predict_logits(self, images):
            return np.broadcast_to(self.scores, (*images.shape[:-1], 3))

    pipeline, plan, images, _, extent, mask = nifti_case
    pipeline.set_configuration("3d_fullres")
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    contract = ensemble_contract(manifest, plan, fingerprint, "3d_fullres")
    models = {0: ConstantLogits([4, 1, -5]), 2: ConstantLogits([-1, -2, 5])}

    def load_fold_model(fold, checkpoint):
        provenance = {"run_metadata": {"ensemble_contract": contract}}
        return models[fold], tmp_path / f"fold_{fold}.weights.h5", provenance

    monkeypatch.setattr(pipeline, "_load_fold_model", load_fold_model)
    output, scores = tmp_path / "logits.nii.gz", tmp_path / "logits.npz"
    pipeline.predict(images, output, folds=[0, 2], probabilities_path=scores)
    with np.load(scores, allow_pickle=False) as archive:
        assert archive["score_space"].item() == "logits"
        assert archive["window_policy"].item() == "nnunet"
        expected = np.broadcast_to(expit([1.5, -0.5, 0]), (*mask[extent].shape, 3))
        np.testing.assert_allclose(archive["probabilities"][extent], expected, atol=1e-6)
    expected_segmentation = np.zeros_like(mask)
    expected_segmentation[extent] = 2
    np.testing.assert_array_equal(np.asarray(nib.load(output).dataobj), expected_segmentation)

    models[2] = _ConstantRegionModel(5)
    mixed = tmp_path / "mixed.nii.gz"
    with pytest.raises(ValueError, match="mix logits and probability"):
        pipeline.predict(images, mixed, folds=[0, 2])
    assert not mixed.exists()


@pytest.mark.parametrize("folds", [[], [0, 0], [-1], [True], "0", 1.5])
def test_prediction_rejects_invalid_fold_selection(nifti_case, tmp_path, folds):
    pipeline, _, images, _, _, _ = nifti_case
    with pytest.raises(ValueError, match="fold"):
        pipeline.predict(images, tmp_path / "prediction.nii.gz", folds=folds)


def test_all_available_folds_only_discovers_requested_checkpoints(tmp_path):
    from medicai.trainers.nnunet.inference.predictor import resolve_predict_folds

    for name, weights in [
        ("fold_10", "final"),
        ("fold_2", "final"),
        ("fold_1", "best"),
        ("fold_all", "final"),
    ]:
        folder = tmp_path / name
        folder.mkdir()
        (folder / f"{weights}_model.weights.h5").touch()
    assert resolve_predict_folds("all", "final", tmp_path) == (2, 10)
    with pytest.raises(FileNotFoundError, match="No.*fold"):
        resolve_predict_folds("all", "latest", tmp_path)
    with pytest.raises(ValueError, match="named checkpoint"):
        resolve_predict_folds([2, 10], Path("custom.weights.h5"), tmp_path)


@pytest.mark.parametrize(
    "task_type, scores, labels, background",
    [
        ("binary", [0.8], {"background": 0, "tumor": 1}, [0.0]),
        ("multi_class", [0.1, 0.2, 0.7], {"background": 0, "edema": 1, "core": 2}, [1.0, 0.0, 0.0]),
    ],
)
def test_export_categorical_predictions_in_source_order(
    tmp_path, task_type, scores, labels, background
):
    task = TaskSpec(task_type=task_type, channel_names=["T1"], class_names=labels)
    reference = tmp_path / "reference.nii.gz"
    affine = np.eye(4)
    nib.save(nib.Nifti1Image(np.zeros((6, 5, 4), dtype=np.float32), affine), reference)
    probabilities = np.broadcast_to(scores, (2, 3, 4, len(scores))).astype(np.float32)
    bbox = (slice(1, 3), slice(2, 5), slice(1, 5))
    volume = PreparedVolume(np.empty((2, 3, 4, 1)), (4, 5, 6), bbox, affine, reference)
    output = tmp_path / "segmentation.nii.gz"
    archive_path = tmp_path / "probabilities.npz"
    export_prediction(volume, VolumePrediction(probabilities, False), task, output, archive_path)

    segmentation = np.asarray(nib.load(output).dataobj)
    expected = np.zeros((6, 5, 4), dtype=np.int32)
    expected[bbox[::-1]] = max(labels.values())
    np.testing.assert_array_equal(segmentation, expected)
    with np.load(archive_path) as archive:
        full = archive["probabilities"]
    np.testing.assert_allclose(full[0, 0, 0], background)
    np.testing.assert_allclose(full[1, 2, 1], scores)
