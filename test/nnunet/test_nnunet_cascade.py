import json

import nibabel as nib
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
from medicai.trainers.nnunet.inference.predictor import ensemble_contract
from medicai.trainers.nnunet.planning import planners
from medicai.trainers.nnunet.sampling.dataset import nnUNetDataset
from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.utils.config import (
    DatasetFingerprint,
    NetworkConfig,
    PreprocessedCaseProperties,
    TrainingConfig,
    nnUNetPlan,
)


@pytest.fixture
def cascade_source(tmp_path, monkeypatch):
    task = TaskSpec(
        "region_based",
        ["T1"],
        {"background": 0, "outer": 1, "core": 4},
        regions={"whole": [1, 4], "core": [4]},
        regions_class_order=[1, 4],
    )
    cases = [CaseRecord(name, f"{name}.nii", f"{name}_seg.nii") for name in ("a", "b")]
    manifest = DatasetManifest(task=task, cases=cases, name="CascadeTest")
    pipeline = nnUNetPipeline(tmp_path)
    manifest.to_json(pipeline.manifest_file)
    fingerprint = DatasetFingerprint(dataset_name=manifest.name, modalities=["T1"])
    fingerprint.to_json(pipeline.fingerprint_path)
    plan = nnUNetPlan(
        dataset_name=manifest.name,
        network_type="3d_cascade",
        use_cascade=True,
        transpose_forward=[2, 0, 1],
        plan_3d_lowres=NetworkConfig(n_classes=2, patch_size=[4] * 3, target_spacing=[2.0] * 3),
        plan_3d_fullres=NetworkConfig(n_classes=2, patch_size=[4] * 3, target_spacing=[1.0] * 3),
    )
    plan.to_json(pipeline.plan_path)
    full_shape = (4, 6, 8)
    checkpoints = []
    for fold, case in enumerate(cases):
        for configuration, shape in (("3d_lowres", (2, 3, 4)), ("3d_fullres", full_shape)):
            directory = pipeline.preprocessed_dir / configuration
            directory.mkdir(parents=True, exist_ok=True)
            image = np.full((*shape, 1), fold + 1, dtype=np.float32)
            # Ground truth is intentionally not the low-resolution prediction.
            np.savez_compressed(directory / f"{case.id}.npz", image=image, label=np.zeros(shape))
            PreprocessedCaseProperties(
                case_id=case.id,
                original_spacing=[1.0] * 3,
                target_spacing=plan.configurations[configuration].target_spacing,
                original_shape=[9, 11, 7],
                shape_after_resampling=list(shape),
                shape_after_cropping=list(full_shape),
                bbox=[[1, 7], [2, 10], [3, 7]],
                modalities=["T1"],
                normalization_schemes=["z_score"],
                image_files=[case.image],
                source_hashes={case.image: case.id},
                cache_signature=f"{configuration}_{case.id}",
                transpose_forward=plan.transpose_forward,
            ).to_json(directory / "properties" / f"{case.id}.json")

        directory = pipeline._configuration_directory(plan, "3d_lowres") / f"fold_{fold}"
        directory.mkdir(parents=True)
        path = directory / "final_model.weights.h5"
        path.write_bytes(bytes([fold]))
        checkpoints.append(path)
        provenance = {
            "run_metadata": {
                "n_folds": 2,
                "fold_train_cases": [cases[1 - fold].id],
                "fold_validation_cases": [case.id],
                "ensemble_contract": ensemble_contract(manifest, plan, fingerprint, "3d_lowres"),
            },
        }
        (directory / "training_run.json").write_text(json.dumps(provenance), encoding="utf-8")

    calls = []

    def load_fold(source, fold, checkpoint):
        assert source.configuration == "3d_lowres" and checkpoint == "final"
        calls.append(fold)

        class Model:
            def __call__(self, image, training=False):
                assert not training
                assert np.all(image[image != 0] == fold + 1)
                probs = [0.9, 0.8] if fold == 0 else [0.9, 0.2]
                return {"final": np.broadcast_to(probs, (*image.shape[:-1], 2)).astype(np.float32)}

        path = checkpoints[fold]
        provenance = json.loads(path.with_name("training_run.json").read_text(encoding="utf-8"))
        return Model(), path, provenance

    monkeypatch.setattr(nnUNetPipeline, "_load_fold_model", load_fold)
    return pipeline, plan, checkpoints, calls


def test_cascade_prepares_each_case_only_with_its_held_out_fold(cascade_source):
    pipeline, plan, _, calls = cascade_source
    pipeline.set_configuration("3d_fullres")
    report = pipeline.prepare_cascade()

    assert pipeline.configuration == "3d_fullres"
    assert calls == [0, 1]
    assert report["foreground_labels"] == [1, 4]
    assert report["score_space"] == "probabilities"
    assert report["window_policy"] == "nnunet"
    assert report["tta"] == ["mirror"]
    assert {key: value["fold"] for key, value in report["cases"].items()} == {"a": 0, "b": 1}
    for case, label in (("a", 4), ("b", 1)):
        with np.load(report["cases"][case]["path"], allow_pickle=False) as archive:
            segmentation = archive["segmentation"]
            assert segmentation.shape == (4, 6, 8)
            assert segmentation.dtype == np.int32
            np.testing.assert_array_equal(segmentation, label)

    plan.plan_3d_cascade_fullres = NetworkConfig(
        n_classes=2, patch_size=[4] * 3, target_spacing=[1.0] * 3, cascade_labels=[1, 4]
    )
    _, current_dependency = pipeline._read_cascade_inputs(plan)
    assert current_dependency["window_policy"] == "nnunet"
    assert current_dependency["tta"] == ["mirror"]
    index = pipeline.preprocessed_dir / "3d_cascade_fullres" / "previous_stage" / "manifest.json"
    prior_report = json.loads(index.read_text(encoding="utf-8"))
    del prior_report["window_policy"]
    index.write_text(json.dumps(prior_report), encoding="utf-8")
    _, legacy_dependency = pipeline._read_cascade_inputs(plan)
    assert legacy_dependency == {
        key: value for key, value in current_dependency.items() if key != "window_policy"
    }


@pytest.mark.parametrize("problem", ["missing-fold", "leakage", "different-grid"])
def test_cascade_rejects_invalid_handoff_before_loading_models(cascade_source, problem):
    pipeline, _, checkpoints, calls = cascade_source
    if problem == "missing-fold":
        checkpoints[1].unlink()
    elif problem == "leakage":
        path = checkpoints[0].with_name("training_run.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        data["run_metadata"]["fold_train_cases"].append("a")
        path.write_text(json.dumps(data), encoding="utf-8")
    else:
        path = pipeline.preprocessed_dir / "3d_fullres" / "properties" / "a.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["bbox"][0][0] = 0
        path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match={
            "missing-fold": "complete set",
            "leakage": "both train and validation",
            "different-grid": "aligned.*bbox",
        }[problem],
    ):
        pipeline.prepare_cascade()
    assert not calls


@pytest.mark.integration
def test_cascade_trains_evaluates_and_predicts_from_saved_models(tmp_path, monkeypatch):
    pytest.importorskip("grain")
    # Fit the normal coverage rule with tiny patches rather than forcing a cascade.
    monkeypatch.setattr(planners, "MAX_VOXELS_3D", 8**3)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", 2)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_VALIDATION_STEPS", 1)
    task = TaskSpec("binary", ["T1"], {"background": 0, "lesion": 1})
    rng = np.random.default_rng(8)
    cases = []
    affine = np.eye(4)
    affine[:3, -1] = [3.0, -5.0, 4.0]
    for name in ("a", "b"):
        image = rng.uniform(0.5, 1.5, (16, 16, 16)).astype(np.float32)
        label = np.zeros(image.shape, dtype=np.int16)
        label[4:12, 3:11, 2:10] = 1
        image_path = tmp_path / f"{name}.nii.gz"
        label_path = tmp_path / f"{name}_seg.nii.gz"
        nib.save(nib.Nifti1Image(image + label, affine), image_path)
        nib.save(nib.Nifti1Image(label, affine), label_path)
        cases.append(CaseRecord(name, image_path, label_path))

    pipeline = nnUNetPipeline(tmp_path)
    DatasetManifest(task=task, cases=cases, name="CascadeSmoke").to_json(pipeline.manifest_file)
    pipeline.analyze().raise_if_errors()
    plan = pipeline.plan()
    assert plan.use_cascade
    assert plan.selected_configuration == "3d_fullres"
    assert plan.plan_3d_cascade_fullres.patch_size == plan.plan_3d_fullres.patch_size
    assert plan.plan_3d_lowres.target_spacing[0] > plan.plan_3d_fullres.target_spacing[0]
    for configuration in ("3d_lowres", "3d_cascade_fullres"):
        network = plan.get_configuration(configuration)
        network.base_filters = 4
        network.max_filters = 8
    plan.to_json(pipeline.plan_path)
    preprocessed = pipeline.preprocess(
        configurations=["3d_cascade_fullres", "3d_lowres"], num_workers=1
    )
    assert set(preprocessed["configurations"]) == {"3d_fullres", "3d_lowres"}
    pipeline.set_configuration("3d_lowres")
    pipeline.compile(jit_compile=False)

    cv = CrossValidationConfig(
        splits=[{"train": ["b"], "val": ["a"]}, {"train": ["a"], "val": ["b"]}]
    )
    for fold in range(2):
        result = pipeline.fit(cross_validation=cv, fold=fold, epochs=1, verbose=0)
        assert len(result["val_loss"]) == 1

    reopened = nnUNetPipeline(tmp_path)
    report = reopened.prepare_cascade(checkpoint="best")
    assert report["score_space"] == "logits"
    assert report["window_policy"] == "nnunet"
    assert {key: value["fold"] for key, value in report["cases"].items()} == {"a": 0, "b": 1}
    for record in report["cases"].values():
        with np.load(record["path"], allow_pickle=False) as archive:
            segmentation = archive["segmentation"]
            assert segmentation.shape == (16, 16, 16)
            assert set(np.unique(segmentation)) <= {0, 1}

    reopened.set_configuration("3d_cascade_fullres")
    reopened.compile(jit_compile=False)
    patches, _ = next(iter(reopened.dataset(split="validation")))
    assert patches.shape[-1] == 2 and set(np.unique(patches[..., 1])) <= {0, 1}
    swapped = CrossValidationConfig(splits=list(reversed(cv.splits)))
    with pytest.raises(ValueError, match="recorded low-resolution folds"):
        reopened.dataset(cross_validation=swapped)
    history = reopened.fit(fold=0, epochs=1, verbose=0)
    assert np.isfinite(history["val_loss"]).all()
    evaluated = reopened.evaluate(fold=0, save_probabilities=True)
    assert evaluated["window_policy"] == "nnunet"
    assert [case["case_id"] for case in evaluated["metric_per_case"]] == ["a"]
    output = nib.load(evaluated["metric_per_case"][0]["prediction_file"])
    assert output.shape == (16, 16, 16)
    np.testing.assert_array_equal(output.affine, affine)

    refit_history = reopened.fit(fold="all", epochs=1, verbose=0)
    assert np.isfinite(refit_history["loss"]).all()
    assert not any(key.startswith("val_") for key in refit_history)

    np.savez_compressed(report["cases"]["a"]["path"], segmentation=np.zeros((16, 16, 16)))
    with pytest.raises(ValueError, match="Stale cascade inputs for a"):
        reopened.dataset()

    reopened.preprocessed_dir.rename(tmp_path / "saved_cache")
    new_case = tmp_path / "unseen.nii.gz"
    nib.save(nib.Nifti1Image(image * 2, affine), new_case)
    prediction = nib.load(reopened.predict(new_case, tmp_path / "unseen_seg.nii.gz"))
    assert prediction.shape == (16, 16, 16)
    np.testing.assert_array_equal(prediction.affine, affine)
    assert set(np.unique(np.asanyarray(prediction.dataobj))) <= {0, 1}
    refit = nib.load(reopened.predict(new_case, tmp_path / "refit_seg.nii.gz", folds="refit"))
    assert refit.shape == prediction.shape
    np.testing.assert_array_equal(refit.affine, affine)


@pytest.mark.parametrize("masked", [False, True])
def test_cascade_masks_share_spatial_augmentation_and_keep_separate_channels(tmp_path, masked):
    path = tmp_path / "case.npz"
    prior_path = tmp_path / "prior.npz"
    image = np.arange(64, dtype=np.float32).reshape(4, 4, 4, 1)
    prior = np.zeros((4, 4, 4), dtype=np.int32)
    prior[0, 0, 0] = 1
    prior[2, 1, 3] = 4
    target = (prior > 0)[..., None].astype(np.float32)
    mask = np.zeros(prior.shape, dtype=bool)
    mask[..., 0] = True
    payload = {"normalization_mask": mask} if masked else {}
    np.savez(path, image=image, label=prior, **payload)
    np.savez(prior_path, segmentation=prior)
    config = AugmentationConfig(
        prob_rotation=0,
        prob_scale=0,
        prob_mirror=1,
        prob_cascade_morphology=0,
        prob_cascade_component_removal=0,
        mirror_axes=(2,),
        intensity_augmentation=masked,
        prob_noise=0,
        prob_blur=0,
        prob_brightness=0,
        prob_contrast=0,
        prob_low_resolution=0,
        prob_inverted_gamma=0,
        prob_gamma=0,
    )
    dataset = nnUNetDataset(
        [path],
        1,
        (4, 4, 4),
        AugmentationPipeline(
            config,
            patch_size=(4, 4, 4),
            cascade=True,
            normalization_mask_channels=(0,) if masked else (),
            label_ids=(0, 1, 4),
            previous_stage_ids=(0, 1, 4),
        ),
        TrainingConfig(deep_supervision=False),
        NetworkConfig(cascade_labels=[1, 4]),
        task_type="region_based",
        previous_stage={"case": prior_path},
        regions=((1, 4),),
    )
    x, y = dataset[0]
    expected_image = np.where(mask[..., None], image, 0.0) if masked else image
    np.testing.assert_array_equal(x[0, ..., :1], np.flip(expected_image, axis=2))
    np.testing.assert_array_equal(x[0, ..., 1:], np.flip(prior, axis=2)[..., None] == [1, 4])
    np.testing.assert_array_equal(y[0], np.flip(target, axis=2))
