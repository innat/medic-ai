import json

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
from medicai.trainers.nnunet.inference import _ensemble_contract
from medicai.trainers.nnunet.planning import planners
from medicai.trainers.nnunet.utils.config import (
    DatasetFingerprint,
    NetworkConfig,
    PreprocessedCaseProperties,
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
                "ensemble_contract": _ensemble_contract(manifest, plan, fingerprint, "3d_lowres"),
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
    pipeline, _, _, calls = cascade_source
    pipeline.set_configuration("3d_fullres")
    report = pipeline.prepare_cascade()

    assert pipeline.configuration == "3d_fullres"
    assert calls == [0, 1]
    assert report["foreground_labels"] == [1, 4]
    assert {key: value["fold"] for key, value in report["cases"].items()} == {"a": 0, "b": 1}
    for case, label in (("a", 4), ("b", 1)):
        with np.load(report["cases"][case]["path"], allow_pickle=False) as archive:
            segmentation = archive["segmentation"]
            assert segmentation.shape == (4, 6, 8)
            assert segmentation.dtype == np.int32
            np.testing.assert_array_equal(segmentation, label)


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
def test_cascade_handoff_from_trained_low_resolution_folds(tmp_path, monkeypatch):
    pytest.importorskip("grain")
    monkeypatch.setattr(planners, "CASCADE_VOLUME_THRESHOLD", 0)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", 2)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_VALIDATION_STEPS", 1)
    task = TaskSpec("binary", ["T1"], {"background": 0, "lesion": 1})
    rng = np.random.default_rng(8)
    cases = []
    for name in ("a", "b"):
        image = rng.uniform(0.5, 1.5, (16, 16, 16)).astype(np.float32)
        label = np.zeros(image.shape, dtype=np.int16)
        label[4:12, 3:11, 2:10] = 1
        image_path = tmp_path / f"{name}.npy"
        label_path = tmp_path / f"{name}_seg.npy"
        np.save(image_path, image + label)
        np.save(label_path, label)
        cases.append(CaseRecord(name, image_path, label_path, "DHW", (1.0, 1.0, 1.0)))

    pipeline = nnUNetPipeline(tmp_path)
    DatasetManifest(task=task, cases=cases, name="CascadeSmoke").to_json(pipeline.manifest_file)
    pipeline.analyze().raise_if_errors()
    plan = pipeline.plan()
    plan.plan_3d_lowres.base_filters = 4
    plan.plan_3d_lowres.max_filters = 8
    plan.to_json(pipeline.plan_path)
    pipeline.preprocess(configurations=["3d_fullres", "3d_lowres"], num_workers=1)
    pipeline.set_configuration("3d_lowres")
    pipeline.compile(jit_compile=False)

    cv = CrossValidationConfig(
        splits=[{"train": ["b"], "val": ["a"]}, {"train": ["a"], "val": ["b"]}]
    )
    for fold in range(2):
        result = pipeline.train(cross_validation=cv, fold=fold, epochs=1, verbose=0)
        assert len(result["val_loss"]) == 1

    reopened = nnUNetPipeline(tmp_path)
    report = reopened.prepare_cascade()
    assert {key: value["fold"] for key, value in report["cases"].items()} == {"a": 0, "b": 1}
    for record in report["cases"].values():
        with np.load(record["path"], allow_pickle=False) as archive:
            segmentation = archive["segmentation"]
            assert segmentation.shape == (16, 16, 16)
            assert set(np.unique(segmentation)) <= {0, 1}
