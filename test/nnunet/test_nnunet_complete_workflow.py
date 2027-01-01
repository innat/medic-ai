from pathlib import Path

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


@pytest.mark.integration
@pytest.mark.slow
def test_trained_folds_select_and_export_unlabeled_nifti(tmp_path, monkeypatch):
    pytest.importorskip("grain")
    run = tmp_path / "run"
    run.mkdir()
    shape = (16, 18, 16)
    affine = np.array([[0, -1, 0, 10], [1, 0, 0, -5], [0, 0, 1.25, 2], [0, 0, 0, 1]])
    task = TaskSpec(
        task_type="region_based",
        channel_names=["T1"],
        class_names={"background": 0, "outer": 1, "inner": 4},
        regions={"whole": [1, 4], "inner": [4]},
        regions_class_order=[1, 4],
    )
    rng = np.random.default_rng(7)
    cases = []
    for index in range(3):
        mask = np.zeros(shape, dtype=np.uint8)
        mask[3:12, 4:13, 3 + index : 12 + index] = 1
        mask[5:10, 6:11, 5 + index : 10 + index] = 4
        image_path = tmp_path / f"image_{index}.nii.gz"
        image = rng.uniform(0.5, 1.5, shape).astype(np.float32) + mask
        nib.save(nib.Nifti1Image(image, affine), image_path)
        if index == 2:
            # The deployment input has neither a label file nor a manifest entry.
            new_case = image_path
            continue
        label_path = tmp_path / f"label_{index}.nii.gz"
        nib.save(nib.Nifti1Image(mask, affine), label_path)
        cases.append(CaseRecord(f"case_{index:04d}", image_path, label_path))

    pipeline = nnUNetPipeline(run)
    DatasetManifest(task=task, cases=cases, name="CompleteWorkflow").to_json(pipeline.manifest_file)
    pipeline.analyze().raise_if_errors()
    plan = pipeline.plan()
    configs = ("2d", "3d_fullres")
    for name in configs:
        # Keep the integration test small without replacing training or prediction.
        config = plan.configurations[name]
        config.batch_size = 1
        config.base_filters = 2
        config.max_filters = 4
    plan.to_json(pipeline.plan_path)
    pipeline.preprocess(configurations=configs, num_workers=1)

    monkeypatch.setattr(pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", 1)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_VALIDATION_STEPS", 1)
    cv = CrossValidationConfig(n_folds=2)
    for config in configs:
        pipeline.set_configuration(config)
        pipeline.compile(jit_compile=False)
        for fold in range(2):
            history = pipeline.fit(fold=fold, cross_validation=cv, epochs=1, verbose=0)
            assert np.isfinite(history["loss"]).all()
            report = pipeline.evaluate(fold=fold, save_probabilities=True)
            assert len(report["metric_per_case"]) == 1
            case = report["metric_per_case"][0]
            assert case["case_id"] in {item.id for item in cases}
            assert Path(case["prediction_file"]).name == f"{case['case_id']}.nii.gz"
            assert report["source_provenance"] == "verified"

    # Reopen persisted validation artifacts and checkpoints, not the training model.
    pipeline = nnUNetPipeline(run)
    selection = pipeline.select_best_configuration(configs, ensembles=True)
    assert set(selection["configurations"]) == set(configs)
    assert "2d+3d_fullres" in selection["ensembles"]
    recipe = pipeline.fit_postprocessing()
    assert recipe["after"]["foreground_mean"]["Dice"] >= recipe["before"]["foreground_mean"]["Dice"]

    members = selection["selected_configurations"]
    archives = []
    for config in members:
        pipeline.set_configuration(config)
        prediction = run / f"{config}.nii.gz"
        probabilities = run / f"{config}.npz"
        pipeline.predict(
            new_case, prediction, folds="all", checkpoint="final", probabilities_path=probabilities
        )
        with np.load(probabilities) as saved:
            assert saved["folds"].tolist() == [0, 1]
            assert saved["channel_names"].tolist() == list(task.regions)
            assert saved["probabilities"].shape == (*shape, 2)
            assert np.isfinite(saved["probabilities"]).all()
        archives.append(probabilities)
    if len(archives) > 1:
        prediction = pipeline.ensemble_predictions(archives, run / "ensemble.nii.gz")
    cleaned = nib.load(pipeline.apply_postprocessing(prediction, run / "cleaned.nii.gz"))
    assert cleaned.shape == shape
    np.testing.assert_allclose(cleaned.affine, affine)
    assert set(np.unique(np.asanyarray(cleaned.dataobj))) <= {0, 1, 4}
