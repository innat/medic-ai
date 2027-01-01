import pytest

from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.utils.config import (
    DatasetFingerprint,
    NetworkConfig,
    TrainingConfig,
    nnUNetPlan,
)


@pytest.fixture
def cached_pipeline(tmp_path):
    pipeline = nnUNetPipeline(tmp_path)
    manifest = DatasetManifest(
        task=TaskSpec(
            task_type="binary", channel_names=["T1"], class_names={"background": 0, "tumor": 1}
        ),
        cases=[
            CaseRecord(id=name, image=f"{name}_image.nii.gz", label=f"{name}_label.nii.gz")
            for name in ("case_a", "case_b")
        ],
    )
    manifest.to_json(pipeline.manifest_file)
    DatasetFingerprint(modalities=manifest.channel_names).to_json(pipeline.fingerprint_path)
    plan = nnUNetPlan(plan_2d=NetworkConfig(spatial_dims=2, patch_size=[16, 16]))
    cache = pipeline.preprocessed_dir / "2d"
    cache.mkdir(parents=True)
    return pipeline, plan, cache


def test_split_excludes_cached_cases_removed_from_manifest(cached_pipeline):
    pipeline, plan, cache = cached_pipeline
    for name in ("case_a", "case_b", "stale_case"):
        (cache / f"{name}.npz").touch()

    case_files, splits, _, _ = pipeline._build_datasets(
        plan,
        TrainingConfig(),
        configuration="2d",
        cross_validation=CrossValidationConfig(n_folds=2),
    )

    assert [case.stem for case in case_files] == ["case_a", "case_b"]
    assert {case for split in splits for case in split["val"]} == {"case_a", "case_b"}


def test_split_reports_manifest_cases_missing_from_cache(cached_pipeline):
    pipeline, plan, cache = cached_pipeline
    for name in ("case_a", "stale_case"):
        (cache / f"{name}.npz").touch()

    with pytest.raises(FileNotFoundError, match="case_b"):
        pipeline._build_datasets(
            plan,
            TrainingConfig(),
            configuration="2d",
            cross_validation=CrossValidationConfig(n_folds=2),
        )


def test_split_rejects_cache_with_stale_axis_order(cached_pipeline):
    pipeline, plan, cache = cached_pipeline
    for name in ("case_a", "case_b"):
        (cache / f"{name}.npz").touch()
    plan.transpose_forward = [2, 0, 1]
    with pytest.raises(ValueError, match="different planned axis order"):
        pipeline._build_datasets(plan, TrainingConfig(), configuration="2d")


def test_spline_plan_requires_cache_resampling_provenance(cached_pipeline):
    pipeline, plan, cache = cached_pipeline
    for name in ("case_a", "case_b"):
        (cache / f"{name}.npz").touch()
    plan.image_resampling = "cubic_spline"
    with pytest.raises(ValueError, match="different resampling policy"):
        pipeline._build_datasets(plan, TrainingConfig(), configuration="2d")


def test_default_patch_stream_has_separate_training_and_validation_counts(
    cached_pipeline, monkeypatch
):
    pipeline, plan, cache = cached_pipeline
    files = [cache / f"{name}.npz" for name in ("case_a", "case_b")]
    for path in files:
        path.touch()
    monkeypatch.setattr(pipeline_module, "build_pygrain_dataset", lambda dataset, **kwargs: dataset)
    _, _, create_dataset, _ = pipeline._build_datasets(
        plan,
        TrainingConfig(),
        configuration="2d",
        cross_validation=CrossValidationConfig(n_folds=2),
    )

    assert len(create_dataset(files, augment=True)) == 250
    assert len(create_dataset(files, augment=False)) == 50
