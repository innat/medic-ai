import os

import numpy as np
import pytest

from medicai.trainers.nnunet import AnalysisReport, nnUNetPipeline
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.metadata import fingerprint as fingerprint_module
from medicai.trainers.nnunet.metadata.manifest import CaseRecord, DatasetManifest, TaskSpec
from medicai.trainers.nnunet.utils.config import DatasetFingerprint, PreprocessedCaseProperties


def _write_dataset(root, label_values):
    image_path = root / "case_001.npy"
    label_path = root / "case_001_label.npy"
    np.save(image_path, np.arange(8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8))
    np.save(label_path, np.asarray(label_values, dtype=np.int16).reshape(8, 8, 8))

    manifest = DatasetManifest(
        task=TaskSpec(
            ["CT"],
            {"background": 0, "foreground": 1},
        ),
        cases=[
            CaseRecord(
                id="case_001",
                image=str(image_path),
                label=str(label_path),
                input_layout="DHW",
                spacing=(1.0, 1.0, 1.0),
            )
        ],
    )
    manifest.to_json(root / "manifest.json")
    return nnUNetPipeline(input_path=root)


def test_analyze_returns_fingerprint_without_writing_pipeline_artifacts(tmp_path):
    labels = np.zeros(8 * 8 * 8, dtype=np.int16)
    labels[100:140] = 1
    pipeline = _write_dataset(tmp_path, labels)

    report = pipeline.analyze()

    assert isinstance(report, AnalysisReport)
    assert report.is_valid
    assert not report.errors
    assert report.fingerprint.n_cases == 1
    assert not pipeline.fingerprint_path.exists()
    assert not pipeline.plan_path.exists()

    files_before = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    repeated = pipeline.analyze()

    assert repeated.to_dict() == report.to_dict()
    files_after = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    assert files_after == files_before


@pytest.mark.unit
def test_fingerprint_persists_manifest_derived_metadata(tmp_path):
    pipeline = _write_dataset(tmp_path, np.zeros(8 * 8 * 8, dtype=np.int16))

    with pytest.raises(TypeError, match="modalities"):
        pipeline.fingerprint(modalities=["MR"])

    computed = pipeline.fingerprint()
    assert computed.modalities == ["CT"]
    assert DatasetFingerprint.from_json(pipeline.fingerprint_path).to_dict() == computed.to_dict()


def test_fingerprint_counts_sparse_classes_by_raw_id_not_mapping_order(tmp_path):
    labels = np.zeros(8 * 8 * 8, dtype=np.int16)
    labels[64:128] = 1
    labels[128:256] = 4
    pipeline = _write_dataset(tmp_path, labels)
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    manifest.task = TaskSpec(
        channel_names=["CT"],
        class_names={"enhancing": 4, "background": 0, "core": 1},
        regions={"whole_tumor": [1, 4], "enhancing": [4]},
        regions_class_order=[1, 4],
    )
    manifest.to_json(pipeline.manifest_file)

    fingerprint = pipeline.fingerprint()

    assert fingerprint.class_stats == {"background": 0.625, "core": 0.125, "enhancing": 0.25}
    assert fingerprint.class_names == ["background", "core", "enhancing"]


@pytest.mark.unit
def test_plan_reuses_read_only_analysis_and_reopened_fingerprint(tmp_path, monkeypatch):
    labels = np.zeros(8 * 8 * 8, dtype=np.int16)
    labels[100:140] = 1
    pipeline = _write_dataset(tmp_path, labels)
    report = pipeline.analyze()
    report.raise_if_errors()
    report.fingerprint.n_cases = 99  # Caller edits must not change the validated snapshot.

    def unexpected_scan(*args, **kwargs):
        pytest.fail("An unchanged validated fingerprint should not recompute dataset statistics.")

    monkeypatch.setattr(pipeline_module, "fingerprint_dataset", unexpected_scan)
    pipeline.plan()
    assert DatasetFingerprint.from_json(pipeline.fingerprint_path).n_cases == 1
    saved = pipeline.fingerprint_path.read_bytes()
    nnUNetPipeline(tmp_path).plan()
    assert pipeline.fingerprint_path.read_bytes() == saved


@pytest.mark.unit
def test_plan_refreshes_fingerprint_when_manifest_spacing_changes(tmp_path):
    pipeline = _write_dataset(tmp_path, np.zeros(8 * 8 * 8, dtype=np.int16))
    pipeline.plan()
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    manifest.cases[0].spacing = (4.0, 1.0, 1.0)
    manifest.to_json(pipeline.manifest_file)

    pipeline.plan()

    saved = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    assert saved.median_spacing == [4.0, 1.0, 1.0]


@pytest.mark.unit
def test_plan_refreshes_fingerprint_when_image_contents_change(tmp_path):
    labels = np.zeros(8 * 8 * 8, dtype=np.int16)
    labels[100:140] = 1
    pipeline = _write_dataset(tmp_path, labels)
    pipeline.plan()
    before = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    image_path = tmp_path / "case_001.npy"
    old_stat = image_path.stat()
    np.save(image_path, np.load(image_path) + 1000)
    os.utime(image_path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    assert image_path.stat().st_size == old_stat.st_size
    assert image_path.stat().st_mtime_ns == old_stat.st_mtime_ns

    nnUNetPipeline(tmp_path).plan()

    after = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    assert after.intensity_stats["CT"]["mean"] == pytest.approx(
        before.intensity_stats["CT"]["mean"] + 1000
    )


@pytest.mark.unit
@pytest.mark.parametrize("remove_label", [False, True], ids=["invalid-label", "missing-label"])
def test_plan_revalidates_changed_label_before_overwriting_artifacts(tmp_path, remove_label):
    pipeline = _write_dataset(tmp_path, np.zeros(8 * 8 * 8, dtype=np.int16))
    pipeline.plan()
    saved = (pipeline.fingerprint_path.read_bytes(), pipeline.plan_path.read_bytes())
    label_path = tmp_path / "case_001_label.npy"
    if remove_label:
        label_path.unlink()
        error = "missing label file"
    else:
        np.save(label_path, np.full((8, 8, 8), 3, dtype=np.int16))
        error = "undeclared label ID"

    with pytest.raises(ValueError, match=error):
        pipeline.plan()

    assert (pipeline.fingerprint_path.read_bytes(), pipeline.plan_path.read_bytes()) == saved


@pytest.mark.unit
def test_plan_revalidates_fingerprint_without_source_provenance(tmp_path):
    pipeline = _write_dataset(tmp_path, np.zeros(8 * 8 * 8, dtype=np.int16))
    DatasetFingerprint(n_cases=99).to_json(pipeline.fingerprint_path)

    pipeline.plan()

    assert DatasetFingerprint.from_json(pipeline.fingerprint_path).n_cases == 1


def test_plan_revalidates_a_fingerprint_with_an_obsolete_task_type(tmp_path):
    pipeline = _write_dataset(tmp_path, np.zeros(8 * 8 * 8, dtype=np.int16))
    pipeline.plan()
    fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    fingerprint.task_type = "multi-class"
    fingerprint.to_json(pipeline.fingerprint_path)

    plan = nnUNetPipeline(tmp_path).plan()

    assert plan.task_type == "multi_class"
    fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    assert fingerprint.task_type == "multi_class"
    assert fingerprint.output_channels == 2
    assert all(
        config.n_classes == 2 and config.output_activation == "softmax"
        for config in plan.configurations.values()
    )


def _modalities_dataset(root, mri, ct, label, modalities=("T1", "CT")):
    paths = [root / f"{key}.npy" for key in ("mri", "ct", "label")]
    for path, value in zip(paths, (mri, ct, label), strict=True):
        np.save(path, value)
    task = TaskSpec(list(modalities), {"background": 0, "foreground": 1})
    case = CaseRecord("case_001", paths[:2], paths[2], "DHW", (1.0, 1.0, 1.0))
    pipeline = nnUNetPipeline(root)
    DatasetManifest(task, [case]).to_json(pipeline.manifest_file)
    return pipeline


@pytest.mark.unit
def test_3d_fingerprint_uses_the_same_all_modality_crop_as_preprocessing(tmp_path):
    mri = np.zeros((8, 8, 8), dtype=np.float32)
    ct = np.zeros_like(mri)
    label = np.zeros(mri.shape, dtype=np.int16)
    mri[1:5, 1:5, 1:5] = 2
    ct[3:7, 3:7, 3:7] = 9
    label[6, 6, 6] = 1
    pipeline = _modalities_dataset(tmp_path, mri, ct, label)

    report = pipeline.analyze()
    report.raise_if_errors()
    pipeline.plan()
    pipeline.preprocess(configurations="3d_fullres", num_workers=1)
    properties = PreprocessedCaseProperties.from_json(
        pipeline.preprocessed_dir / "3d_fullres" / "properties" / "case_001.json"
    )

    assert report.fingerprint.sizes == [properties.shape_after_cropping] == [[6, 6, 6]]
    assert report.fingerprint.intensity_stats["CT"]["mean"] == 9
    assert report.fingerprint.intensity_stats["CT"]["std"] == 0
    assert report.fingerprint.use_mask_for_norm == {"T1": True, "CT": False}


@pytest.mark.unit
@pytest.mark.parametrize(("extent", "masked"), [(4, True), (6, False)])
def test_masked_normalization_uses_upstream_retained_fraction_cutoff(tmp_path, extent, masked):
    image = np.zeros((8, 8, 8), dtype=np.float32)
    image[:extent] = 1
    pipeline = _modalities_dataset(tmp_path, image, image, np.zeros(image.shape, dtype=np.int16))

    report = pipeline.analyze()
    report.raise_if_errors()

    assert report.fingerprint.use_mask_for_norm == {"T1": masked, "CT": False}


@pytest.mark.unit
def test_only_exact_ct_channel_name_selects_ct_normalization(tmp_path):
    image = np.zeros((8, 8, 8), dtype=np.float32)
    image[:4] = 1
    label = np.zeros(image.shape, dtype=np.int16)
    label[1, 1, 1] = 1
    pipeline = _modalities_dataset(tmp_path, image, image, label, modalities=("OCT", "cT"))

    assert pipeline.analyze().fingerprint.use_mask_for_norm == {"OCT": True, "cT": False}
    assert pipeline.plan().normalization_schemes == ["z_score", "ct"]


@pytest.mark.unit
def test_ct_fingerprint_draws_equal_seeded_samples_from_all_positive_ids(tmp_path):
    cases = []
    reference = []
    for index, values in enumerate(([10, 20], list(range(100, 148)), [])):
        mri = np.ones((4, 4, 4), dtype=np.float32)
        ct = np.full(mri.shape, -800.0, dtype=np.float32)
        label = np.zeros(mri.shape, dtype=np.int16)
        label.flat[: len(values)] = 1
        ct.flat[: len(values)] = values
        label.flat[-1] = 2  # Ignore for training, but include in CT calibration.
        ct.flat[-1] = 2000
        paths = [tmp_path / f"case_{index}_{key}.npy" for key in ("mri", "ct", "label")]
        for path, data in zip(paths, (mri, ct, label), strict=True):
            np.save(path, data)
        cases.append(CaseRecord(f"case_{index}", paths[:2], paths[2], "DHW"))
        rng = np.random.RandomState(1234)
        rng.choice(mri[label > 0], 10_000, replace=True)  # Upstream draws in channel order.
        reference.append(rng.choice(ct[label > 0], 10_000, replace=True))

    pipeline = nnUNetPipeline(tmp_path)
    task = TaskSpec(["T1", "CT"], {"background": 0, "foreground": 1}, ignore_class_ids=[2])
    DatasetManifest(task, cases).to_json(pipeline.manifest_file)
    report = pipeline.analyze()
    report.raise_if_errors()

    pooled = np.concatenate(reference)
    stats = report.fingerprint.intensity_stats["CT"]
    assert stats["mean"] == pooled.mean()
    assert stats["std"] == pooled.std()
    assert stats["min"] == pooled.min()
    assert stats["max"] == pooled.max()
    assert [stats["percentile_00_5"], stats["percentile_99_5"]] == list(
        np.percentile(pooled, [0.5, 99.5])
    )


@pytest.mark.unit
def test_ct_fingerprint_falls_back_to_crop_when_the_dataset_has_no_foreground(tmp_path):
    pipeline = _write_dataset(tmp_path, np.zeros(8 * 8 * 8, dtype=np.int16))

    report = pipeline.analyze()
    report.raise_if_errors()

    stats = report.fingerprint.intensity_stats["CT"]
    assert stats["mean"] == 255.5
    assert (stats["min"], stats["max"]) == (0, 511)


@pytest.mark.unit
def test_ct_sampling_upgrade_keeps_old_artifacts_until_replanning(tmp_path, monkeypatch):
    labels = np.zeros(8 * 8 * 8, dtype=np.int16)
    labels[100:140] = 1
    pipeline = _write_dataset(tmp_path, labels)
    with monkeypatch.context() as old:
        old.setattr(fingerprint_module, "_FINGERPRINT_SOURCE_VERSION", 3)
        pipeline.plan()
    fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    fingerprint.intensity_stats["CT"]["mean"] = -500.0
    fingerprint.to_json(pipeline.fingerprint_path)
    pipeline.preprocess(configurations="3d_fullres", num_workers=1)
    saved = (pipeline.plan_path.read_bytes(), pipeline.fingerprint_path.read_bytes())

    reopened = nnUNetPipeline(tmp_path)
    assert reopened.analyze().fingerprint.intensity_stats["CT"]["mean"] > 0
    cache = reopened.preprocess(configurations="3d_fullres", num_workers=1)["configurations"]
    assert cache["3d_fullres"]["skipped_cases"] == ["case_001"]
    assert (pipeline.plan_path.read_bytes(), pipeline.fingerprint_path.read_bytes()) == saved

    reopened.plan()
    assert DatasetFingerprint.from_json(reopened.fingerprint_path).intensity_stats["CT"]["mean"] > 0
    cache = reopened.preprocess(configurations="3d_fullres", num_workers=1)["configurations"]
    assert cache["3d_fullres"]["processed_cases"] == ["case_001"]


@pytest.mark.unit
def test_replanning_replaces_old_mask_policy_and_refreshes_cache(tmp_path, monkeypatch):
    image = np.zeros((8, 8, 8), dtype=np.float32)
    image[:4] = 1
    pipeline = _modalities_dataset(tmp_path, image, image, np.zeros(image.shape, dtype=np.int16))
    with monkeypatch.context() as old:
        old.setattr(fingerprint_module, "_FINGERPRINT_SOURCE_VERSION", 1)
        pipeline.plan()
    fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    fingerprint.use_mask_for_norm = {"T1": False, "CT": False}
    fingerprint.to_json(pipeline.fingerprint_path)
    pipeline.preprocess(configurations="3d_fullres", num_workers=1)

    reopened = nnUNetPipeline(tmp_path)
    reopened.plan()
    summary = reopened.preprocess(configurations="3d_fullres", num_workers=1)

    assert summary["configurations"]["3d_fullres"]["processed_cases"] == ["case_001"]
    with np.load(reopened.preprocessed_dir / "3d_fullres" / "case_001.npz") as cache:
        assert "normalization_mask" in cache.files


def test_analyze_reports_undeclared_label_ids(tmp_path):
    labels = np.zeros(8 * 8 * 8, dtype=np.int16)
    labels[0] = 3
    pipeline = _write_dataset(tmp_path, labels)

    report = pipeline.analyze()

    assert report.fingerprint is None
    assert not report.is_valid
    assert any("undeclared label ID(s) [3]" in error for error in report.errors)


def test_analyze_reports_missing_image_files(tmp_path):
    pipeline = _write_dataset(tmp_path, np.zeros(8 * 8 * 8, dtype=np.int16))
    (tmp_path / "case_001.npy").unlink()

    report = pipeline.analyze()

    assert report.fingerprint is None
    assert not report.is_valid
    assert any("missing image file" in error for error in report.errors)


@pytest.mark.parametrize("filename", ["case_001.npy", "case_001_label.npy"], ids=["image", "label"])
@pytest.mark.parametrize(
    ("invalid_value", "message"),
    [(np.nan, "finite numeric values"), ("invalid", "must contain numeric values")],
    ids=["nonfinite", "nonnumeric"],
)
def test_analyze_rejects_invalid_values_with_case_context(
    tmp_path, filename, invalid_value, message
):
    labels = np.zeros(8 * 8 * 8, dtype=np.int16)
    pipeline = _write_dataset(tmp_path, labels)
    path = tmp_path / filename
    values = np.load(path).astype(np.asarray(invalid_value).dtype)
    values[0, 0, 0] = invalid_value
    np.save(path, values)

    report = pipeline.analyze()

    assert report.fingerprint is None
    assert any("Case case_001" in error and message in error for error in report.errors)


def test_analyze_reports_multiclass_prevalence_and_missing_classes(tmp_path):
    image_path = tmp_path / "multi_image.npy"
    label_path = tmp_path / "multi_label.npy"
    np.save(image_path, np.ones((8, 8, 8), dtype=np.float32))
    labels = np.zeros((8, 8, 8), dtype=np.int16)
    labels[0:2] = 1
    np.save(label_path, labels)
    manifest = DatasetManifest(
        task=TaskSpec(
            ["MR"],
            {"background": 0, "organ": 1, "lesion": 2},
        ),
        cases=[
            CaseRecord(
                id="multi_case",
                image=str(image_path),
                label=str(label_path),
                input_layout="DHW",
                spacing=(1.0, 1.0, 1.0),
            )
        ],
    )
    manifest.to_json(tmp_path / "manifest.json")
    report = nnUNetPipeline(input_path=tmp_path).analyze()

    assert report.is_valid
    assert report.class_prevalence["lesion"] == 0.0
    assert any("lesion" in warning for warning in report.warnings)


def test_region_analysis_preserves_public_task_type_and_overlap_prevalence(tmp_path):
    image_path = tmp_path / "region_image.npy"
    label_path = tmp_path / "region_label.npy"
    np.save(image_path, np.ones((4, 4, 4), dtype=np.float32))
    labels = np.zeros((4, 4, 4), dtype=np.int16)
    labels[0:2] = 1
    labels[1:3] = 4
    np.save(label_path, labels)
    manifest = DatasetManifest(
        task=TaskSpec(
            ["MR"],
            {"background": 0, "core": 1, "enhancing": 4},
            regions={"whole": [1, 4], "core": [1]},
            regions_class_order=[1, 4],
        ),
        cases=[
            CaseRecord(
                id="region_case",
                image=str(image_path),
                label=str(label_path),
                input_layout="DHW",
                spacing=(1.0, 1.0, 1.0),
            )
        ],
    )
    manifest.to_json(tmp_path / "manifest.json")
    report = nnUNetPipeline(input_path=tmp_path).analyze()

    assert report.is_valid
    assert report.fingerprint.task_type == "region_based"
    assert report.region_prevalence["whole"] == 0.75
    assert report.region_prevalence["core"] == 0.25


def test_analyze_excludes_ignore_id_from_prevalence_denominator(tmp_path):
    image_path = tmp_path / "ignore_image.npy"
    label_path = tmp_path / "ignore_label.npy"
    np.save(image_path, np.ones((4, 4, 4), dtype=np.float32))
    labels = np.full((4, 4, 4), 2, dtype=np.int16)
    labels[:2] = 0
    labels[2:3] = 1
    np.save(label_path, labels)
    manifest = DatasetManifest(
        cases=[
            CaseRecord(
                id="ignore_case",
                image=str(image_path),
                label=str(label_path),
                input_layout="DHW",
                spacing=(1.0, 1.0, 1.0),
            )
        ],
        task=TaskSpec(
            ["CT"],
            {"background": 0, "foreground": 1},
            ignore_class_ids=[2],
        ),
    )
    manifest.to_json(tmp_path / "manifest.json")
    report = nnUNetPipeline(input_path=tmp_path).analyze()

    assert report.is_valid
    assert report.class_prevalence["background"] == 2 / 3
    assert report.class_prevalence["foreground"] == 1 / 3


def test_manifest_rejects_unlabeled_inference_cases(tmp_path):
    inference_image = tmp_path / "inference_image.npy"
    np.save(inference_image, np.ones((4, 4, 4), dtype=np.float32))
    with pytest.raises(TypeError, match="label"):
        CaseRecord(
            id="inference_case",
            image=str(inference_image),
            input_layout="DHW",
            spacing=(1.0, 1.0, 1.0),
        )
