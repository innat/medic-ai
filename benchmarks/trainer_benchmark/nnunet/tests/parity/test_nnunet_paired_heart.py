import keras
import nibabel as nib
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_heart import (
    COHORTS,
    DATASET,
    score_holdout,
    shuffle_decoder_stages,
    stage_inputs,
    write_report,
)
from medicai.trainers.nnunet import DatasetManifest
from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
from medicai.trainers.nnunet.utils.config import NetworkConfig


def test_spleen_staging_keeps_the_refit_probe_outside_the_manifest_and_folds(tmp_path):
    raw = tmp_path / "raw"
    images, labels = raw / "imagesTr", raw / "labelsTr"
    images.mkdir(parents=True)
    labels.mkdir()
    shape = (8, 10, 12)
    affine = np.diag([1.3, 1.4, 2.2, 1])
    for index in range(3):
        name = f"spleen_{index:02d}.nii.gz"
        nib.save(nib.Nifti1Image(np.ones(shape, dtype=np.float32), affine), images / name)
        nib.save(nib.Nifti1Image(np.ones(shape, dtype=np.uint8), affine), labels / name)

    cohort = COHORTS["spleen"]
    work = tmp_path / "work"
    pipeline, cases, splits, probe = stage_inputs(raw, work, 2, 2, cohort)
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    assert manifest.channel_names == ["CT"]
    assert manifest.class_names == {"background": 0, "spleen": 1}
    assert probe.name == "case_spleen_02_0000.nii.gz"
    assert probe.read_bytes() == (images / "spleen_02.nii.gz").read_bytes()
    assert [case.id for case in cases] == [case.id for case in manifest.cases]
    assert {case for fold in splits for case in fold["val"]} == {case.id for case in cases}
    upstream = work / "upstream/raw" / cohort.dataset
    metadata = json.loads((upstream / "dataset.json").read_text(encoding="utf-8"))
    assert metadata["numTraining"] == 2
    assert {path.name for path in (upstream / "imagesTr").glob("*.nii.gz")} == {
        f"{case.id}_0000.nii.gz" for case in cases
    }
    assert not (upstream / "holdout" / probe.name).exists()


def test_heart_holdout_uses_source_geometry_and_scores_only_validation(tmp_path):
    labels = tmp_path / "upstream/raw" / DATASET / "labelsTr"
    labels.mkdir(parents=True)
    split = tmp_path / "upstream/cache" / DATASET / "splits_final.json"
    write_report(split, [{"train": ["case_0001"], "val": ["case_0002"]}])
    prediction = tmp_path / "predictions"
    prediction.mkdir()
    name = "case_0002.nii.gz"
    mask = np.zeros((8, 10, 12), dtype=np.uint8)
    mask[2:6, 3:5, 4:8] = 1
    affine = np.diag([1.3, 1.4, 2.2, 1])
    nib.save(nib.Nifti1Image(mask, affine), labels / name)
    nib.save(nib.Nifti1Image(mask, affine), prediction / name)
    assert score_holdout(tmp_path, prediction) == {"per_case": {"case_0002": 1.0}, "mean": 1.0}

    affine[0, 3] = 1
    nib.save(nib.Nifti1Image(mask, affine), prediction / name)
    with pytest.raises(AssertionError):
        score_holdout(tmp_path, prediction)


def test_heart_shuffle_control_preserves_the_anisotropic_decoder_stage():
    if keras.config.backend() != "jax":
        pytest.skip("The shuffle path is JAX-specific.")
    config = NetworkConfig(
        spatial_dims=3,
        patch_size=(8, 12, 12),
        n_pooling=2,
        base_filters=2,
        max_filters=8,
        n_classes=2,
        pool_op_kernel_sizes=[[2, 2, 2], [1, 2, 2]],
        conv_kernel_sizes=[[3, 3, 3]] * 3,
    )
    native = build_unet_from_config(config)
    candidate = build_unet_from_config(config, jax_shuffle_upsampling=True)
    patch = np.random.default_rng(25).normal(size=(1, 8, 12, 12, 1)).astype(np.float32)
    expected = native(patch, training=True)
    candidate(patch, training=False)
    candidate.set_weights(native.get_weights())
    actual = candidate(patch, training=True)

    assert shuffle_decoder_stages(config) == [1]
    assert [block.jax_shuffle_upsampling for block in candidate.decoder_blocks] == [False, True]
    for key in expected:
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(actual[key]),
            keras.ops.convert_to_numpy(expected[key]),
            atol=2e-5,
        )


import json
