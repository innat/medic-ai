import keras
import nibabel as nib
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_paired_heart import (
    DATASET,
    score_holdout,
    shuffle_decoder_stages,
    write_report,
)
from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
from medicai.trainers.nnunet.utils.config import NetworkConfig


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
