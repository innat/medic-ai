from types import SimpleNamespace

import keras
import nibabel as nib
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_keras_stitching import prepare_windows
from benchmarks.trainer_benchmark.nnunet.inference.nnunet_trained_inference import (
    profile_source_export,
    profile_staged_pair,
    profile_window_pass,
    staged_tile_pass,
)
from medicai.trainers.nnunet import TaskSpec
from medicai.trainers.nnunet.inference.predictor import (
    FinalOutputPredictor,
    PreparedVolume,
    VolumePrediction,
    predict_volume,
)
from medicai.trainers.nnunet.inference.tta import TTAConfig


@pytest.mark.unit
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Checks compiled Keras JAX prediction.")
@pytest.mark.parametrize("tta", [(), ("mirror",)], ids=["no-tta", "mirror"])
@pytest.mark.parametrize("steps", [1, 2], ids=["single-step", "grouped-steps"])
def test_bounded_predict_preserves_tile_order_and_short_tail(tta, steps):
    inputs = keras.Input((4, 4, 4, 1))
    # Spatial pattern, not constant scores, exposes an incorrect tile order.
    features = keras.layers.Conv3D(2, 3, padding="same", kernel_initializer="ones")(inputs)
    model = keras.Model(inputs, {"final": features})
    network = SimpleNamespace(
        spatial_dims=3, patch_size=(4, 4, 4), n_classes=2, target_spacing=(1.0, 1.0, 1.0)
    )
    policy = TTAConfig.resolve(tta, network, {"run_metadata": {"inference_mirror_axes": [1]}})
    # Five spatial starts, ending in a chunk with only one actual tile.
    image = np.arange(4 * 4 * 12, dtype=np.float32).reshape(4, 4, 12, 1)

    def call(head):
        return predict_volume(
            head, image, network, overlap=0.5, mode="gaussian", padding_mode="constant", cval=0
        )

    baseline_head = FinalOutputPredictor(model, tta=policy, jit_compile=True)
    expected, baseline = profile_window_pass(baseline_head, "keras", lambda: call(baseline_head))
    head = FinalOutputPredictor(model, tta=policy, jit_compile=True)
    head.compile(optimizer=None, jit_compile=True, steps_per_execution=steps)
    assert not head.built
    mode = "keras_grouped" if steps == 2 else "keras_predict"
    observed, candidate = profile_window_pass(head, mode, lambda: call(head))
    np.testing.assert_allclose(observed.values, expected.values, rtol=1e-6)
    assert baseline["predict_api_calls"] == 5
    assert candidate["predict_api_calls"] == 2
    assert (candidate["initialize_s"] > 0) == (steps == 2)
    _, warm = profile_window_pass(head, mode, lambda: call(head))
    assert warm["initialize_s"] == 0


@pytest.mark.unit
def test_export_profile_times_both_policies_and_keeps_mask_identical(tmp_path):
    reference = tmp_path / "source.nii.gz"
    affine = np.diag([1.25, 1.25, 7, 1])
    nib.save(nib.Nifti1Image(np.zeros((6, 5, 4), np.uint8), affine), reference)
    volume = PreparedVolume(
        image=np.zeros((4, 5, 6, 1), np.float32),
        shape=(4, 5, 6),
        bbox=(slice(0, 4), slice(0, 5), slice(0, 6)),
        affine=affine,
        reference=reference,
    )
    foreground = np.arange(120, dtype=np.float32).reshape(4, 5, 6, 1) - 40
    logits = np.concatenate((np.zeros_like(foreground), foreground), axis=-1)
    task = TaskSpec(["MRI"], {"background": 0, "target": 1})
    report = profile_source_export(
        volume, VolumePrediction(logits, from_logits=True), task, tmp_path, repeats=2
    )

    assert report["identical_masks"]
    assert len(report["mask_only"]["warm"]) == len(report["mask_and_probabilities"]["warm"]) == 2
    assert report["mask_only"]["warm_median"]["write_probability_archive_s"] == 0
    assert report["mask_and_probabilities"]["warm_median"]["write_probability_archive_s"] > 0
    assert report["archive_bytes"] > 0


@pytest.mark.unit
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Checks compiled Keras JAX prediction.")
@pytest.mark.parametrize("tta", [(), ("mirror",)], ids=["no-tta", "mirror"])
def test_staged_inputs_keep_full_scores_and_use_the_same_compiled_predictor(tta):
    patch_size = (4, 5, 6)
    windows = dict(overlap=0.5, mode="gaussian", padding_mode="constant", cval=0)
    network = SimpleNamespace(patch_size=patch_size, spatial_dims=3, n_classes=2)
    image = np.random.default_rng(33).standard_normal((3, 8, 9, 1), dtype=np.float32)
    inputs = keras.Input((*patch_size, 1))
    model = keras.Model(inputs, keras.layers.Conv3D(2, 3, padding="same")(inputs))
    policy = TTAConfig.resolve(tta, network, {"run_metadata": {"inference_mirror_axes": [0, 1, 2]}})
    head = FinalOutputPredictor(model, tta=policy, jit_compile=True)
    expected = predict_volume(head, image, network, **windows).values
    padded, info = prepare_windows(image, patch_size, **windows)
    host = tuple(
        np.ascontiguousarray(padded[(slice(None), *s, slice(None))]) for s in info["slices"]
    )
    resident = tuple(keras.ops.convert_to_tensor(tile) for tile in host)

    scores, timing = staged_tile_pass(head, resident, info, network.n_classes)
    np.testing.assert_array_equal(scores[0], expected)
    assert timing["window_s"] >= timing["keras_call_s"]
    report = profile_staged_pair(head, host, resident, info, network.n_classes, repeats=2)
    assert report["same_predict_function"]
    assert report["same_process_scores_exact"]
    assert report["same_process_max_score_error"] == 0
    assert len(report["paired_host_minus_resident_keras_s"]) == 2
