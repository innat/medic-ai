import numpy as np
import pytest

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline
from medicai.trainers.nnunet.inference.predictor import prepare_volume
from medicai.trainers.nnunet.utils.config import DatasetFingerprint


@pytest.mark.integration
@pytest.mark.parametrize("masked", [False, True], ids=["whole-crop", "filled-mask"])
def test_normalization_matches_between_training_cache_and_prediction(tmp_path, masked):
    # A closed, two-modality ring encloses a zero voxel. The crop also has
    # a zero corner connected to the exterior, which must stay unnormalized.
    signal = np.array(
        [[0, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 0, 6, 7], [4, 5, 6, 7, 8], [5, 6, 7, 8, 9]],
        dtype=np.float32,
    )
    images = np.zeros(((11, 11) if masked else (5, 5)) + (2,), dtype=np.float32)
    support = (slice(3, 8), slice(3, 8)) if masked else (slice(None),) * 2
    channels = np.stack([signal, signal * 2], axis=-1)
    channels[0, 2, 0] = 0  # The other modality still contributes to the mask.
    images[support] = channels
    label = np.zeros(images.shape[:-1], dtype=np.int32)
    label[(5, 4) if masked else (2, 1)] = 1
    image_path, label_path = tmp_path / "image.npy", tmp_path / "label.npy"
    np.save(image_path, images)
    np.save(label_path, label)
    manifest = DatasetManifest(
        TaskSpec(["T1", "T2"], {"background": 0, "foreground": 1}),
        [CaseRecord("case", image_path, label_path, input_layout={"image": "HWC", "label": "HW"})],
    )
    pipeline = nnUNetPipeline(tmp_path / "work")
    manifest.to_json(pipeline.manifest_file)
    plan = pipeline.plan()
    assert plan.normalization_version == 2
    fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    assert list(fingerprint.use_mask_for_norm.values()) == [masked, masked]

    assert pipeline.preprocess(num_workers=1)["configurations"]["2d"]["processed_cases"] == ["case"]
    assert pipeline.preprocess(num_workers=1)["configurations"]["2d"]["skipped_cases"] == ["case"]
    cache_file = pipeline.preprocessed_dir / "2d" / "case.npz"
    mask = np.ones(channels.shape[:-1], dtype=bool)
    if masked:
        mask[0, 0] = False
    stats = channels[mask]
    expected = channels.copy()
    expected[mask] = (stats - stats.mean(axis=0)) / stats.std(axis=0)
    with np.load(cache_file) as cache:
        actual = cache["image"]
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        if masked:
            np.testing.assert_array_equal(cache["normalization_mask"], mask)
    prediction = prepare_volume(
        [image_path],
        manifest=manifest,
        plan=plan,
        network=plan.get_configuration("2d"),
        fingerprint=fingerprint,
        configuration="2d",
        input_layout="HWC",
    )
    np.testing.assert_array_equal(prediction.image, actual)
