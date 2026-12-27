import numpy as np
import pytest

from medicai.trainers.nnunet import preprocessing
from medicai.trainers.nnunet.preprocessing import (
    collect_class_locations,
    load_labels,
)
from medicai.trainers.nnunet.transforms.spatial.resampling import (
    resample_channels,
    resample_label_map,
)


@pytest.mark.parametrize(
    ("source_spacing", "target_spacing", "axis"),
    [((4, 1, 1), (2, 0.5, 1), 0), ((1, 4, 1), (0.5, 2, 1), 1), ((1, 1, 2), (1, 0.5, 4), 2)],
    ids=["coarse-depth", "coarse-height", "coarse-target-width"],
)
def test_thick_slice_preprocessing_keeps_planes_separate(source_spacing, target_spacing, axis):
    values = np.asarray([0, 2, 4, 7], dtype=np.float32)
    source = np.moveaxis(np.broadcast_to(values[:, None, None], (4, 2, 3)), 0, axis)
    labels = source.astype(np.int64)
    (image,) = resample_channels(
        [source], source_spacing, target_spacing, "3d_fullres", separate_coarse_axis=True
    )
    label = resample_label_map(
        labels, source_spacing, target_spacing, "3d_fullres", separate_coarse_axis=True
    )
    expected = np.repeat(values, 2) if axis != 2 else values[1::2]
    index = [0, 0, 0]
    index[axis] = slice(None)
    np.testing.assert_array_equal(image[tuple(index)], expected)
    np.testing.assert_array_equal(label, image)
    assert label.dtype == np.int64


def test_thick_slice_preprocessing_does_not_choose_an_arbitrary_tied_axis():
    image = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    source, target = (4, 4, 1), (2, 2, 1)
    (ordinary,) = resample_channels([image], source, target, "3d_fullres")
    (tied,) = resample_channels(
        [image], source, target, "3d_fullres", separate_coarse_axis=True
    )
    np.testing.assert_array_equal(tied, ordinary)


def test_normalization_mask_uses_source_modalities_and_the_planned_grid(tmp_path):
    first = np.zeros((3, 4, 3), dtype=np.float32)
    second = np.zeros_like(first)
    first[1, 1, 1] = 1
    second[1, 2, 0] = 3
    paths = [tmp_path / f"modality_{i}.npy" for i in range(2)]
    for path, array in zip(paths, (first, second), strict=True):
        np.save(path, array)
    output = tmp_path / "case.npz"
    preprocessing.preprocess_case(
        paths, None, (2, 0.5, 1), ["z_score", "none"], {}, ["T1", "T2"], output,
        do_crop=False, original_spacing_override=(1, 4, 1), image_layout="DHW",
        transpose_forward=(1, 0, 2), separate_coarse_axis=True,
        use_mask_for_norm={"T1": True, "T2": False},
    )
    expected = ((first != 0) | (second != 0)).transpose(1, 0, 2).repeat(2, axis=0).repeat(2, axis=1)
    with np.load(output, allow_pickle=False) as archive:
        assert archive["normalization_mask"].dtype == np.bool_
        assert archive["normalization_mask"].shape == archive["image"].shape[:-1]
        np.testing.assert_array_equal(archive["normalization_mask"], expected)


def _loaded(data, affine=None, spacing=(1.0, 1.0, 1.0)):
    return data, affine if affine is not None else np.eye(4), None, spacing


def test_image_modalities_must_have_matching_spatial_shapes(monkeypatch):
    arrays = {
        "first.nii.gz": np.zeros((4, 5, 6), dtype=np.float32),
        "second.nii.gz": np.zeros((4, 5, 7), dtype=np.float32),
    }
    monkeypatch.setattr(
        preprocessing,
        "load_medical_image",
        lambda path: _loaded(arrays[str(path)]),
    )

    with pytest.raises(ValueError, match="does not match the other modalities"):
        preprocessing.load_image_channels(
            list(arrays), expected_spatial_dims=3, image_layout="DHW"
        )


def test_nifti_modalities_must_have_matching_affines(monkeypatch):
    arrays = {name: np.zeros((4, 5, 6), dtype=np.float32) for name in ("a.nii.gz", "b.nii.gz")}
    shifted = np.eye(4)
    shifted[0, 3] = 4
    affines = {"a.nii.gz": np.eye(4), "b.nii.gz": shifted}
    monkeypatch.setattr(
        preprocessing,
        "load_medical_image",
        lambda path: _loaded(arrays[str(path)], affines[str(path)]),
    )

    with pytest.raises(ValueError, match="does not match"):
        preprocessing.load_image_channels(
            list(arrays), expected_spatial_dims=3, image_layout="DHW"
        )


def test_modalities_must_have_matching_spacing(monkeypatch):
    arrays = {name: np.zeros((4, 5, 6), dtype=np.float32) for name in ("a.tif", "b.tif")}
    spacings = {"a.tif": (1.0, 1.0, 1.0), "b.tif": (2.0, 1.0, 1.0)}
    monkeypatch.setattr(
        preprocessing,
        "load_medical_image",
        lambda path: _loaded(arrays[str(path)], spacing=spacings[str(path)]),
    )

    with pytest.raises(ValueError, match="spacing .* expected .* other modalities"):
        preprocessing.load_image_channels(
            list(arrays), expected_spatial_dims=3, image_layout="DHW"
        )


def test_channel_free_image_layout_gets_channel_axis_when_stacked(monkeypatch):
    source = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    monkeypatch.setattr(
        preprocessing,
        "load_medical_image",
        lambda _: _loaded(source, spacing=(0.7, 0.8, 2.5)),
    )

    channels, spacing, _, spatial_dims, _ = preprocessing.load_image_channels(
        ["case.npy"], expected_spatial_dims=3, image_layout="HWD"
    )
    image = np.stack(channels, axis=-1)

    assert spatial_dims == 3
    assert spacing == [2.5, 0.7, 0.8]
    assert image.shape == (4, 2, 3, 1)


def test_image_loader_returns_source_nifti_affine(monkeypatch):
    affine = np.eye(4)
    monkeypatch.setattr(
        preprocessing,
        "load_medical_image",
        lambda _: _loaded(np.zeros((4, 5, 6), dtype=np.float32), affine),
    )

    *_, source_affine = preprocessing.load_image_channels(
        ["case.nii.gz"], expected_spatial_dims=3, image_layout="DHW"
    )

    np.testing.assert_array_equal(source_affine, affine)


@pytest.mark.parametrize(
    ("task_type", "expected"),
    [
        ("multi_class", np.asarray([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int64)),
        ("binary", np.asarray([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int64)),
    ],
)
def test_preprocessing_preserves_configured_ignore_label_id(monkeypatch, task_type, expected):
    labels = np.asarray([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int16).reshape(2, 2, 2)
    monkeypatch.setattr(
        "medicai.trainers.nnunet.preprocessing.load_medical_image",
        lambda _: _loaded(labels),
    )

    result = load_labels(
        "label.npy",
        spatial_dims=3,
        task_type=task_type,
        ignore_class_ids=[2],
        target_class_ids=[1],
        label_layout="DHW",
    )

    np.testing.assert_array_equal(result.reshape(-1), expected)


def test_foreground_locations_exclude_configured_ignore_label_id():
    labels = np.asarray([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int16).reshape(2, 2, 2)

    locations = collect_class_locations(labels, ignore_class_ids=[2])

    assert set(locations) == {"1"}


def test_label_must_match_image_shape_and_nifti_affine(monkeypatch):
    image_affine = np.eye(4)
    label_affine = np.eye(4)
    label_affine[1, 3] = 2
    monkeypatch.setattr(
        preprocessing,
        "load_medical_image",
        lambda _: _loaded(np.zeros((4, 5, 6), dtype=np.float32), label_affine),
    )

    with pytest.raises(ValueError, match="does not share the image NIfTI affine"):
        preprocessing.validate_label_alignment(
            label_path="label.nii.gz",
            image_shape=[4, 5, 6],
            image_affine=image_affine,
            spatial_dims=3,
            original_spacing=[1, 1, 1],
            label_layout="DHW",
        )
    with pytest.raises(ValueError, match="spatial shape"):
        monkeypatch.setattr(
            preprocessing,
            "load_medical_image",
            lambda _: _loaded(np.zeros((4, 5, 7), dtype=np.float32), image_affine),
        )
        preprocessing.validate_label_alignment(
            label_path="label.nii.gz",
            image_shape=[4, 5, 6],
            image_affine=image_affine,
            spatial_dims=3,
            original_spacing=[1, 1, 1],
            label_layout="DHW",
        )


def test_3d_label_rejects_multiple_mask_channels(monkeypatch):
    label = np.zeros((4, 5, 6, 2), dtype=np.int16)
    monkeypatch.setattr(preprocessing, "load_medical_image", lambda _: _loaded(label))

    with pytest.raises(ValueError, match="one categorical ID per voxel"):
        preprocessing.validate_label_alignment(
            "label.npy", [4, 5, 6], None, 3, (1, 1, 1), label_layout="DHWC"
        )


def test_label_spacing_uses_its_own_axis_order(monkeypatch):
    label = np.zeros((2, 3, 4), dtype=np.int16)  # HWD
    monkeypatch.setattr(
        preprocessing,
        "load_medical_image",
        lambda _: _loaded(label, spacing=None),
    )

    preprocessing.validate_label_alignment(
        label_path="label.tif",
        image_shape=[4, 2, 3],  # canonical DHW
        image_affine=None,
        spatial_dims=3,
        original_spacing=[2.5, 0.7, 0.8],  # canonical DHW
        original_spacing_override=[2.5, 0.8, 0.7],  # source image DWH
        label_layout="HWD",
    )


def test_2d_configuration_resamples_3d_volumes_slice_wise():
    image = np.arange(3 * 8 * 10, dtype=np.float32).reshape(3, 8, 10)
    label = np.zeros((3, 8, 10), dtype=np.int64)
    label[:, 2:6, 3:7] = 2

    resampled_image = resample_channels(
        [image], original_spacing=[4.0, 1.0, 1.0], target_spacing=[0.5, 0.5], configuration="2d"
    )[0]
    resampled_label = resample_label_map(
        label,
        original_spacing=[4.0, 1.0, 1.0],
        target_spacing=[0.5, 0.5],
        configuration="2d",
    )

    assert resampled_image.shape == (3, 16, 20)
    assert resampled_label.shape == (3, 16, 20)
    assert set(np.unique(resampled_label)) <= {0, 2}
