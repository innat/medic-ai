import json

import keras
import numpy as np
import pytest
from keras import ops
from scipy.ndimage import zoom

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline
from medicai.trainers.nnunet.transforms.spatial import resampling
from medicai.trainers.nnunet.utils.config import PreprocessedCaseProperties


@pytest.mark.unit
def test_label_resampling_respects_class_ids_and_tie_order():
    label = ops.convert_to_tensor([[0, 4], [0, 4]], dtype="int32")
    result = resampling.resize_label_memberships(label, (2, 3), (4, 2, 0))
    # Linear interpolation of IDs would invent the declared-but-absent class 2.
    np.testing.assert_array_equal(ops.convert_to_numpy(result), [[0, 4, 4], [0, 4, 4]])
    assert keras.backend.standardize_dtype(result.dtype) == "int32"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("values", "shape", "target", "winner"),
    [
        pytest.param([9, 0, 9, 0], (2, 2), (1, 1), 0, id="nearest-not-largest-id"),
        pytest.param([0, 1, 4, 9], (2, 2), (1, 1), 9, id="all-below-half"),
        pytest.param([3, 1, 1, 1, 2, 2, 2, 3], (2, 2, 2), (1, 1, 1), 1, id="nearest-not-a-winner"),
    ],
)
def test_label_resampling_picks_the_largest_membership(values, shape, target, winner):
    label = ops.reshape(ops.convert_to_tensor(values, dtype="int32"), shape)
    result = resampling.resize_label_memberships(label, target, sorted(set(values)))
    assert ops.convert_to_numpy(result).item() == winner


@pytest.mark.unit
def test_label_resampling_keeps_exact_midpoint_after_uneven_zoom():
    label = ops.convert_to_tensor([[[0]], [[9]]], dtype="int32")
    output = resampling.resize_label_memberships(label, (41, 1, 1), (0, 9))
    expected = np.repeat([0, 9], [20, 21]).reshape(41, 1, 1)
    np.testing.assert_array_equal(ops.convert_to_numpy(output), expected)


@pytest.mark.unit
def test_label_resampling_split_integer_weights_match_single_part(monkeypatch):
    label = ops.convert_to_tensor([[[0, 1], [4, 9]], [[9, 4], [0, 1]]], dtype="int32")
    target, class_ids = (3, 3, 3), (0, 1, 4, 9)
    expected = resampling.resize_label_memberships(label, target, class_ids)
    # Exercise carrying between the low and high parts without a huge volume.
    monkeypatch.setattr(resampling, "_INT32_MAX", 127)
    split = resampling.resize_label_memberships(label, target, class_ids)
    np.testing.assert_array_equal(ops.convert_to_numpy(split), ops.convert_to_numpy(expected))


@pytest.mark.unit
@pytest.mark.parametrize(
    "coarse_axis", (None, 0, 1, 2), ids=["isotropic", "depth", "height", "width"]
)
def test_label_resampling_3d_keeps_coarse_axis_nearest(coarse_axis):
    label = np.broadcast_to(np.array([0, 4], dtype=np.int32)[:, None, None], (2, 2, 2))
    axis = coarse_axis if coarse_axis is not None else 0
    data = np.moveaxis(label, 0, axis)
    size = [3, 3, 3]
    size[axis] = 5
    result = resampling.resize_label_memberships(
        ops.convert_to_tensor(data), tuple(size), (0, 4), coarse_axis=coarse_axis
    )
    expected = np.broadcast_to(np.array([0, 0, 4, 4, 4])[:, None, None], (5, 3, 3))
    np.testing.assert_array_equal(ops.convert_to_numpy(result), np.moveaxis(expected, 0, axis))


@pytest.mark.unit
@pytest.mark.parametrize(("shape", "target"), [((4, 5), (7, 8)), ((4, 5, 6), (7, 8, 9))])
def test_label_resampling_matches_scipy_class_masks(shape, target):
    class_ids = (0, 1, 4, 9)
    label = np.random.default_rng(7).choice(class_ids, size=shape).astype(np.int32)
    scale = tuple(new / old for old, new in zip(shape, target, strict=True))
    scores = []
    for class_id in class_ids:
        membership = zoom(
            (label == class_id).astype(np.float64),
            scale,
            order=1,
            mode="nearest",
            grid_mode=True,
            prefilter=False,
        )
        scores.append(membership)
    scores = np.stack(scores)
    tied = np.isclose(scores, scores.max(axis=0), atol=1e-14, rtol=0)
    # Use geometric ties: SciPy's interpolated scores can differ by a few ulps.
    nearest = zoom(label, scale, order=0, mode="nearest", grid_mode=True, prefilter=False)
    ids = np.asarray(class_ids)
    expected = np.where(
        np.any(tied & (ids.reshape((-1,) + (1,) * len(shape)) == nearest), axis=0),
        nearest,
        ids[tied.argmax(axis=0)],
    )
    result = resampling.resize_label_memberships(ops.convert_to_tensor(label), target, class_ids)
    np.testing.assert_array_equal(ops.convert_to_numpy(result), expected)


@pytest.mark.unit
def test_label_resampling_compiles_on_jax():
    if keras.config.backend() != "jax":
        pytest.skip("This test verifies JAX compilation.")
    import jax

    label = ops.convert_to_tensor([[1, 9], [0, 4]], dtype="int32")
    compiled = jax.jit(
        lambda array: resampling.resize_label_memberships(array, (3, 3), (0, 1, 4, 9))
    )
    result = compiled(label)
    np.testing.assert_array_equal(ops.convert_to_numpy(result), [[1, 9, 9], [0, 4, 4], [0, 4, 4]])


@pytest.mark.gpu
@pytest.mark.parametrize("jit_compile", (False, True), ids=["eager", "jax-jit"])
def test_label_resampling_gpu_preserves_categorical_planes(jit_compile):
    if jit_compile and keras.config.backend() != "jax":
        pytest.skip("This test verifies JAX compilation.")
    # Coarse height is not the leading spatial axis. In-plane interpolation
    # must treat each height plane independently before gathering across height.
    planes = np.array([[[1, 2], [4, 9]], [[0, 4], [0, 4]]], dtype=np.int32)
    expected_planes = np.array(
        [[[1, 2, 2], [4, 9, 9], [4, 9, 9]], [[0, 4, 4], [0, 4, 4], [0, 4, 4]]],
        dtype=np.int32,
    )
    expected = np.moveaxis(expected_planes[[0, 0, 1, 1, 1]], 0, 1)

    def resize(label):
        return resampling.resize_label_memberships(label, (3, 5, 3), (0, 1, 2, 4, 9), coarse_axis=1)

    if jit_compile:
        import jax

        resize = jax.jit(resize)

    with keras.device("gpu:0"):
        output = resize(ops.convert_to_tensor(np.moveaxis(planes, 0, 1)))

    assert any(name in str(output.device).lower() for name in ("cuda", "gpu"))
    assert keras.backend.standardize_dtype(output.dtype) == "int32"
    np.testing.assert_array_equal(ops.convert_to_numpy(output), expected)


@pytest.mark.integration
def test_new_label_policy_resamples_region_ids_and_rebuilds_old_cache(tmp_path):
    image_path, label_path = tmp_path / "image.npy", tmp_path / "label.npy"
    np.save(image_path, np.ones((2, 2), dtype=np.float32))
    np.save(label_path, np.array([[1, 2], [4, 9]], dtype=np.int32))
    task = TaskSpec(
        "region_based",
        ["T1"],
        {"background": 0, "core": 1, "edema": 2, "enhancing": 4},
        regions={"whole": [1, 2, 4], "core": [1, 4]},
        regions_class_order=[2, 4],
        ignore_class_ids=[9],
    )
    manifest = DatasetManifest(
        task, [CaseRecord("case", image_path, label_path, input_layout="HW", spacing=(1, 1))]
    )
    pipeline = nnUNetPipeline(tmp_path / "work")
    manifest.to_json(pipeline.manifest_file)
    pipeline.analyze().raise_if_errors()
    plan = pipeline.plan()
    assert plan.label_aware_resampling
    plan.get_configuration("2d").target_spacing = [2 / 3, 2 / 3]
    old_plan = plan.to_dict()
    old_plan.pop("label_aware_resampling")
    pipeline.plan_path.write_text(json.dumps(old_plan), encoding="utf-8")
    pipeline.preprocess(configurations="2d", num_workers=1)
    plan.to_json(pipeline.plan_path)
    with pytest.raises(ValueError, match="different resampling policy"):
        pipeline.dataset()

    report = pipeline.preprocess(configurations="2d", num_workers=1)["configurations"]["2d"]
    assert report["processed_cases"] == ["case"]
    directory = pipeline.preprocessed_dir / "2d"
    properties = PreprocessedCaseProperties.from_json(directory / "properties" / "case.json")
    assert properties.label_aware_resampling
    with np.load(directory / "case.npz", allow_pickle=False) as archive:
        target = archive["label"]
    assert target.shape == (3, 3)
    assert target[0, 1] == 2  # Class 2 wins the tie with class 1.
    assert target[1, 1] == 9  # All four classes tie at 0.25; the nearest is 9.
    assert target[2, 1] == 9  # Ignore ID 9 wins the tie with class 4.
    assert "2" in properties.class_locations
    report = pipeline.preprocess(configurations="2d", num_workers=1)["configurations"]["2d"]
    assert report["skipped_cases"] == ["case"]


@pytest.mark.integration
def test_preprocessing_keeps_synthetic_padding_separate_until_after_label_resampling(tmp_path):
    image, label = tmp_path / "image.npy", tmp_path / "label.npy"
    np.save(image, np.array([[9, 0], [9, 9]], dtype=np.float32))
    np.save(label, np.array([[0, 0], [1, 2]], dtype=np.int32))
    task = TaskSpec("binary", ["CT"], {"background": 0, "surface": 1}, ignore_class_ids=[2])
    manifest = DatasetManifest(task, [CaseRecord("case", image, label, "HW", (1, 1))])
    pipeline = nnUNetPipeline(tmp_path / "work")
    manifest.to_json(pipeline.manifest_file)
    plan = pipeline.plan()
    plan.get_configuration("2d").target_spacing = [2 / 3, 2 / 3]
    plan.to_json(pipeline.plan_path)
    pipeline.preprocess(configurations="2d", num_workers=1)

    with np.load(pipeline.preprocessed_dir / "2d" / "case.npz") as archive:
        labels = archive["label"]
    assert labels[1, 1] == 2  # -1 and 0 vote separately, so the nearest class wins a four-way tie.
    assert labels[0, 2] == 0  # Synthetic padding is restored to background in the saved cache.

    properties = pipeline.preprocessed_dir / "2d" / "properties" / "case.json"
    stale = PreprocessedCaseProperties.from_json(properties)
    stale.label_resampling_version = 2
    stale.to_json(properties)
    with pytest.raises(ValueError, match="different resampling policy"):
        pipeline.dataset()
    refreshed = pipeline.preprocess(configurations="2d", num_workers=1)["configurations"]["2d"]
    assert refreshed["processed_cases"] == ["case"]
