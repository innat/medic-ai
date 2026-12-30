import keras
import numpy as np
import pytest
from keras import ops

from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.transforms.random.random_intensity import (
    RandomPatchGaussianNoise,
    image_transforms,
)
from medicai.transforms import Compose, RandomAffine, RandomChoice, RandomContrast, RandomGamma

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("jax", True), ("tensorflow", False), ("torch", False)],
)
def test_nnunet_augmentation_defaults_to_jit_only_on_jax(monkeypatch, backend, expected):
    monkeypatch.setattr(keras.config, "backend", lambda: backend)
    augment = AugmentationPipeline(patch_size=(8, 10), seed=12)
    assert augment.transform.jit_compile is expected


@pytest.mark.parametrize("patch", [(8, 10), (4, 8, 10)], ids=["2d", "3d"])
@pytest.mark.parametrize(
    ("choice", "rotates", "scales"),
    [(None, False, False), (0, True, False), (1, False, True), (2, True, True)],
    ids=["skip", "rotation", "scale", "both"],
)
def test_independent_affine_outcomes_warp_each_input_at_most_once(
    monkeypatch, patch, choice, rotates, scales
):
    config = AugmentationConfig(
        prob_rotation=0.2, prob_scale=0.4, prob_mirror=0, label_fill_value=7
    )
    cascade = len(patch) == 3
    augment = AugmentationPipeline(
        config, patch_size=patch, seed=12, jit_compile=False, cascade=cascade
    )
    (gate,) = augment.transform.transforms
    assert gate.prob == pytest.approx(0.52)
    assert gate.weights == pytest.approx((0.12, 0.32, 0.08))
    monkeypatch.setattr(
        RandomChoice, "sample_should_apply", lambda self: ops.convert_to_tensor(choice is not None)
    )
    monkeypatch.setattr(RandomChoice, "_sample_indices", lambda self, count: [choice])
    calls = []
    original = RandomAffine._apply_tensor

    def track(self, tensor, key, matrix):
        assert any(low != 0 or high != 0 for low, high in self.rotation_ranges.values()) == rotates
        assert any(low != 0 or high != 0 for low, high in self.scale_ranges.values()) == scales
        calls.append((key, ops.convert_to_numpy(matrix)))
        return original(self, tensor, key, matrix)

    monkeypatch.setattr(RandomAffine, "_apply_tensor", track)
    label = np.arange(np.prod(augment.initial_patch_size), dtype=np.int32)
    label = ((label % 2) * 4).reshape(augment.initial_patch_size)
    image = label[..., None].astype(np.float32)
    image_out, label_out, *prior = map(
        ops.convert_to_numpy, augment(image, label, previous_stage=label if cascade else None)
    )

    assert image_out.shape == (*patch, 1)
    assert label_out.shape == patch
    assert label_out.dtype == np.int32
    if choice is not None:
        assert [key for key, _ in calls] == ["image", "label"] + (
            ["previous_stage"] if cascade else []
        )
        for _, matrix in calls[1:]:
            np.testing.assert_array_equal(calls[0][1], matrix)
        assert set(np.unique(label_out)) <= {0, 4, 7}
    else:
        assert calls == []
        crop = tuple(
            slice((size - target) // 2, (size - target) // 2 + target)
            for size, target in zip(label.shape, patch, strict=True)
        )
        np.testing.assert_array_equal(label_out, label[crop])
        np.testing.assert_array_equal(image_out[..., 0], label[crop])
    if cascade:
        (prior_out,) = prior
        np.testing.assert_array_equal(prior_out, label_out)


@pytest.mark.parametrize(
    ("patch", "spacing", "ignored_axis"),
    [
        pytest.param((7, 9), None, None, id="2d"),
        pytest.param((5, 7, 9), (1, 1, 1), None, id="3d"),
        pytest.param((3, 7, 11), (5, 1, 1), 0, id="thick-depth"),
        pytest.param((7, 3, 11), (1, 5, 1), 1, id="thick-height"),
    ],
)
def test_nnunet_scale_is_one_output_to_input_draw_per_patch(patch, spacing, ignored_axis):
    augment = AugmentationPipeline(
        AugmentationConfig(prob_rotation=0, prob_scale=1, prob_mirror=0),
        patch_size=patch,
        spacing=spacing,
        seed=5,
        jit_compile=False,
    )
    (affine,) = augment.transform.transforms
    _, output_to_input, _ = affine._matrices(augment.initial_patch_size, batch_size=12)
    diagonals = np.diagonal(ops.convert_to_numpy(output_to_input), axis1=-2, axis2=-1)[:, :-1]
    active = diagonals[:, [axis for axis in range(len(patch)) if axis != ignored_axis]]
    np.testing.assert_array_equal(active, np.broadcast_to(active[:, :1], active.shape))
    assert np.all((active >= 0.7) & (active <= 1.4))
    assert np.unique(active[:, 0]).size > 1
    if ignored_axis is not None:
        np.testing.assert_array_equal(diagonals[:, ignored_axis], 1.0)
        assert augment.initial_patch_size[ignored_axis] == patch[ignored_axis]


@pytest.mark.parametrize("coarse_axis", [0, 1], ids=["depth", "height"])
def test_dummy_2d_combined_warp_never_changes_the_coarse_coordinate(coarse_axis):
    patch = [11, 11, 11]
    spacing = [1, 1, 1]
    patch[coarse_axis] = 3
    spacing[coarse_axis] = 5
    augment = AugmentationPipeline(
        AugmentationConfig(prob_rotation=1, prob_scale=1, prob_mirror=0, scale_range=(1.4, 1.4)),
        patch_size=patch,
        spacing=spacing,
        seed=5,
        jit_compile=False,
    )
    (affine,) = augment.transform.transforms
    _, output_to_input, _ = affine._matrices(augment.initial_patch_size, batch_size=1)
    matrix = ops.convert_to_numpy(output_to_input)[0]
    basis = np.eye(4)[coarse_axis]
    np.testing.assert_array_equal(matrix[coarse_axis], basis)
    np.testing.assert_array_equal(matrix[:, coarse_axis], basis)
    np.testing.assert_allclose(
        np.linalg.norm(matrix[:3, :3], axis=0),
        np.where(np.arange(3) == coarse_axis, 1.0, 1.4),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("patch", "spacing", "ignored_axis"),
    [
        pytest.param((7, 9), None, None, id="2d"),
        pytest.param((5, 7, 9), None, None, id="3d"),
        pytest.param((3, 7, 10), (5, 1, 1), 0, id="thick-depth"),
        pytest.param((7, 3, 10), (1, 5, 1), 1, id="thick-height"),
    ],
)
@pytest.mark.parametrize("scale", [0.7, 1.4], ids=["zoom-in", "zoom-out"])
def test_fixed_scale_samples_the_expected_centered_coordinate_grid(
    patch, spacing, ignored_axis, scale
):
    augment = AugmentationPipeline(
        AugmentationConfig(
            prob_rotation=0, prob_scale=1, prob_mirror=0, scale_range=(scale, scale)
        ),
        patch_size=patch,
        spacing=spacing,
        seed=5,
    )
    source_shape = augment.initial_patch_size
    image = np.moveaxis(np.indices(source_shape, dtype=np.float32), 0, -1)
    label = np.arange(np.prod(source_shape), dtype=np.int32).reshape(source_shape)
    actual_image, actual_label = map(
        ops.convert_to_numpy, augment(image, label, patch_key=(5, 0, 0))
    )
    source_center = (np.array(source_shape) - 1) / 2
    patch_center = (np.array(patch) - 1) / 2
    target_grid = np.moveaxis(np.indices(patch), 0, -1)
    factors = np.full(len(patch), scale)
    if ignored_axis is not None:
        factors[ignored_axis] = 1
    expected_grid = source_center + factors * (target_grid - patch_center)
    np.testing.assert_allclose(actual_image, expected_grid, atol=2e-5, rtol=0)
    nearest_grid = np.floor(expected_grid + 0.5).astype(int)
    nearest_indices = tuple(np.moveaxis(nearest_grid, -1, 0))
    np.testing.assert_array_equal(actual_label, label[nearest_indices])


@pytest.mark.parametrize(
    ("shape", "target", "window"),
    [
        pytest.param((8, 7), (3, 4), np.s_[3:6, 1:5], id="2d"),
        pytest.param((6, 8, 7), (3, 3, 4), np.s_[2:5, 3:6, 1:5], id="3d"),
        pytest.param((8, 8), (4, 4), np.s_[2:6, 2:6], id="same-parity"),
    ],
)
def test_custom_center_crop_preserves_patch_alignment(shape, target, window):
    label = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    prior = label + 1
    augment = AugmentationPipeline(
        AugmentationConfig(prob_rotation=0, prob_scale=0, prob_mirror=0),
        patch_size=shape,
        jit_compile=False,
    )

    image_patch, label_patch, prior_patch = augment(
        label[..., None], label, patch_size=target, previous_stage=prior
    )

    np.testing.assert_array_equal(ops.convert_to_numpy(image_patch), label[window][..., None])
    np.testing.assert_array_equal(ops.convert_to_numpy(label_patch), label[window])
    np.testing.assert_array_equal(ops.convert_to_numpy(prior_patch), prior[window])


@pytest.mark.parametrize("shape", [(5, 5), (5, 5, 5)], ids=["2d", "3d"])
def test_label_warp_chooses_the_largest_membership_not_the_closest_corner(shape):
    rank = len(shape)
    label = np.full(shape, 1, dtype=np.int32)
    label[(1,) * rank] = 4
    config = AugmentationConfig(
        prob_rotation=0,
        prob_scale=1,
        prob_mirror=0,
        scale_range=(0.6, 0.6),
        prob_cascade_morphology=0,
        prob_cascade_component_removal=0,
    )
    augment = AugmentationPipeline(
        config,
        patch_size=shape,
        seed=12,
        cascade=True,
        label_ids=(1, 4),
        previous_stage_ids=(1, 4),
    )
    image, target, prior = map(
        ops.convert_to_numpy,
        augment(label[..., None], label, previous_stage=label, patch_key=(12, 0, 0)),
    )
    # The closest input voxel is label 4, but label 1 occupies the other corners.
    coordinate = (1,) * rank
    assert image[(*coordinate, 0)] > 1
    assert target[coordinate] == prior[coordinate] == 1
    nearest = AugmentationPipeline(config, patch_size=shape, seed=12)
    assert ops.convert_to_numpy(nearest(label[..., None], label)[1])[coordinate] == 4
    np.testing.assert_array_equal(prior, target)
    assert set(np.unique(target)) <= {0, 1, 4}


@pytest.mark.parametrize("shape", [(3, 3), (3, 3, 3)], ids=["2d", "3d"])
@pytest.mark.parametrize("label_ids", [(1,), (1, 4)], ids=["two-ids", "three-ids"])
@pytest.mark.parametrize("padding", [-1, 9], ids=["synthetic", "alternate"])
def test_label_warp_counts_padding_as_a_membership(shape, label_ids, padding):
    rank = len(shape)
    augment = AugmentationPipeline(
        AugmentationConfig(prob_rotation=1, prob_scale=0, prob_mirror=0, label_fill_value=padding),
        patch_size=shape,
        seed=12,
        jit_compile=False,
        label_ids=label_ids,
    )
    (affine,) = augment.transform.transforms
    labels = ops.ones((*shape, 1), dtype="float32")
    for offset, expected in ((-0.4, 1), (-0.5, 1), (-0.6, padding)):
        matrix = np.eye(rank + 1, dtype=np.float32)[None]
        matrix[0, 0, -1] = offset
        actual = ops.convert_to_numpy(
            affine._apply_tensor(labels, "label", ops.convert_to_tensor(matrix))
        )
        assert actual[(0,) + (1,) * (rank - 1) + (0,)] == expected


@pytest.mark.parametrize("shape", [(3, 3), (3, 3, 3)], ids=["2d", "3d"])
def test_label_warp_does_not_combine_padding_with_annotated_background(shape):
    rank = len(shape)
    labels = np.ones((*shape, 1), dtype=np.float32)
    labels[(0, 1, *((0,) * (rank - 2)), 0)] = 0
    matrix = np.eye(rank + 1, dtype=np.float32)[None]
    matrix[0, :2, -1] = (-0.3, 0.4)

    for fill, expected in ((-1, 1), (0, 0)):
        augment = AugmentationPipeline(
            AugmentationConfig(prob_rotation=1, prob_scale=0, prob_mirror=0, label_fill_value=fill),
            patch_size=shape,
            cascade=True,
            label_ids=(0, 1),
            previous_stage_ids=(0, 1),
        )
        (affine,) = augment.transform.transforms
        for key in ("label", "previous_stage"):
            warped = affine._apply_tensor(
                ops.convert_to_tensor(labels), key, ops.convert_to_tensor(matrix)
            )
            # At the first coordinate: foreground 0.42, background 0.28, padding 0.30.
            assert ops.convert_to_numpy(warped)[(0,) * (rank + 1)] == expected


@pytest.mark.parametrize("patch", [(8, 10), (4, 8, 10)], ids=["2d", "3d"])
def test_default_jax_augmentation_compiles_with_implicit_seed(patch):
    if keras.config.backend() != "jax":
        pytest.skip("Only JAX compiles nnU-Net augmentation by default.")
    augment = AugmentationPipeline(patch_size=patch)
    assert augment.transform.jit_compile
    label = np.zeros((*augment.initial_patch_size, 2), dtype=np.float32)
    label[(slice(1, -1),) * len(patch) + (0,)] = 1
    image = label[..., :1]
    for _ in range(2):
        image_out, label_out = augment(image, label, label_is_regions=True)
        assert image_out.shape == (*patch, 1)
        assert label_out.shape == (*patch, 2)
        assert set(np.unique(ops.convert_to_numpy(label_out))) <= {0.0, 1.0}


def test_patch_key_changes_draws_without_advancing_the_unkeyed_stream():
    config = AugmentationConfig(prob_rotation=1, prob_scale=0, prob_mirror=0)
    augment, reference = [
        AugmentationPipeline(config, patch_size=(8, 10), seed=12) for _ in range(2)
    ]
    shape = (*augment.initial_patch_size, 1)
    image = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    label = (image % 3 == 0).astype(np.int32)

    def draw(patch_key):
        return tuple(map(ops.convert_to_numpy, augment(image, label, patch_key=patch_key)))

    first = draw((12, 0, 0))
    assert not np.array_equal(first[0], draw((12, 1, 0))[0])
    assert not np.array_equal(first[0], draw((12, 0, 1))[0])
    for actual, expected in zip(draw((12, 0, 0)), first, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(augment(image, label), reference(image, label), strict=True):
        np.testing.assert_array_equal(ops.convert_to_numpy(actual), ops.convert_to_numpy(expected))


def test_jax_augmentation_keeps_rng_on_the_patch_device():
    if keras.config.backend() != "jax":
        pytest.skip("Only JAX compiles nnU-Net augmentation by default.")
    import jax

    cpu = jax.devices("cpu")[0]
    other = next((device for device in jax.devices() if device != cpu), None)
    if other is None:
        pytest.skip("Requires one other device to check RNG placement.")
    with jax.default_device(other):
        augment = AugmentationPipeline(patch_size=(8, 10), seed=12)
    gate, *flips = augment.transform.transforms
    for transform in (gate, *gate.transforms, *flips):
        assert transform.seed_generator.state.value.device == cpu


def test_intensity_recipe_has_upstream_order_and_preserves_thick_axis():
    augment = AugmentationPipeline(
        AugmentationConfig(intensity_augmentation=True),
        patch_size=(3, 12, 14),
        spacing=(5, 1, 1),
        seed=12,
        jit_compile=False,
    )
    assert all(
        type(transform).__name__ != "RandomFlip" for transform in augment.transform.transforms
    )
    stages = augment.intensity_recipe["stages"]
    assert [stage["transform"] for stage in stages] == [
        "gaussian_noise",
        "gaussian_blur",
        "brightness",
        "contrast",
        "low_resolution",
        "inverted_gamma",
        "gamma",
    ]
    assert [stage["prob"] for stage in stages] == [0.1, 0.2, 0.15, 0.15, 0.25, 0.1, 0.3]
    assert stages[4]["ignore_axes"] == (0,)
    assert stages[5]["invert_image"] and not stages[6]["invert_image"]
    assert stages[5]["retain_stats"] and stages[6]["retain_stats"]


@pytest.mark.parametrize("noise_range", [(0.05, 0.05), (0.01, 0.1)], ids=["fixed", "sampled"])
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_patch_noise_draws_only_when_active_without_changing_seeded_output(
    monkeypatch, noise_range, jit
):
    is_jax = keras.config.backend() == "jax"
    if jit and not is_jax:
        pytest.skip("Only JAX compiles nnU-Net augmentation by default.")
    if is_jax:
        import jax

    class UnconditionalNoise(RandomPatchGaussianNoise):
        def apply(self, bundle):
            image = bundle["image"]
            active = self.sample_should_apply()
            low, high = self.stddev_range
            stddev = low if low == high else self.random_uniform(shape=(), minval=low, maxval=high)
            noise = self.random_normal(shape=ops.shape(image), dtype=ops.dtype(image))
            bundle["image"] = ops.where(active, image + stddev * noise, image)
            return bundle

    reference_stage = UnconditionalNoise(noise_range, prob=0.4, seed=5)
    reference = Compose([reference_stage], jit_compile=jit)
    stage = RandomPatchGaussianNoise(noise_range, prob=0.4, seed=5)
    result = Compose([stage], jit_compile=jit)
    image = np.linspace(-2, 2, 4 * 8 * 10 * 3, dtype=np.float32).reshape(4, 8, 10, 3)
    draws = []
    changed = []
    original = stage.random_normal

    def track(**kwargs):
        noise = original(**kwargs)
        if is_jax:
            jax.debug.callback(lambda _: draws.append(1), noise.reshape(-1)[0])
        else:
            draws.append(1)
        return noise

    monkeypatch.setattr(stage, "random_normal", track)
    for _ in range(16):
        expected = ops.convert_to_numpy(reference({"image": image})["image"])
        actual = ops.convert_to_numpy(result({"image": image})["image"])
        applied = not np.array_equal(expected, image)
        changed.append(applied)
        if applied and is_jax and not jit:
            # JAX lowers cond as a graph even in eager mode and can fuse multiply-add.
            np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-6)
        else:
            np.testing.assert_array_equal(actual, expected)
    if is_jax:
        jax.effects_barrier()
    assert any(changed) and not all(changed)
    assert len(draws) == sum(changed)
    np.testing.assert_array_equal(
        ops.convert_to_numpy(stage.seed_generator.state),
        ops.convert_to_numpy(reference_stage.seed_generator.state),
    )


@pytest.mark.parametrize(("layout", "patch"), [("HWC", (8, 10)), ("DHWC", (4, 8, 10))])
@pytest.mark.parametrize(
    ("name", "reference_type", "correction"),
    [
        pytest.param("gamma", RandomGamma, "_adjust_gamma", id="gamma"),
        pytest.param("inverted_gamma", RandomGamma, "_adjust_gamma", id="inverted"),
        pytest.param("contrast", RandomContrast, "_adjust_contrast", id="contrast"),
    ],
)
def test_patch_intensity_only_corrects_active_patches(
    monkeypatch, layout, patch, name, reference_type, correction
):
    jit = keras.config.backend() == "jax"
    if jit:
        import jax

    config = AugmentationConfig(intensity_augmentation=True, **{f"prob_{name}": 0.4})
    stages, metadata = image_transforms(config, layout, (), seed=5)
    stage, options = next(
        (stage, info)
        for stage, info in zip(stages, metadata, strict=True)
        if info["transform"] == name
    )
    reference_stage = reference_type(
        "image",
        input_layout=layout,
        seed=stage.seed,
        **{key: value for key, value in options.items() if key != "transform"},
    )
    reference = Compose([reference_stage], jit_compile=jit)
    result = Compose([stage], jit_compile=jit)
    image = np.random.default_rng(7).normal(size=(*patch, 3)).astype(np.float32)
    image[..., -1] = -1.0
    label = (image[..., :1] > 0).astype(np.int32)
    executed = []
    original = getattr(stage, correction)

    def track(tensor, parameter):
        adjusted = original(tensor, parameter)
        if jit:
            jax.debug.callback(lambda _: executed.append(1), parameter.reshape(-1)[0])
        else:
            executed.append(1)
        return adjusted

    monkeypatch.setattr(stage, correction, track)
    changed = 0
    for _ in range(16):
        data = {"image": image, "label": label}
        expected = ops.convert_to_numpy(reference(data)["image"])
        actual = result(data)
        changed += not np.array_equal(expected, image)
        np.testing.assert_array_equal(ops.convert_to_numpy(actual["image"]), expected)
        np.testing.assert_array_equal(ops.convert_to_numpy(actual["label"]), label)
    if jit:
        jax.effects_barrier()
    assert 0 < changed < 16
    assert len(executed) == changed
    np.testing.assert_array_equal(
        ops.convert_to_numpy(stage.seed_generator.state),
        ops.convert_to_numpy(reference_stage.seed_generator.state),
    )


@pytest.mark.parametrize("cascade", [False, True])
def test_final_patch_intensity_only_then_joint_mirror(cascade):
    config = AugmentationConfig(
        intensity_augmentation=True,
        prob_rotation=0,
        prob_scale=0,
        prob_mirror=1,
        mirror_axes=(2,),
        prob_noise=0,
        prob_blur=0,
        prob_brightness=0,
        prob_contrast=1,
        prob_low_resolution=0,
        prob_inverted_gamma=0,
        prob_gamma=0,
    )
    augment = AugmentationPipeline(
        config, patch_size=(2, 4, 5), seed=7, jit_compile=False, cascade=cascade
    )
    contrast, mirror = augment.patch_transform.transforms
    contrast.factor_range = (0.5, 0.5)
    label = (np.arange(4 * 6 * 8) % 3).reshape(4, 6, 8).astype(np.int32)
    image = label[..., None].astype(np.float32)
    image[..., 0] += 1000
    window = np.s_[1:3, 1:5, 2:7]
    image[window] -= 1000
    prior = (label == 2).astype(np.int32) if cascade else None
    image_out, label_out, *prior_out = map(
        ops.convert_to_numpy, augment(image, label, previous_stage=prior)
    )
    cropped = image[window]
    expected = (cropped + cropped.mean()) * 0.5
    np.testing.assert_allclose(image_out, np.flip(expected, axis=2), atol=1e-6)
    np.testing.assert_array_equal(label_out, np.flip(label[window], axis=2))
    if cascade:
        np.testing.assert_array_equal(prior_out[0], np.flip(prior[window], axis=2))


@pytest.mark.parametrize("patch", [(8, 10), (4, 8, 10)], ids=["2d", "3d"])
def test_full_intensity_recipe_replays_on_selected_backend(patch):
    config = AugmentationConfig(
        intensity_augmentation=True,
        prob_rotation=0,
        prob_scale=0,
        prob_mirror=0,
        prob_noise=1,
        prob_blur=1,
        prob_brightness=1,
        prob_contrast=1,
        prob_low_resolution=1,
        prob_inverted_gamma=1,
        prob_gamma=1,
    )
    first, second = [AugmentationPipeline(config, patch_size=patch, seed=5) for _ in range(2)]
    assert first.patch_transform.jit_compile == (keras.config.backend() == "jax")
    image = np.random.default_rng(14).normal(size=(*patch, 3)).astype(np.float32)
    label = (image > 0).astype(np.float32)
    results = []
    for _ in range(2):
        a, target = map(ops.convert_to_numpy, first(image, label, label_is_regions=True))
        b = ops.convert_to_numpy(second(image, label, label_is_regions=True)[0])
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(target, label)
        assert a.shape == image.shape and np.isfinite(a).all()
        results.append(a)
    assert not np.array_equal(*results)


def test_mask_is_mirrored_and_applied_only_to_selected_modalities_and_not_targets():
    config = AugmentationConfig(
        intensity_augmentation=True,
        prob_rotation=0,
        prob_scale=0,
        prob_mirror=1,
        mirror_axes=(1,),
        prob_noise=0,
        prob_blur=0,
        prob_brightness=0,
        prob_contrast=0,
        prob_low_resolution=0,
        prob_inverted_gamma=0,
        prob_gamma=0,
    )
    augment = AugmentationPipeline(
        config,
        patch_size=(2, 4),
        normalization_mask_channels=(0,),
        seed=7,
        jit_compile=False,
    )
    image = np.ones((2, 4, 2), dtype=np.float32) * 5
    mask = np.array([[False, True, True, False], [True, False, False, False]])
    labels = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int32)
    image_out, label_out = map(
        ops.convert_to_numpy, augment(image, labels, normalization_mask=mask)
    )
    np.testing.assert_array_equal(image_out[..., 0], 5 * mask[:, ::-1])
    np.testing.assert_array_equal(image_out[..., 1], image[..., 1])
    np.testing.assert_array_equal(label_out, labels[:, ::-1])
