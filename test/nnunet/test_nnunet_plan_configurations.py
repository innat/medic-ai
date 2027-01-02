import math

import pytest

from medicai.trainers.nnunet import nnUNetPipeline
from medicai.trainers.nnunet.planning import planners
from medicai.trainers.nnunet.planning.activation_budget import (
    conv_activation_budget,
    count_conv_activations,
)
from medicai.trainers.nnunet.transforms.augmentation import AugmentationConfig
from medicai.trainers.nnunet.utils.config import (
    DatasetFingerprint,
    NetworkConfig,
    TrainingConfig,
    nnUNetPlan,
)


def _plan(selected_configuration="2d"):
    return nnUNetPlan(
        network_type="2d",
        plan_2d=NetworkConfig(spatial_dims=2, patch_size=[128, 128]),
        selected_configuration=selected_configuration,
    )


def test_plan_exposes_available_configurations_by_name():
    plan = _plan()

    assert plan.configurations == {"2d": plan.plan_2d}
    assert plan.get_configuration("2d") is plan.plan_2d


def test_plan_rejects_unknown_configuration_with_available_choices():
    plan = _plan()

    with pytest.raises(ValueError, match="available configurations: 2d"):
        plan.get_configuration("3d_fullres")


@pytest.mark.unit
def test_plan_round_trip_omits_inert_network_fields(tmp_path):
    plan = _plan()
    plan.plan_2d = NetworkConfig(
        spatial_dims=2,
        patch_size=[16, 16],
        n_pooling=1,
        pool_op_kernel_sizes=[[2, 2]],
        conv_kernel_sizes=[[1, 3], [3, 3]],
    )
    path = tmp_path / "nnunet_plans.json"
    plan.to_json(path)

    config = nnUNetPlan.from_json(path).get_configuration("2d").to_dict()
    assert {"kernel_size", "conv_per_stage"}.isdisjoint(config)
    assert config["conv_kernel_sizes"] == [[1, 3], [3, 3]]


@pytest.mark.unit
def test_training_config_round_trip_omits_inert_training_fields(tmp_path):
    config = TrainingConfig(lr=0.002, iters_per_epoch=5)
    path = tmp_path / "training_config.json"
    config.to_json(path)

    saved = TrainingConfig.from_json(path).to_dict()
    assert {"optimizer", "ds_loss_weights", "val_every_n_epochs"}.isdisjoint(saved)
    assert not any(key.startswith("do_") for key in saved)
    assert saved["lr"] == 0.002
    assert saved["iters_per_epoch"] == 5


@pytest.mark.unit
def test_augmentation_config_does_not_offer_elastic_controls():
    assert {"prob_elastic", "elastic_alpha", "elastic_sigma"}.isdisjoint(vars(AugmentationConfig()))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("shape", "spacing", "task", "outputs", "patch_2d", "patch_3d", "last_stride"),
    [
        ([135, 173, 134], [1, 1, 1], "region_based", 3, [192, 160], [128, 160, 112], [2, 2, 1]),
        (
            [20, 320, 320],
            [3.6, 0.625, 0.625],
            "multi_class",
            3,
            [320, 320],
            [20, 320, 256],
            [1, 2, 2],
        ),
    ],
    ids=["isotropic-brats", "thick-slice-prostate"],
)
def test_plain_planner_matches_upstream_patch_topology(
    shape, spacing, task, outputs, patch_2d, patch_3d, last_stride
):
    fingerprint = DatasetFingerprint(
        n_cases=3,
        sizes=[shape] * 3,
        spacings=[spacing] * 3,
        median_size=shape,
        median_spacing=spacing,
        task_type=task,
        output_channels=outputs,
    )
    plan = planners.nnUNetPlanner(fingerprint).plan()

    assert plan.image_resampling == "cubic_spline"
    assert plan.plan_2d.patch_size == patch_2d
    assert plan.plan_2d.max_filters == 512
    assert plan.plan_3d_fullres.patch_size == patch_3d
    assert plan.plan_3d_fullres.pool_op_kernel_sizes[-1] == last_stride
    assert plan.plan_3d_fullres.n_classes == outputs


def test_saved_selection_is_restored_by_a_new_pipeline_instance(tmp_path):
    plan = _plan()
    plan.to_json(tmp_path / "nnunet_plans.json")
    loaded_plan = nnUNetPlan.from_json(tmp_path / "nnunet_plans.json")
    pipeline = nnUNetPipeline(input_path=tmp_path)

    pipeline._sync_configuration(loaded_plan)

    assert pipeline.configuration == "2d"


@pytest.mark.unit
def test_variable_spacing_ct_plans_same_cascade_as_upstream():
    # Cropped shapes and header spacings from the ten-case MSD Lung audit.
    scans = [
        (112, 2.5, 0.78125),
        (129, 2.5, 0.769531),
        (125, 2.5, 0.732422),
        (115, 2.478261, 0.603516),
        (126, 2.5, 0.78125),
        (125, 2.5, 0.78125),
        (128, 2.5, 0.726562),
        (155, 2.5, 0.78125),
        (211, 1.244076, 0.859375),
        (218, 1.244266, 0.820312),
    ]
    fingerprint = DatasetFingerprint(
        n_cases=len(scans),
        sizes=[[depth, 512, 512] for depth, _, _ in scans],
        spacings=[[depth_step, in_plane, in_plane] for _, depth_step, in_plane in scans],
        median_size=[127, 512, 512],
        median_spacing=[2.5, 0.78125, 0.78125],
        modalities=["CT"],
        output_channels=2,
    )

    plan = planners.nnUNetPlanner(fingerprint).plan()

    assert plan.normalization_schemes == ["ct"]
    assert plan.target_spacing == pytest.approx([1.244247, 0.78125, 0.78125])
    assert plan.use_cascade
    assert plan.network_type == "3d_cascade"
    assert plan.plan_3d_lowres.target_spacing == pytest.approx([2.384106, 1.496956, 1.496956])
    assert plan.plan_3d_fullres.patch_size == plan.plan_3d_lowres.patch_size == [80, 192, 160]
    assert plan.plan_3d_fullres.batch_size == plan.plan_3d_lowres.batch_size == 2


@pytest.mark.parametrize("n_cases", [1, 3, 50])
def test_planner_caps_batch_coverage_by_volume_in_both_configurations(monkeypatch, n_cases):
    monkeypatch.setattr(planners, "conv_activation_budget", lambda *_: 1e15)
    shape = [65, 128, 128]
    spacing = [1.0, 1.0, 1.0]
    fingerprint = DatasetFingerprint(
        n_cases=n_cases,
        sizes=[shape] * n_cases,
        spacings=[spacing] * n_cases,
        median_size=shape,
        median_spacing=spacing,
    )
    plan = planners.nnUNetPlanner(fingerprint).plan()
    assert set(plan.configurations) == {"2d", "3d_fullres"}
    for config in plan.configurations.values():
        cap = round(0.05 * n_cases * math.prod(shape) / math.prod(config.patch_size))
        assert config.batch_size == max(2, min(256 if config.spatial_dims == 2 else 64, cap))


def test_planner_serializes_spacing_aware_topology(tmp_path, monkeypatch):
    monkeypatch.setattr(planners, "MAX_VOXELS_3D", 64**3)
    spacing = [1.0, 1.0, 4.0]
    shape = [128, 128, 128]
    fingerprint = DatasetFingerprint(
        n_cases=1, sizes=[shape], spacings=[spacing], median_size=shape, median_spacing=spacing
    )
    path = tmp_path / "plans.json"
    planners.nnUNetPlanner(fingerprint).plan(path)
    plan = nnUNetPlan.from_json(path)
    config = plan.plan_3d_fullres

    assert fingerprint.spacings == [spacing]
    assert plan.transpose_forward == [2, 0, 1]
    assert plan.transpose_backward == [1, 2, 0]
    assert plan.target_spacing == [4.0, 1.0, 1.0]
    assert plan.plan_2d.target_spacing == [1.0, 1.0]
    assert math.prod(config.patch_size) <= 64**3
    extents = [size * step for size, step in zip(config.patch_size, plan.target_spacing)]
    assert max(extents) / min(extents) <= 1.25
    assert config.pool_op_kernel_sizes[0] == [1, 2, 2]
    assert config.conv_kernel_sizes[0] == [1, 3, 3]
    assert config.conv_kernel_sizes[2:] == [[3, 3, 3]] * (config.n_pooling - 1)
    for axis, size in enumerate(config.patch_size):
        assert size % math.prod(stage[axis] for stage in config.pool_op_kernel_sizes) == 0


@pytest.mark.parametrize(
    "task_type,channels,activation",
    [("multi_class", 2, "softmax"), ("multi_class", 3, "softmax"), ("region_based", 3, "sigmoid")],
)
def test_planner_uses_task_activation_at_both_resolutions(
    monkeypatch, task_type, channels, activation
):
    monkeypatch.setattr(planners, "MAX_VOXELS_3D", 32**3)
    fingerprint = DatasetFingerprint(
        task_type=task_type,
        output_channels=channels,
        sizes=[[64] * 3],
        spacings=[[1.0] * 3],
        median_size=[64] * 3,
    )
    plan = planners.nnUNetPlanner(fingerprint).plan()

    assert set(plan.configurations) == {"2d", "3d_fullres", "3d_lowres"}
    assert all(config.output_activation == activation for config in plan.configurations.values())


def test_legacy_one_channel_plan_requires_a_new_run():
    with pytest.raises(ValueError, match=r"One-channel binary.*rerun plan\(\)"):
        nnUNetPlan(task_type="binary")


@pytest.mark.parametrize("thick_axis_size, expected", [(18, 2.0), (50, 6.0)])
def test_target_spacing_refinement_requires_spacing_and_shape_anisotropy(thick_axis_size, expected):
    shape = [100, 100, thick_axis_size]
    fingerprint = DatasetFingerprint(
        sizes=[shape] * 3,
        spacings=[[1.0, 1.0, z] for z in (1.0, 6.0, 6.0)],
        median_size=shape,
        median_spacing=[1.0, 1.0, 6.0],
        is_anisotropic=True,
    )
    assert planners.compute_target_spacing(fingerprint) == [1.0, 1.0, expected]


@pytest.mark.parametrize(
    ("shape", "spacing", "configuration"),
    [
        ([384, 384], [1.0, 1.0], "2d"),
        ([64, 256, 256], [4.0, 1.0, 1.0], "3d_fullres"),
    ],
    ids=["2d", "anisotropic-3d"],
)
def test_lower_planning_budget_reduces_patch_size(shape, spacing, configuration):
    fingerprint = DatasetFingerprint(
        spatial_dims=len(shape),
        n_cases=1,
        sizes=[shape],
        spacings=[spacing],
        median_size=shape,
        median_spacing=spacing,
    )
    standard = planners.nnUNetPlanner(fingerprint).plan().get_configuration(configuration)
    budget = planners.nnUNetPlanner(fingerprint, gpu_memory_gb=0.5).plan()
    compact = budget.get_configuration(configuration)

    assert math.prod(compact.patch_size) < math.prod(standard.patch_size)
    assert compact.batch_size == 2
    for size, strides in zip(compact.patch_size, zip(*compact.pool_op_kernel_sizes)):
        assert size % math.prod(strides) == 0
    cost = count_conv_activations(
        compact.patch_size,
        compact.pool_op_kernel_sizes,
        base_filters=compact.base_filters,
        max_filters=compact.max_filters,
        output_channels=compact.n_classes,
    )
    assert 2 * cost <= conv_activation_budget(len(shape), 0.5, True)


def test_activation_proxy_counts_encoder_decoder_and_supervision_heads():
    # The spatial grids contain 128, 32 and 16 cells and use 4, 8 and 8 channels.
    # The encoder contributes 1,792 elements; both decoder stages contribute 2,784.
    assert (
        count_conv_activations(
            (8, 16), [(2, 2), (1, 2)], base_filters=4, max_filters=8, output_channels=3
        )
        == 4576
    )


def test_btcv_lowres_patch_fits_upstream_reference_activation_budget():
    spacing = [3.0, 1.533201604269451, 1.533201604269451]
    patch, strides, _ = planners.plan_patch_topology(
        [140, 237, 237], spacing, 256**3, activation_limit=560_000_000, output_channels=14
    )
    assert patch == [96, 160, 160]
    assert planners.patch_activation_count(patch, strides, 14) == 557_702_400


def test_batch_uses_activation_headroom_when_dataset_coverage_allows_it():
    shape = [128, 128]
    spacing = [1.0, 1.0]
    fingerprint = DatasetFingerprint(
        spatial_dims=2,
        n_cases=2000,
        sizes=[shape] * 2000,
        spacings=[spacing] * 2000,
        median_size=shape,
        median_spacing=spacing,
    )
    full = planners.nnUNetPlanner(fingerprint, gpu_memory_gb=1.0).plan().plan_2d
    reduced = planners.nnUNetPlanner(fingerprint, gpu_memory_gb=0.5).plan().plan_2d
    fp32 = (
        planners.nnUNetPlanner(fingerprint, gpu_memory_gb=1.0, mixed_precision=False).plan().plan_2d
    )

    assert full.patch_size == reduced.patch_size == fp32.patch_size == shape
    assert full.batch_size > reduced.batch_size == fp32.batch_size > 2


def test_planner_rejects_budget_that_cannot_hold_two_minimum_patches():
    fingerprint = DatasetFingerprint(
        spatial_dims=2,
        n_cases=1,
        sizes=[[8, 8]],
        spacings=[[1.0, 1.0]],
        median_size=[8, 8],
        median_spacing=[1.0, 1.0],
    )
    with pytest.raises(ValueError, match="two minimum-sized patches"):
        planners.nnUNetPlanner(fingerprint, gpu_memory_gb=1e-7).plan()


@pytest.mark.parametrize(
    ("shape", "use_cascade"),
    [([32, 64, 64], False), ([33, 64, 64], False), ([64, 64, 64], True)],
    ids=["exactly-quarter", "insufficient-volume-reduction", "improves-coverage"],
)
def test_lowres_requires_patch_coverage_and_a_meaningful_volume_reduction(
    monkeypatch, tmp_path, shape, use_cascade
):
    monkeypatch.setattr(planners, "MAX_VOXELS_3D", 32**3)
    spacing = [1.0] * 3
    fingerprint = DatasetFingerprint(
        n_cases=1,
        sizes=[shape],
        spacings=[spacing],
        median_size=shape,
        median_spacing=spacing,
    )
    path = tmp_path / "plans.json"
    planners.nnUNetPlanner(fingerprint).plan(path)
    plan = nnUNetPlan.from_json(path)

    assert plan.use_cascade is use_cascade
    assert (plan.plan_3d_lowres is not None) is use_cascade
    assert math.prod(plan.plan_3d_fullres.patch_size) == 32**3
    if use_cascade:
        lowres = plan.plan_3d_lowres
        scale = math.prod(lowres.target_spacing)
        lowres_voxels = math.prod(shape) / scale
        assert scale >= 2
        assert math.prod(lowres.patch_size) / lowres_voxels >= 0.25
        assert 1.0 < lowres.target_spacing[0] < 2.0
        assert plan.network_type == "3d_cascade"


def test_single_slice_volume_gets_only_the_slice_wise_plan():
    fingerprint = DatasetFingerprint(
        sizes=[[1, 128, 128]],
        spacings=[[3.0, 1.0, 1.0]],
        median_size=[1, 128, 128],
        median_spacing=[3.0, 1.0, 1.0],
    )
    plan = planners.nnUNetPlanner(fingerprint).plan()

    assert list(plan.configurations) == ["2d"]
    assert plan.network_type == "2d"
    assert len(plan.transpose_forward) == 3  # The input is still a volume.


def test_lowres_coarsens_fine_axes_before_the_thick_slice_axis(monkeypatch):
    # Force enough coarsening to satisfy the cascade's twofold volume reduction.
    monkeypatch.setattr(planners, "MAX_VOXELS_3D", 128**3)
    shape = [64, 576, 576]
    spacing = [4.0, 1.0, 1.0]
    fingerprint = DatasetFingerprint(
        n_cases=1,
        sizes=[shape],
        spacings=[spacing],
        median_size=shape,
        median_spacing=spacing,
    )
    plan = planners.nnUNetPlanner(fingerprint).plan()

    assert plan.use_cascade
    assert plan.plan_3d_fullres.target_spacing == spacing
    depth, height, width = plan.plan_3d_lowres.target_spacing
    assert depth == 4.0
    assert 1.0 < height == width < 2.0
    assert height * width >= 2.0
