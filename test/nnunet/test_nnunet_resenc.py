"""Residual-encoder planning, model construction, and reconstruction."""

import json

import keras
import numpy as np
import pytest

from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
from medicai.trainers.nnunet.planning import planners
from medicai.trainers.nnunet.planning.activation_budget import _count_conv_activations
from medicai.trainers.nnunet.planning.planners import (
    nnUNetPlanner,
    nnUNetPlannerResEncL,
    nnUNetPlannerResEncM,
)
from medicai.trainers.nnunet.utils.config import DatasetFingerprint, NetworkConfig, nnUNetPlan


def test_residual_plans_use_different_reference_capacities_and_persist(tmp_path):
    shape = [256, 256, 256]
    spacing = [1.0] * 3
    fp = DatasetFingerprint(
        n_cases=1,
        sizes=[shape],
        spacings=[spacing],
        median_size=shape,
        median_spacing=spacing,
    )
    plain = nnUNetPlanner(fp).plan()
    medium = nnUNetPlannerResEncM(fp).plan()
    path = tmp_path / "large.json"
    large = nnUNetPlannerResEncL(fp).plan(path)

    assert "encoder_blocks_per_stage" not in plain.plan_3d_fullres.to_dict()
    assert medium.plan_3d_fullres.encoder_blocks_per_stage[:4] == [1, 3, 4, 6]
    assert large.plan_3d_fullres.encoder_blocks_per_stage[:4] == [1, 3, 4, 6]
    assert large.plan_3d_fullres.patch_size != medium.plan_3d_fullres.patch_size
    assert medium.plan_2d.max_filters == 512
    assert medium.plan_3d_fullres.max_filters == 320
    assert large.planner == "nnUNetPlannerResEncL"
    assert nnUNetPlan.from_json(path).to_dict() == large.to_dict()


def test_xl_preset_plans_a_larger_field_of_view_than_l(tmp_path):
    shape = [256, 256, 256]
    spacing = [1.0] * 3
    fp = DatasetFingerprint(
        n_cases=1,
        sizes=[shape],
        spacings=[spacing],
        median_size=shape,
        median_spacing=spacing,
    )
    large = nnUNetPlannerResEncL(fp).plan().plan_3d_fullres
    xl = planners.nnUNetPlannerResEncXL(fp)
    path = tmp_path / "xl.json"
    plan = xl.plan(path)

    assert xl.gpu_gb == 40.0
    assert plan.planner == "nnUNetPlannerResEncXL"
    assert np.prod(plan.plan_3d_fullres.patch_size) > np.prod(large.patch_size)
    assert plan.plan_3d_fullres.encoder_blocks_per_stage[:4] == [1, 3, 4, 6]
    assert nnUNetPlan.from_json(path).to_dict() == plan.to_dict()


@pytest.mark.parametrize("rank", [2, 3])
def test_residual_model_preserves_output_contract_and_round_trips(tmp_path, rank):
    shape = (8,) * rank
    config = NetworkConfig(
        spatial_dims=rank,
        patch_size=list(shape),
        n_pooling=2,
        base_filters=2,
        max_filters=8,
        n_classes=2,
        pool_op_kernel_sizes=[[2] * rank] * 2,
        conv_per_stage=1,
        encoder_blocks_per_stage=[1, 3, 4],
    )
    model = build_unet_from_config(config)
    inputs = keras.ops.ones((1, *shape, 1))
    outputs = model(inputs, training=False)
    assert [len(stage.blocks) for stage in model.encoder_blocks] == [3, 4]
    assert [block.name for block in model.encoder_blocks[0].blocks] == [
        "block_0",
        "block_1",
        "block_2",
    ]
    assert outputs["final"].shape == (1, *shape, 2)
    assert outputs["aux_0"].shape == (1, *(4,) * rank, 2)

    path = tmp_path / "residual.keras"
    model.save(path)
    rebuilt = keras.models.load_model(path)
    assert rebuilt.encoder_blocks_per_stage == [1, 3, 4]
    for key, expected in outputs.items():
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(rebuilt(inputs, training=False)[key]),
            keras.ops.convert_to_numpy(expected),
            atol=1e-6,
        )


def test_residual_activation_proxy_counts_blocks_shortcuts_stem_and_decoder():
    # Stage grids: 128, 32, 16; their respective channel counts are 4, 8, 8.
    # Stem, residual convolutions, both shortcuts, decoder and three-channel heads.
    expected = 512 + (1024 + 1536 + 1024) + (256 + 128) + (1024 + 512) + 480
    assert (
        _count_conv_activations(
            (8, 16),
            [(2, 2), (1, 2)],
            base_filters=4,
            max_filters=8,
            output_channels=3,
            encoder_blocks_per_stage=[1, 3, 4],
        )
        == expected
    )


@pytest.mark.integration
@pytest.mark.parametrize("planner_name", ["nnUNetPlannerResEncM", "nnUNetPlannerResEncXL"])
def test_pipeline_trains_and_reopens_resenc_checkpoint(tmp_path, monkeypatch, planner_name):
    pytest.importorskip("grain")
    monkeypatch.setattr(pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", 1)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_VALIDATION_STEPS", 1)
    cases = []
    image = np.arange(256, dtype=np.float32).reshape(16, 16) + 1
    label = (image > 80).astype(np.int32)
    for index in range(2):
        case_id = f"case_{index}"
        image_path, label_path = (
            tmp_path / f"{case_id}_image.npy",
            tmp_path / f"{case_id}_label.npy",
        )
        np.save(image_path, image + index)
        np.save(label_path, label)
        cases.append(CaseRecord(case_id, image_path, label_path, "HW"))
    task = TaskSpec("binary", ["MR"], {"background": 0, "foreground": 1})
    pipeline = nnUNetPipeline(tmp_path / "run")
    DatasetManifest(task=task, cases=cases).to_json(pipeline.manifest_file)
    plan = pipeline.plan(planner=planner_name)
    assert plan.planner == planner_name
    assert plan.plan_2d.encoder_blocks_per_stage == [1, 3, 4]
    # Small widths keep the integration check usable on all CPU backends.
    plan.plan_2d.base_filters, plan.plan_2d.max_filters = 2, 8
    plan.to_json(pipeline.plan_path)
    pipeline.preprocess(num_workers=1)
    pipeline.compile(jit_compile=False)
    history = pipeline.train(cross_validation=CrossValidationConfig(n_folds=2), epochs=1, verbose=0)
    assert np.isfinite(history["loss"]).all()

    reopened = nnUNetPipeline(pipeline.input_path)
    model = reopened.load_model(checkpoint="final")
    inputs = keras.ops.ones((1, 16, 16, 1))
    expected = pipeline._compiled_trainer.model(inputs, training=False)["final"]
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(model(inputs, training=False)["final"]),
        keras.ops.convert_to_numpy(expected),
        atol=1e-6,
    )
    (record,) = tuple(pipeline.output_path.rglob("training_run.json"))
    assert (
        json.loads(record.read_text())["architecture"]["family"] == "medicai_residual_encoder_unet"
    )
