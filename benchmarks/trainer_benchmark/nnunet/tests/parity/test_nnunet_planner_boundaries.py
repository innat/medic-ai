import json

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_boundaries import (
    Scenario,
    auxiliary_projection_elements,
    lowres_evidence,
    plan_medicai,
    save_json,
    sweep,
)


@pytest.mark.unit
def test_sweep_preserves_adjacent_inputs_when_planners_flip_at_different_sizes():
    def evaluate(scenario):
        depth = scenario.shape[0]
        return {
            "medicai": {"cascade": depth >= 14},
            "upstream": {"cascade": depth >= 17},
            "medicai_final_head": {"cascade": depth >= 17},
        }

    audit = sweep(
        (10, 20),
        lambda depth: Scenario((depth, 256, 256), (1.0, 1.0, 1.0)),
        evaluate,
        lambda report: (report["cascade"],),
        engines=("medicai", "upstream", "medicai_final_head"),
    )
    boundaries = [(b["lower"], b["upper"], b["engines"]) for b in audit["boundaries"]]
    assert boundaries == [(13, 14, ["medicai"]), (16, 17, ["upstream", "medicai_final_head"])]
    assert audit["samples"][14]["scenario"]["shape"] == (14, 256, 256)
    assert audit["samples"][14]["medicai"]["cascade"]
    assert not audit["samples"][14]["upstream"]["cascade"]


@pytest.mark.unit
def test_cascade_evidence_distinguishes_a_rejected_candidate_from_no_attempt():
    full = {"patch": [128, 128, 128], "spacing": [1, 1, 1]}
    configs = {"3d_fullres": full}
    no_attempt = lowres_evidence(configs, [256, 128, 256], [], keep=False)
    assert no_attempt["fullres_patch_coverage"] == 0.25
    assert no_attempt["lowres_decision"] == "not_attempted"
    candidates = [{"patch": [128, 128, 128], "spacing": [1.1, 1.1, 1.1]}]
    rejected = lowres_evidence(configs, [260, 128, 256], candidates, keep=False)
    assert rejected["fullres_patch_coverage"] < 0.25
    assert rejected["lowres_decision"] == "discarded"
    assert rejected["last_lowres_candidate"]["full_to_lowres_grid_volume_ratio"] == pytest.approx(
        1.1**3
    )
    with pytest.raises(ValueError, match="needs an observed candidate"):
        lowres_evidence(configs, [256, 128, 256], [], keep=True)


@pytest.mark.unit
def test_planner_report_serializes_native_numpy_metadata(tmp_path):
    target = tmp_path / "plan.json"
    save_json(target, {"batch": np.int64(2), "patch": np.array([128, 160, 160])})
    assert json.loads(target.read_text()) == {"batch": 2, "patch": [128, 160, 160]}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("patch_size", "num_strides", "extra"),
    [((128, 160, 160), 5, 1_404_000), ((320, 320), 6, 102_300), ((8, 8), 1, 0)],
    ids=["3d-plain", "2d-plain", "single-head"],
)
def test_auxiliary_projection_count_excludes_final_head_and_bottleneck(
    patch_size, num_strides, extra
):
    strides = [(2,) * len(patch_size)] * num_strides
    assert auxiliary_projection_elements(patch_size, strides, 3) == extra


@pytest.mark.unit
def test_final_head_only_benchmark_changes_estimate_without_changing_training_heads(monkeypatch):
    from medicai.trainers.nnunet.planning import planners

    original_estimate = planners.patch_activation_count
    original_plan = planners.plan_unet
    deep_supervision = []

    def record_config(*args, **kwargs):
        config = original_plan(*args, **kwargs)
        deep_supervision.append(config.deep_supervision)
        return config

    monkeypatch.setattr(planners, "plan_unet", record_config)
    scenario = Scenario((192, 256, 256), (1.0, 1.0, 1.0), 10.125)
    legacy = plan_medicai(scenario, "plain", final_head_only=False)
    current = plan_medicai(scenario, "plain")
    assert legacy["configurations"]["3d_fullres"]["patch"] == [112, 160, 160]
    assert current["configurations"]["3d_fullres"]["patch"] == [128, 160, 160]
    assert deep_supervision and all(deep_supervision)
    assert planners.patch_activation_count is original_estimate
    assert plan_medicai(scenario, "plain") == current
