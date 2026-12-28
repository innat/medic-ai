import json

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_planner_boundaries import (
    Scenario,
    lowres_evidence,
    save_json,
    sweep,
)


@pytest.mark.unit
def test_sweep_preserves_adjacent_inputs_when_planners_flip_at_different_sizes():
    def evaluate(scenario):
        depth = scenario.shape[0]
        return {"medicai": {"cascade": depth >= 14}, "upstream": {"cascade": depth >= 17}}

    audit = sweep(
        (10, 20),
        lambda depth: Scenario((depth, 256, 256), (1.0, 1.0, 1.0)),
        evaluate,
        lambda report: (report["cascade"],),
    )
    boundaries = [(b["lower"], b["upper"], b["engines"]) for b in audit["boundaries"]]
    assert boundaries == [(13, 14, ["medicai"]), (16, 17, ["upstream"])]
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
