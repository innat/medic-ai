from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_full_fit import (
    FitProgress,
    arm_pipeline,
    prepare_cohort,
)
from medicai.trainers.nnunet import PerFoldFactory
from medicai.trainers.nnunet.preprocessing import hash_source_file
from medicai.trainers.nnunet.training.specs import clone_callbacks
from medicai.trainers.nnunet.utils.config import nnUNetPlan


@pytest.mark.unit
def test_full_fit_arms_share_a_volumetric_cache_but_keep_separate_plans(tmp_path):
    report = prepare_cohort(tmp_path, "2d", smoke=True)
    current, a = arm_pipeline(tmp_path, "2d_current", smoke=True)
    adjusted, b = arm_pipeline(tmp_path, "2d_final_head", smoke=True)

    assert current.manifest_file == adjusted.manifest_file
    assert current.fingerprint_path == adjusted.fingerprint_path
    assert current.preprocessed_dir == adjusted.preprocessed_dir
    assert current.plan_path != adjusted.plan_path
    assert current.output_path != adjusted.output_path
    assert a["shared_input_sha256"] == b["shared_input_sha256"] == report["shared_input_sha256"]
    assert [a["network"]["batch_size"], b["network"]["batch_size"]] == [2, 3]
    for pipeline in (current, adjusted):
        plan = nnUNetPlan.from_json(pipeline.plan_path)
        assert len(plan.transpose_forward) == 3
        assert plan.plan_2d.deep_supervision
        assert plan.plan_3d_lowres is None
    for case_id, digest in report["cache_sha256"].items():
        assert hash_source_file(current.preprocessed_dir / "2d" / f"{case_id}.npz") == digest


@pytest.mark.unit
def test_cloned_fit_observer_reports_batch_and_update_counts_to_the_caller():
    rows = []
    (observer,) = clone_callbacks([PerFoldFactory(lambda: FitProgress(rows))])
    optimizer = SimpleNamespace(iterations=np.array(4))
    observer.set_model(SimpleNamespace(optimizer=optimizer))
    observer.on_epoch_begin(0)
    observer.on_train_batch_end(0)
    observer.on_train_batch_end(1)
    optimizer.iterations = np.array(5)
    observer.on_epoch_end(0, {"loss": 0.8, "val_loss": 1.0})

    assert rows[0]["batches"] == 2
    assert rows[0]["optimizer_updates"] == 1
