import pytest

from benchmarks import kaggle_ct_cascade, nnunet_ct_cascade
from medicai.trainers.nnunet.training.specs import clone_callbacks
from medicai.trainers.nnunet.utils.config import NetworkConfig, nnUNetPlan


@pytest.mark.unit
def test_capacity_probe_leaves_saved_plan_unmodified():
    def network():
        return NetworkConfig(
            n_classes=2, patch_size=[80, 192, 160], batch_size=2, base_filters=32, max_filters=320
        )

    plan = nnUNetPlan(
        dataset_name="CT",
        network_type="3d_cascade",
        use_cascade=True,
        plan_3d_lowres=network(),
        plan_3d_fullres=network(),
        plan_3d_cascade_fullres=network(),
    )
    initial = plan.to_dict()
    nnunet_ct_cascade._configure_plan(plan, native_patch=True, planned=True)
    assert plan.to_dict() == initial


@pytest.mark.unit
def test_capacity_fit_records_epochs_after_pipeline_callback_cloning():
    class Pipeline:
        configuration = "3d_lowres"

        def train(self, *, epochs, callbacks, **kwargs):
            assert epochs == 3
            (timer,) = clone_callbacks(callbacks)
            for epoch in range(epochs):
                timer.on_epoch_begin(epoch)
                timer.on_epoch_end(epoch)
            return {"loss": [1.0] * epochs, "val_loss": [1.0] * epochs}

    result = nnunet_ct_cascade._train_fold(Pipeline(), 0, None, planned=True)
    assert result["steps_per_epoch"] == 4
    assert len(result["epoch_wall_seconds"]) == 3


@pytest.mark.unit
def test_kaggle_gpu_memory_query_is_optional(monkeypatch):
    monkeypatch.setattr(kaggle_ct_cascade.subprocess, "check_output", lambda *a, **k: "123\n")
    assert kaggle_ct_cascade._gpu_memory() == 123
    monkeypatch.setattr(kaggle_ct_cascade.subprocess, "check_output", lambda *a, **k: "N/A\n")
    assert kaggle_ct_cascade._gpu_memory() is None
