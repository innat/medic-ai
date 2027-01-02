import json
from contextlib import nullcontext
from types import SimpleNamespace

import keras
import pytest

from medicai.trainers.nnunet import OutputSpec, PerFoldFactory, nnUNetPipeline
from medicai.trainers.nnunet.training.objectives import nnUNetDiceCELoss
from medicai.trainers.nnunet.training.optimizer import nnUNetSGD
from medicai.trainers.nnunet.training.specs import clone_callbacks, clone_compile_value
from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
from medicai.trainers.nnunet.training.validation import nnUNetForegroundDice
from medicai.trainers.nnunet.utils.config import nnUNetPlan


def test_registered_optimizer_is_cloned_for_a_new_fold():
    optimizer = keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)

    cloned = clone_compile_value(optimizer)

    assert cloned is not optimizer
    assert cloned.get_config() == optimizer.get_config()


@pytest.mark.parametrize(
    ("factory", "class_name", "saved_name"),
    [
        (nnUNetSGD, "nnUNetSGD", "_NNUNetSGD"),
        (
            lambda: nnUNetDiceCELoss("multi_class", 2, False),
            "nnUNetDiceCELoss",
            "_NNUNetDiceCELoss",
        ),
        (lambda: nnUNetForegroundDice("multi_class", 2), "nnUNetForegroundDice", "_ForegroundDice"),
    ],
)
def test_builtin_compile_objects_keep_saved_identifiers(factory, class_name, saved_name):
    obj = factory()
    cls = type(obj)
    assert cls.__name__ == class_name
    assert keras.saving.get_registered_object(f"medicai_nnunet>{saved_name}") is cls
    assert type(clone_compile_value(obj)) is cls
    assert nnUNetTrainer._json_safe(obj)["class"] == f"{cls.__module__}.{saved_name}"
    saved = keras.saving.serialize_keras_object(obj)
    saved["class_name"] = saved_name.removeprefix("_")
    assert type(keras.saving.deserialize_keras_object(saved)) is cls


def test_mixed_precision_optimizer_keeps_the_saved_inner_class_name():
    optimizer = keras.optimizers.LossScaleOptimizer(nnUNetSGD(name="nnunet_sgd"))
    saved = nnUNetTrainer._json_safe(optimizer)["config"]["inner_optimizer"]
    assert saved["registered_name"] == "medicai_nnunet>_NNUNetSGD"
    assert saved["class_name"] == "NNUNetSGD"
    assert type(keras.optimizers.deserialize(saved)) is nnUNetSGD


def test_per_fold_factory_creates_independent_custom_objects():
    created = []

    def factory():
        value = object()
        created.append(value)
        return value

    per_fold = PerFoldFactory(factory)
    first = clone_compile_value(per_fold)
    second = clone_compile_value(per_fold)

    assert first is not second
    assert created == [first, second]


def test_callbacks_are_not_reused_between_training_runs():
    callback = keras.callbacks.EarlyStopping(patience=2)

    cloned = clone_callbacks([callback])

    assert cloned[0] is not callback
    assert cloned[0].patience == callback.patience


@pytest.mark.parametrize(
    ("configuration", "plan_resampling", "saved_resampling", "compatible"),
    [
        ("2d", True, None, True),
        ("3d_fullres", False, None, True),
        ("3d_fullres", True, True, True),
        ("3d_fullres", True, None, False),
        ("3d_fullres", False, True, False),
    ],
    ids=["2d-unaffected", "old", "new", "old-checkpoint-new-plan", "new-checkpoint-old-plan"],
)
def test_checkpoint_provenance_requires_matching_resampling_policy(
    tmp_path, configuration, plan_resampling, saved_resampling, compatible
):
    checkpoint = tmp_path / "fold_0" / "best_model.weights.h5"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    output_spec = OutputSpec(
        names=("final",),
        scales={"final": (1.0, 1.0)},
        channels={"final": 2},
        activation="softmax",
        target_encoding="categorical",
    )
    trainer = SimpleNamespace(
        configuration=configuration,
        architecture={"family": "test"},
        output_spec=output_spec,
        _json_safe=nnUNetTrainer._json_safe,
    )
    plan = nnUNetPlan(
        dataset_name="demo", network_type=configuration, separate_coarse_axis=plan_resampling
    )
    identity = f"{type(trainer).__module__}.{type(trainer).__qualname__}"
    provenance = {
        "trainer": identity,
        "dataset": "demo",
        "network": configuration,
        "configuration": configuration,
        "fold": 0,
        "architecture": {"family": "test"},
        "output_spec": output_spec.to_dict(),
    }
    if saved_resampling is not None:
        provenance["separate_coarse_axis"] = saved_resampling
    with (checkpoint.parent / "training_run.json").open("w", encoding="utf-8") as stream:
        json.dump(provenance, stream)

    expectation = (
        nullcontext() if compatible else pytest.raises(ValueError, match="separate_coarse_axis")
    )
    with expectation:
        nnUNetPipeline._validate_checkpoint_provenance(
            checkpoint_path=checkpoint,
            trainer=trainer,
            plan=plan,
            fold=0,
        )

    if compatible:
        plan.label_aware_resampling = True
        with pytest.raises(ValueError, match="label_aware_resampling"):
            nnUNetPipeline._validate_checkpoint_provenance(
                checkpoint_path=checkpoint, trainer=trainer, plan=plan, fold=0
            )
        plan.label_aware_resampling = False
        plan.image_resampling = "cubic_spline"
        with pytest.raises(ValueError, match="image_resampling"):
            nnUNetPipeline._validate_checkpoint_provenance(
                checkpoint_path=checkpoint, trainer=trainer, plan=plan, fold=0
            )
        provenance["image_resampling"] = "cubic_spline"
        plan.normalization_version = 2
        (checkpoint.parent / "training_run.json").write_text(
            json.dumps(provenance), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="normalization_version"):
            nnUNetPipeline._validate_checkpoint_provenance(
                checkpoint_path=checkpoint,
                trainer=trainer,
                plan=plan,
                fold=0,
            )
        provenance["normalization_version"] = 2
        (checkpoint.parent / "training_run.json").write_text(
            json.dumps(provenance), encoding="utf-8"
        )
        nnUNetPipeline._validate_checkpoint_provenance(
            checkpoint_path=checkpoint, trainer=trainer, plan=plan, fold=0
        )


def test_checkpoint_provenance_rejects_trainer_mismatch(tmp_path):
    checkpoint = tmp_path / "fold_0" / "best_model.weights.h5"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    (checkpoint.parent / "training_run.json").write_text(
        json.dumps({"trainer": "different.Trainer"}),
        encoding="utf-8",
    )
    trainer = SimpleNamespace(
        configuration="2d",
        architecture={},
        output_spec=None,
        _json_safe=nnUNetTrainer._json_safe,
    )
    plan = SimpleNamespace(dataset_name="demo", network_type="2d")

    with pytest.raises(ValueError, match="trainer identity"):
        nnUNetPipeline._validate_checkpoint_provenance(
            checkpoint_path=checkpoint,
            trainer=trainer,
            plan=plan,
            fold=0,
        )
