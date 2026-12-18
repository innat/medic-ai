import keras
import numpy as np
import pytest

from medicai.trainers.nnunet import NetworkContext, OutputSpec
from medicai.trainers.nnunet.data.sampling.dataset import nnUNetDataset
from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
from medicai.trainers.nnunet.planning.planners import _plan_patch_topology
from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig, nnUNetPlan


def _plan(*, n_classes=2, deep_supervision=True):
    config = NetworkConfig(
        spatial_dims=2,
        patch_size=[16, 16],
        n_pooling=2,
        base_filters=4,
        max_filters=8,
        pool_op_kernel_sizes=[[2, 2], [2, 2]],
        deep_supervision=deep_supervision,
        n_classes=n_classes,
        n_modalities=1,
    )
    return nnUNetPlan(
        network_type="2d",
        plan_2d=config,
        selected_configuration="2d",
    ), config


def _trainer(plan, config, tmp_path, trainer_class=nnUNetTrainer):
    trainer = trainer_class(
        model=build_unet_from_config(config),
        train_dataset=None,
        val_dataset=None,
        plan=plan,
        train_config=TrainingConfig(checkpoint_dir=str(tmp_path)),
        configuration="2d",
        auto_compile=False,
    )
    context = NetworkContext(plan=plan, plan_config=config, configuration="2d")
    trainer.model = trainer.create_network(context)
    return trainer


def test_default_network_output_spec_describes_deep_supervision(tmp_path):
    plan, config = _plan()
    trainer = _trainer(plan, config, tmp_path)

    output_spec = trainer.derive_output_spec()

    assert isinstance(output_spec, OutputSpec)
    assert output_spec.names == ("final", "aux_0")
    assert output_spec.channels == {"final": 2, "aux_0": 2}
    assert output_spec.scales["final"] == (1.0, 1.0)
    assert output_spec.scales["aux_0"] == (0.5, 0.5)
    assert output_spec.target_encoding == "categorical"


@pytest.mark.parametrize("deep_supervision", [True, False], ids=["deep-supervision", "single-head"])
def test_deep_supervision_output_structure_matches_validation(deep_supervision):
    _, config = _plan(deep_supervision=deep_supervision)
    model = build_unet_from_config(config)
    image = keras.ops.ones((1, 16, 16, 1))

    training_outputs = model(image, training=True)
    validation_outputs = model(image, training=False)

    if deep_supervision:
        assert tuple(training_outputs) == tuple(validation_outputs) == ("final", "aux_0")
        assert validation_outputs["final"].shape == (1, 16, 16, 2)
        assert validation_outputs["aux_0"].shape == (1, 8, 8, 2)
    else:
        assert training_outputs.shape == validation_outputs.shape == (1, 16, 16, 2)


def test_custom_network_hook_can_replace_the_default_network(tmp_path):
    plan, config = _plan(deep_supervision=False)

    class PointwiseTrainer(nnUNetTrainer):
        def create_network(self, network_context):
            inputs = keras.Input(shape=(*network_context.plan_config.patch_size, 1))
            outputs = keras.layers.Conv2D(
                network_context.plan_config.n_classes,
                kernel_size=1,
                activation="softmax",
            )(inputs)
            return keras.Model(inputs, outputs)

    trainer = _trainer(plan, config, tmp_path, PointwiseTrainer)
    output_spec = trainer.derive_output_spec()

    assert output_spec.names == ("final",)
    assert output_spec.channels["final"] == 2
    assert trainer.model.layers[-1].__class__.__name__ == "Conv2D"


def test_anisotropic_deep_supervision_matches_sampled_targets(tmp_path):
    patch, strides, kernels = _plan_patch_topology([12, 24, 24], [4.0, 1.0, 1.0], 12 * 24**2)
    config = NetworkConfig(
        patch_size=patch,
        n_pooling=len(strides),
        pool_op_kernel_sizes=strides,
        conv_kernel_sizes=kernels,
        base_filters=2,
        max_filters=8,
    )
    model = build_unet_from_config(config)
    loader = nnUNetDataset(
        [tmp_path / "case.npz"], 1, patch, None, TrainingConfig(), config
    )
    targets = loader._make_deep_supervision_targets(np.zeros((1, *patch, 1), dtype=np.int32))
    outputs = model(keras.ops.ones((1, *patch, 1)), training=False)

    assert model.conv_kernel_sizes == kernels
    assert len(targets) > 1
    assert {key: value.shape[:-1] for key, value in targets.items()} == {
        key: value.shape[:-1] for key, value in outputs.items()
    }


def test_trainer_recipe_preserves_constructor_options_for_runtime(tmp_path):
    plan, config = _plan(deep_supervision=False)

    class ConfiguredTrainer(nnUNetTrainer):
        def __init__(self, bottleneck_width):
            super().__init__()
            self.bottleneck_width = bottleneck_width

    recipe = ConfiguredTrainer(bottleneck_width=384)
    runtime = recipe.create_runtime(
        model=build_unet_from_config(config),
        train_dataset=None,
        val_dataset=None,
        plan=plan,
        train_config=TrainingConfig(checkpoint_dir=str(tmp_path)),
        configuration="2d",
    )

    assert runtime is not recipe
    assert runtime.bottleneck_width == 384
    assert runtime._recipe_mode is False


def test_output_spec_rejects_network_with_wrong_final_channels(tmp_path):
    plan, config = _plan(n_classes=2, deep_supervision=False)

    class WrongOutputTrainer(nnUNetTrainer):
        def create_network(self, network_context):
            inputs = keras.Input(shape=(*network_context.plan_config.patch_size, 1))
            outputs = keras.layers.Conv2D(3, kernel_size=1, activation="softmax")(inputs)
            return keras.Model(inputs, outputs)

    trainer = _trainer(plan, config, tmp_path, WrongOutputTrainer)

    with pytest.raises(ValueError, match="final output has 3 channels"):
        trainer.derive_output_spec()
