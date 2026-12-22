import keras
import numpy as np
import pytest

from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig, nnUNetPlan


def _trainer(tmp_path, **config):
    model = keras.Sequential([keras.Input((2, 2, 1)), keras.layers.Conv2D(1, 1)])
    plan = nnUNetPlan(task_type="binary", plan_2d=NetworkConfig(n_classes=1))
    return nnUNetTrainer(
        model=model,
        plan=plan,
        train_config=TrainingConfig(checkpoint_dir=str(tmp_path), deep_supervision=False, **config),
        configuration="2d",
        auto_compile=False,
    )


@pytest.mark.parametrize(
    ("momentum", "nesterov"),
    [(0.0, False), (0.8, False), (0.99, True)],
    ids=["plain", "momentum", "nesterov"],
)
def test_default_sgd_matches_coupled_decay_and_unscaled_momentum(tmp_path, momentum, nesterov):
    decay = 0.15
    opt = _trainer(
        tmp_path, weight_decay=decay, momentum=momentum, nesterov=nesterov, use_ema=False
    )._default_optimizer()
    expected = [np.array([1.5, -0.75]), np.array([-1.0])]
    params = [keras.Variable(value, dtype="float32") for value in expected]
    buffers = [np.zeros_like(value) for value in expected]

    for lr, raw in (
        (0.01, ([18.0, -2.0], [-9.0])),
        (0.006, ([0.0, 0.0], [0.0])),
        (0.002, ([-1.0, 3.0], [2.0])),
    ):
        norm = np.linalg.norm(np.concatenate(raw))
        scale = 12.0 / norm if norm > 12.0 else 1.0
        for index, grad in enumerate(raw):
            direction = np.asarray(grad) * scale + decay * expected[index]
            if momentum:
                buffers[index] = momentum * buffers[index] + direction
                direction = direction + momentum * buffers[index] if nesterov else buffers[index]
            expected[index] -= lr * direction
        opt.learning_rate = lr
        gradients = [keras.ops.convert_to_tensor(grad, dtype="float32") for grad in raw]
        opt.apply_gradients(zip(gradients, params, strict=True))
        for param, reference in zip(params, expected, strict=True):
            np.testing.assert_allclose(keras.ops.convert_to_numpy(param), reference, atol=2e-7)


def test_default_optimizer_clips_gradients_and_does_not_use_ema(tmp_path):
    opt = _trainer(tmp_path)._default_optimizer()
    config = opt.get_config()
    assert config["learning_rate"] == pytest.approx(0.01)
    assert config["coupled_weight_decay"] == pytest.approx(3e-5)
    assert config["weight_decay"] is None
    assert config["momentum"] == 0.99
    assert config["nesterov"] is True
    assert config["global_clipnorm"] == 12.0
    assert config["use_ema"] is False
    clone = keras.optimizers.deserialize(keras.optimizers.serialize(opt))
    assert type(clone) is type(opt)
    assert clone.get_config() == config


@pytest.mark.parametrize("mode", ["default", "custom_optimizer", "custom_schedule"])
def test_poly_schedule_and_compile_overrides(tmp_path, monkeypatch, mode):
    trainer = _trainer(tmp_path, n_epochs=4)
    custom_opt = keras.optimizers.SGD(learning_rate=0.03) if mode == "custom_optimizer" else None
    custom_schedule = keras.callbacks.LearningRateScheduler(lambda epoch, _: 0.02 / (epoch + 1))
    options = {"optimizer": custom_opt} if custom_opt is not None else {}
    trainer.compile(jit_compile=False, **options)
    seen = []
    history = keras.callbacks.History()
    history.history = {"loss": []}

    def fit(*_, callbacks, **__):
        seen.extend(callbacks)
        return history

    monkeypatch.setattr(trainer.model, "fit", fit)
    monkeypatch.setattr(trainer, "_save_checkpoint", lambda _: None)
    trainer.run(callbacks=[custom_schedule] if mode == "custom_schedule" else [])

    assert not any(isinstance(callback, keras.callbacks.SwapEMAWeights) for callback in seen)
    schedules = [cb for cb in seen if isinstance(cb, keras.callbacks.LearningRateScheduler)]
    if mode == "default":
        (schedule,) = schedules
        for epoch in range(4):
            assert schedule.schedule(epoch, 0.0) == pytest.approx(0.01 * (1 - epoch / 4) ** 0.9)
    elif mode == "custom_optimizer":
        assert trainer.optimizer is custom_opt
        assert schedules == []
    else:
        assert schedules == [custom_schedule]
