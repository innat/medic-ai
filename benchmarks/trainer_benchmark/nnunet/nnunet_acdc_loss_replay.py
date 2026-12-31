"""Isolate the ACDC objective on the exact same logits and labels in both engines."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .nnunet_acdc_frozen_fit import checksum_array, read_batch
from .nnunet_acdc_full_network_replay import error_stats
from .nnunet_acdc_long_fold import CONFIGURATION
from .nnunet_paired_acdc import DATASET, LABELS, write_json


def keras_value_and_gradient(
    loss: Callable, logits: np.ndarray, labels: np.ndarray, *, jit: bool
) -> tuple[float, np.ndarray]:
    """Differentiate only the input logits using the Keras training path."""
    import keras

    class Logits(keras.layers.Layer):
        def build(self, input_shape):
            self.logits = self.add_weight(shape=logits.shape, initializer="zeros", name="logits")

        def call(self, inputs):
            shape = (-1, *(1 for _ in logits.shape[1:]))
            return self.logits + 0 * keras.ops.reshape(inputs, shape)

    class GradientRecorder(keras.optimizers.SGD):
        def build(self, variables):
            if not self.built:
                super().build(variables)
                self.gradient = self.add_variable_from_reference(variables[0], name="gradient")

        def update_step(self, gradient, variable, learning_rate):
            self.assign(self.gradient, gradient)

    layer = Logits()
    x = keras.Input(shape=(1,), batch_size=logits.shape[0])
    model = keras.Model(x, layer(x))
    layer.logits.assign(logits)
    recorder = GradientRecorder(learning_rate=0.0)
    model.compile(optimizer=recorder, loss=loss, jit_compile=jit)
    loss_value = model.train_on_batch(np.zeros((logits.shape[0], 1), dtype=np.float32), labels)
    return float(loss_value), keras.ops.convert_to_numpy(recorder.gradient)


def torch_components(
    logits: np.ndarray, labels: np.ndarray, batch_dice: bool
) -> tuple[tuple[float, np.ndarray], tuple[float, np.ndarray]]:
    """Read the upstream Dice and CE components and their FP32 logit gradients."""
    import torch
    from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
    from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss

    objective = DC_and_CE_loss(
        dict(batch_dice=batch_dice, do_bg=False, smooth=1e-5, ddp=False),
        {},
        dice_class=MemoryEfficientSoftDiceLoss,
    )
    x = torch.tensor(logits, requires_grad=True)
    y = torch.from_numpy(labels).movedim(-1, 1)
    ce = objective.ce(x.movedim(-1, 1), y[:, 0])
    dc = 1 + objective.dc(x.movedim(-1, 1), y)

    def component(value):
        gradient = torch.autograd.grad(value, x)[0]
        return float(value.detach()), gradient.detach().numpy()

    return component(dc), component(ce)


def floor_summary(probabilities: np.ndarray, labels: np.ndarray, epsilon: float) -> dict:
    """Count only true-class probabilities below the CE floor, by class."""
    true_prob = np.take_along_axis(probabilities, labels, axis=-1)
    below = true_prob < epsilon
    counts = np.bincount(labels[below], minlength=len(LABELS))
    return {
        "minimum_true_probability": float(true_prob.min()),
        "voxel_count": int(true_prob.size),
        "clipped_voxels": int(below.sum()),
        "clipped_by_class": {key: int(counts[id_]) for key, id_ in LABELS.items()},
    }


def comparison(actual: tuple, expected: tuple) -> dict:
    """Separate scalar error from the raw, unweighted logit-gradient error."""
    return {
        "value": actual[0],
        "upstream_value": expected[0],
        "value_error": actual[0] - expected[0],
        "gradient": error_stats(actual[1], expected[1]),
    }


def compare_head(logits: np.ndarray, labels: np.ndarray, *, batch_dice: bool, jit: bool) -> dict:
    """Test native loss, the extracted Dice, clipped CE and a logits-CE control."""
    import keras
    from keras import ops

    from medicai.trainers.nnunet.training.objectives import nnUNetDiceCELoss

    if labels.shape != (*logits.shape[:-1], 1) or logits.shape[-1] != len(LABELS):
        raise ValueError("Expected aligned channel-last ACDC logits and sparse labels.")
    loss = nnUNetDiceCELoss("multi_class", len(LABELS), batch_dice=batch_dice)
    epsilon = keras.config.epsilon()

    def native(y, z):
        return loss(y, ops.softmax(z, axis=-1))

    def probability_ce(y, z):
        # Match the native loss's reduction and clipping exactly; ACDC has no ignored IDs.
        targets = ops.one_hot(ops.cast(y[..., 0], "int32"), len(LABELS), dtype="float32")
        return -ops.sum(
            targets * ops.log(ops.maximum(ops.softmax(z, axis=-1), epsilon))
        ) / ops.size(y)

    def logits_ce(y, z):
        return ops.mean(ops.sparse_categorical_crossentropy(y[..., 0], z, from_logits=True))

    upstream_dice, upstream_ce = torch_components(logits, labels, batch_dice)
    actual = keras_value_and_gradient(native, logits, labels, jit=jit)
    clipped = keras_value_and_gradient(probability_ce, logits, labels, jit=jit)
    stable = keras_value_and_gradient(logits_ce, logits, labels, jit=jit)
    medicai_dice = (actual[0] - clipped[0], actual[1] - clipped[1])
    reference = (upstream_dice[0] + upstream_ce[0], upstream_dice[1] + upstream_ce[1])
    candidate = (medicai_dice[0] + stable[0], medicai_dice[1] + stable[1])
    probabilities = ops.convert_to_numpy(ops.softmax(logits, axis=-1))
    return {
        "shape": list(logits.shape),
        "logits_sha256": checksum_array(logits),
        "probability_floor": {"epsilon": epsilon, **floor_summary(probabilities, labels, epsilon)},
        "native_compound": comparison(actual, reference),
        "dice": comparison(medicai_dice, upstream_dice),
        "probability_ce": comparison(clipped, upstream_ce),
        "logits_ce": comparison(stable, upstream_ce),
        "candidate_compound": comparison(candidate, reference),
    }


def weighted_comparison(heads: dict, weights: dict[str, float], mode: str) -> dict[str, Any]:
    """Compare the deep-supervision loss and gradient over disjoint logit tensors."""
    squared_delta = squared_reference = value_delta = 0.0
    for key, weight in weights.items():
        if weight == 0:
            continue
        values = heads[key][mode]
        gradient = values["gradient"]
        if not gradient["finite"]:
            return {"finite": False}
        value_delta += weight * values["value_error"]
        reference = gradient["reference_l2"]
        delta = reference * gradient["relative_l2"] if reference else gradient["actual_l2"]
        squared_delta += (weight * delta) ** 2
        squared_reference += (weight * reference) ** 2
    return {
        "finite": True,
        "value_error": value_delta,
        "gradient_relative_l2": (
            (squared_delta / squared_reference) ** 0.5 if squared_reference else None
        ),
    }


def replay(work: Path, *, jit: bool) -> dict:
    """Compare every head in both archived FP32 steps on the planned grids."""
    import keras
    import torch

    torch.set_num_threads(2)
    keras.mixed_precision.set_global_policy("float32")
    frozen = work / "frozen"
    upstream = work / "upstream"
    manifest = json.loads((frozen / "manifest.json").read_text())
    replay_index = json.loads((upstream / "replay.json").read_text())
    plans = json.loads((upstream / "cache" / DATASET / "nnUNetPlans.json").read_text())
    batch_dice = plans["configurations"][CONFIGURATION]["batch_dice"]
    weights = {name: 0.5**i for i, name in enumerate(manifest["contract"]["targets"])}
    if len(weights) > 1:
        weights[next(reversed(weights))] = 0
    weights = {name: weight / sum(weights.values()) for name, weight in weights.items()}
    steps = []
    for i, (record, reference) in enumerate(
        zip(manifest["batches"], replay_index["steps"], strict=True)
    ):
        if record["sha256"] != reference["input_sha256"]:
            raise ValueError("Logits and target batch identities differ.")
        _, targets = read_batch(frozen, record)
        heads = {}
        with np.load(upstream / reference["file"], allow_pickle=False) as arrays:
            for name, labels in targets.items():
                heads[name] = compare_head(
                    arrays[f"logits.{name}"], labels, batch_dice=batch_dice, jit=jit
                )
                keras.backend.clear_session()
                print(f"Compared step {i + 1} {name}", flush=True)
        steps.append(
            {
                "input_sha256": record["sha256"],
                "heads": heads,
                "weighted": {
                    mode: weighted_comparison(heads, weights, mode)
                    for mode in (
                        "native_compound",
                        "dice",
                        "probability_ce",
                        "logits_ce",
                        "candidate_compound",
                    )
                },
            }
        )
    return {
        "initial_digest": replay_index["initial_digest"],
        "runtime": keras.__version__,
        "backend": keras.config.backend(),
        "plan": manifest["network"],
        "batch_dice": batch_dice,
        "head_weights": weights,
        "steps": steps,
    }


def main() -> None:
    """Run on a workspace prepared by the full-network replay's upstream stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jit", action="store_true")
    args = parser.parse_args()
    write_json(args.output, replay(args.work, jit=args.jit))


if __name__ == "__main__":
    main()
