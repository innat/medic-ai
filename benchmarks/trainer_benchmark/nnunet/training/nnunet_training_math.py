"""Compare single-device nnU-Net training math on frozen logits and targets."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from packaging.version import Version

TASK_CHANNELS = {"binary": 2, "multi_class": 3, "region_based": 2}
IGNORE = 9
ATOL = 2e-6


def make_fixture(task: str, rank: int, ignored: bool) -> tuple[list, list, list]:
    """Create shared channel-last logits and targets with the required encodings."""
    rng = np.random.default_rng(71)
    logits, medicai_targets, upstream_targets = [], [], []
    for size in (8, 4, 2):
        spatial = (2, *(size,) * rank)
        ids = rng.integers(0, 2 if task == "binary" else 3, size=spatial + (1,))
        valid = rng.uniform(size=ids.shape) > 0.2 if ignored else np.ones_like(ids, dtype=bool)
        values = rng.normal(size=spatial + (TASK_CHANNELS[task],)).astype(np.float32)
        if task == "region_based":
            regions = np.concatenate((ids > 0, ids == 2), axis=-1)
            medicai_target = np.concatenate((regions, valid), axis=-1) if ignored else regions
            upstream_target = np.concatenate((regions, ~valid), axis=-1) if ignored else regions
        else:
            medicai_target = upstream_target = np.where(valid, ids, IGNORE)
        logits.append(values)
        medicai_targets.append(medicai_target)
        upstream_targets.append(np.moveaxis(upstream_target, -1, 1))
    return logits, medicai_targets, upstream_targets


def compare_case(task: str, rank: int, ignored: bool) -> dict:
    """Check deep-supervision losses, logit gradients, hard Dice, and active SGD updates."""
    import keras
    import torch
    from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss, DC_and_CE_loss
    from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
    from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss, get_tp_fp_fn_tn
    from torch.nn import functional as F

    from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
    from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig, nnUNetPlan

    if keras.config.backend() != "torch":
        raise ValueError("Run the fixed-logit audit with KERAS_BACKEND=torch.")
    logits, targets, upstream_targets = make_fixture(task, rank, ignored)
    configuration = "2d" if rank == 2 else "3d_fullres"
    region = task == "region_based"
    channels = TASK_CHANNELS[task]
    ignore = (IGNORE,) if ignored else ()
    network = NetworkConfig(spatial_dims=rank, n_pooling=3, n_classes=channels)
    trainer = nnUNetTrainer(
        model=keras.Sequential(),
        plan=nnUNetPlan(
            task_type="region_based" if region else "multi_class",
            ignore_class_ids=list(ignore),
            plan_2d=network if rank == 2 else None,
            plan_3d_fullres=network if rank == 3 else None,
        ),
        configuration=configuration,
        train_config=TrainingConfig(),
        auto_compile=False,
    )
    medicai_losses, weights = trainer.create_loss()
    if not region:
        medicai_losses = {
            name: loss.from_config({**loss.get_config(), "from_logits": True})
            for name, loss in medicai_losses.items()
        }
    reference_weights = (2 / 3, 1 / 3, 0.0)
    np.testing.assert_allclose(list(weights.values()), reference_weights, rtol=0, atol=ATOL)

    dice_args = dict(batch_dice=rank == 2, do_bg=region, smooth=1e-5, ddp=False)
    if region:
        reference_loss = DC_and_BCE_loss({}, dice_args, use_ignore_label=ignored)
    else:
        reference_loss = DC_and_CE_loss(
            dice_args,
            {},
            ignore_label=IGNORE if ignored else None,
            dice_class=MemoryEfficientSoftDiceLoss,
        )

    medicai_variables = [keras.Variable(x) for x in logits]
    reference_variables = [torch.tensor(x, requires_grad=True) for x in logits]
    predictions = [
        keras.ops.sigmoid(v.value) if region else keras.ops.softmax(v.value, axis=-1)
        for v in medicai_variables
    ]
    reference_logits = [v.movedim(-1, 1) for v in reference_variables]
    reference_labels = [torch.from_numpy(y) for y in upstream_targets]
    loss_inputs = predictions if region else [v.value for v in medicai_variables]
    losses = [loss(y, pred) for loss, y, pred in zip(medicai_losses.values(), targets, loss_inputs)]
    reference_losses = [reference_loss(x, y) for x, y in zip(reference_logits, reference_labels)]
    # MedicAI reports 1 - Dice; upstream reports -Dice. The offset has zero gradient.
    actual_values = [float(value.detach()) for value in losses]
    native_reference_values = [float(value.detach()) + 1 for value in reference_losses]
    reference_values = native_reference_values
    reference_bce_weight = 1
    if region and ignored and Version(version("nnunetv2")) >= Version("2.9.2"):
        # The current upstream baseline averages masked BCE over voxels and regions.
        # Match MedicAI's per-voxel scale only in the control, not in the native measurement.
        reference_bce_weight = channels
        reference_loss = DC_and_BCE_loss(
            {}, dice_args, weight_ce=reference_bce_weight, use_ignore_label=True
        )
        reference_values = [
            float(reference_loss(x, y).detach()) + 1
            for x, y in zip(reference_logits, reference_labels)
        ]
    np.testing.assert_allclose(actual_values, reference_values, rtol=0, atol=ATOL)

    total = sum(weight * value for weight, value in zip(weights.values(), losses))
    upstream_total = DeepSupervisionWrapper(reference_loss, reference_weights)(
        reference_logits, reference_labels
    )
    np.testing.assert_allclose(float(total.detach()), float(upstream_total.detach()) + 1, atol=ATOL)
    gradients = torch.autograd.grad(total, [v.value for v in medicai_variables])
    reference_gradients = torch.autograd.grad(
        upstream_total, reference_variables, allow_unused=True
    )
    active = [i for i, weight in enumerate(reference_weights) if weight]
    grad_max = 0.0
    for index, (gradient, reference) in enumerate(zip(gradients, reference_gradients)):
        if reference is None:
            assert index not in active
            reference = torch.zeros_like(gradient)
        np.testing.assert_allclose(gradient, reference, rtol=0, atol=ATOL)
        grad_max = max(grad_max, float((gradient - reference).abs().max()))

    (metric,) = trainer.create_metrics()
    metric.update_state(targets[0], predictions[0].detach())
    reference_label = reference_labels[0]
    if region:
        hard = reference_logits[0].detach().sigmoid() > 0.5
        mask = ~reference_label[:, -1:] if ignored else None
        if ignored:
            reference_label = reference_label[:, :-1]
    else:
        hard = F.one_hot(reference_logits[0].detach().argmax(1), channels)
        hard = hard.movedim(-1, 1)
        mask = reference_label != IGNORE if ignored else None
        if ignored:
            reference_label = torch.where(mask, reference_label, 0)
    axes = (0, *range(2, rank + 2))
    tp, fp, fn, _ = get_tp_fp_fn_tn(hard.float(), reference_label, axes=axes, mask=mask)
    denominator = 2 * tp + fp + fn
    present = denominator > 0
    if not region:
        present[0] = False
    reference_dice = (2 * tp[present] / denominator[present]).mean().item()
    dice = float(keras.ops.convert_to_numpy(metric.result()))
    np.testing.assert_allclose(dice, reference_dice, rtol=0, atol=ATOL)

    # Only active heads participate in both updates. The coarsest gradient is
    # verified above; this is not an audit of how Model.fit handles unused weights.
    optimizer = trainer._default_optimizer()
    reference_optimizer = torch.optim.SGD(
        [reference_variables[i] for i in active],
        lr=trainer.cfg.lr,
        momentum=trainer.cfg.momentum,
        nesterov=trainer.cfg.nesterov,
        weight_decay=trainer.cfg.weight_decay,
    )
    for i in active:
        reference_variables[i].grad = reference_gradients[i]
    torch.nn.utils.clip_grad_norm_([reference_variables[i] for i in active], 12.0)
    reference_optimizer.step()
    optimizer.apply_gradients((gradients[i], medicai_variables[i]) for i in active)
    step_max = 0.0
    for i in active:
        actual = medicai_variables[i].value.detach()
        expected = reference_variables[i].detach()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)
        step_max = max(step_max, float((actual - expected).abs().max()))

    return {
        "task": task,
        "configuration": configuration,
        "ignore_voxels": ignored,
        "deep_supervision_weights": list(weights.values()),
        "upstream_bce_weight_for_control": reference_bce_weight,
        "max_native_head_loss_error_after_offset": max(
            abs(a - b) for a, b in zip(actual_values, native_reference_values, strict=True)
        ),
        "max_head_loss_error_after_offset": max(
            abs(a - b) for a, b in zip(actual_values, reference_values)
        ),
        "max_logit_gradient_error": grad_max,
        "foreground_dice_error": abs(dice - reference_dice),
        "max_active_sgd_update_error": step_max,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    args = parser.parse_args()
    report = {
        "upstream_version": version("nnunetv2"),
        "absolute_tolerance": ATOL,
        "cases": [
            compare_case(task, rank, ignored)
            for task in TASK_CHANNELS
            for rank in (2, 3)
            for ignored in (False, True)
        ],
    }
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
