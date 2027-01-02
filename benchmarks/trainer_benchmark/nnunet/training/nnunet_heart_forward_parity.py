"""Compare a plain U-Net stage by stage on a shared frozen MSD Heart patch."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import keras
import numpy as np

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_real_patch_parity import (
    crop_patch,
    load_cache,
    patch_center,
)
from benchmarks.trainer_benchmark.nnunet.training.nnunet_update_parity import upstream_counts
from medicai.trainers.nnunet import nnUNetPipeline
from medicai.trainers.nnunet.models.unet import UNet, make_filter_schedule
from medicai.trainers.nnunet.training.objectives import nnUNetDiceCELoss
from medicai.trainers.nnunet.training.optimizer import nnUNetSGD
from medicai.trainers.nnunet.training.validation import nnUNetForegroundDice
from medicai.trainers.nnunet.utils.config import TrainingConfig, nnUNetPlan

UpdateMode = Literal["trajectory", "shared_state", "shared_gradients"]


def compare_plain_forward(
    model: UNet,
    image: np.ndarray,
    target: np.ndarray | None = None,
    steps: int = 0,
    update_mode: UpdateMode = "trajectory",
) -> dict:
    """Load identical weights into both layouts and locate the first forward mismatch."""
    import torch
    from dynamic_network_architectures.architectures.unet import PlainConvUNet

    rank = model.spatial_dims
    nn = torch.nn
    torch.manual_seed(12345)
    reference = PlainConvUNet(
        input_channels=model.n_input_channels,
        n_stages=model.n_pooling + 1,
        features_per_stage=make_filter_schedule(
            model.base_filters, model.max_filters, model.n_pooling
        ),
        conv_op=nn.Conv2d if rank == 2 else nn.Conv3d,
        kernel_sizes=model.conv_kernel_sizes,
        strides=[(1,) * rank, *model.pool_op_kernel_sizes],
        n_conv_per_stage=2,
        num_classes=model.n_classes,
        n_conv_per_stage_decoder=2,
        conv_bias=True,
        norm_op=nn.InstanceNorm2d if rank == 2 else nn.InstanceNorm3d,
        norm_op_kwargs={"affine": True, "eps": 1e-5},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"negative_slope": model.negative_slope},
        deep_supervision=True,
    )
    model(image, training=False)
    weight_pairs = []
    kernel_layout = (*range(2, rank + 2), 1, 0)

    def copy_conv(layer, upstream):
        weight = upstream.weight.detach().numpy()
        # Conv and transposed conv both move their two feature axes to the end.
        layer.set_weights([weight.transpose(kernel_layout), upstream.bias.detach().numpy()])
        weight_pairs.extend(
            ((layer.kernel, upstream.weight, kernel_layout), (layer.bias, upstream.bias, None))
        )

    def copy_block(block, upstream):
        for unit, other in zip((block.conv1, block.conv2), upstream.convs, strict=True):
            copy_conv(unit.conv, other.conv)
            unit.norm.set_weights([value.detach().numpy() for value in other.norm.parameters()])
            weight_pairs.extend(
                (
                    (unit.norm.gamma, other.norm.weight, None),
                    (unit.norm.beta, other.norm.bias, None),
                )
            )

    encoders = (model.stem, *model.encoder_blocks)
    for block, upstream in zip(encoders, reference.encoder.stages, strict=True):
        copy_block(block, upstream[0])
    for i, block in enumerate(model.decoder_blocks):
        copy_conv(block.up_conv, reference.decoder.transpconvs[i])
        copy_block(block.double_conv, reference.decoder.stages[i])
        copy_conv(model.seg_heads[i].conv, reference.decoder.seg_layers[i])

    rows = {}

    def record(name, actual, expected):
        actual = keras.ops.convert_to_numpy(actual)
        expected = np.moveaxis(expected.detach().numpy(), 1, -1)
        atol = 1e-4 if name.startswith(("encoder_", "decoder_")) else 3e-5
        rows[name] = {
            "shape": actual.shape,
            "max_abs_error": float(np.max(np.abs(actual - expected))),
            "absolute_tolerance": atol,
            "match": bool(np.allclose(actual, expected, atol=atol, rtol=1e-5)),
        }

    with torch.no_grad():
        md = keras.ops.convert_to_tensor(image)
        up = torch.from_numpy(np.ascontiguousarray(np.moveaxis(image, -1, 1)))
        md_skips, up_skips = [], []
        for i, (block, upstream) in enumerate(zip(encoders, reference.encoder.stages, strict=True)):
            md = block(md, training=False)
            up = upstream(up)
            record(f"encoder_{i}", md, up)
            md_skips.append(md)
            up_skips.append(up)
        for i, block in enumerate(model.decoder_blocks):
            md = block(md, md_skips[-2 - i], training=False)
            up = reference.decoder.stages[i](
                torch.cat((reference.decoder.transpconvs[i](up), up_skips[-2 - i]), dim=1)
            )
            record(f"decoder_{i}", md, up)
            head = "final" if i == model.n_pooling - 1 else f"aux_{model.n_pooling - 2 - i}"
            record(
                head,
                model.seg_heads[i](md, return_logits=True),
                reference.decoder.seg_layers[i](up),
            )

    first = next((name for name, row in rows.items() if not row["match"]), None)
    return {
        "parameter_count": {
            "medicai": model.count_params(),
            "upstream": sum(value.numel() for value in reference.parameters()),
        },
        "stages": rows,
        "first_difference": first,
        "updates": (
            compare_updates(model, reference, image, target, rows, weight_pairs, steps, update_mode)
            if steps and target is not None and first is None
            else []
        ),
    }


def compare_updates(
    model: UNet,
    reference: Any,
    image: np.ndarray,
    target: np.ndarray,
    stages: dict,
    weight_pairs: list,
    steps: int,
    update_mode: UpdateMode,
) -> list[dict]:
    """Replay one frozen batch across successive poly-LR updates in float32."""
    import torch
    from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
    from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
    from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
    from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

    names = ("final", *(f"aux_{i}" for i in range(model.n_pooling - 1)))
    weights = [0.5**i for i in range(len(names))]
    if len(weights) > 1:
        weights[-1] = 0
    weights = [value / sum(weights) for value in weights]
    targets, upstream_targets = {}, []
    for name in names:
        stride = [
            size // out
            for size, out in zip(target.shape[1:-1], stages[name]["shape"][1:-1], strict=True)
        ]
        labels = target[
            (slice(None), *(slice(skip // 2, None, skip) for skip in stride), slice(None))
        ]
        targets[name] = labels
        upstream_targets.append(torch.from_numpy(np.ascontiguousarray(np.moveaxis(labels, -1, 1))))
    objective = nnUNetDiceCELoss("multi_class", 2, batch_dice=False)
    up_objective = DeepSupervisionWrapper(
        DC_and_CE_loss(
            dict(batch_dice=False, do_bg=False, smooth=1e-5, ddp=False),
            {},
            dice_class=MemoryEfficientSoftDiceLoss,
        ),
        weights,
    )
    cfg = TrainingConfig(n_epochs=steps)
    parameters = dict(lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov)
    up_optimizer = torch.optim.SGD(
        reference.parameters(), **parameters, weight_decay=cfg.weight_decay
    )
    schedule = PolyLRScheduler(up_optimizer, cfg.lr, cfg.n_epochs, exponent=cfg.poly_exp)
    md_optimizer = nnUNetSGD(
        learning_rate=cfg.lr,
        momentum=cfg.momentum,
        nesterov=cfg.nesterov,
        coupled_weight_decay=cfg.weight_decay,
        global_clipnorm=12.0,
    )
    model.compile(
        optimizer=md_optimizer,
        loss=dict.fromkeys(names, objective),
        loss_weights=dict(zip(names, weights, strict=True)),
        metrics={"final": [nnUNetForegroundDice("multi_class", 2)]},
        jit_compile=False,
    )
    md_optimizer.build(model.trainable_variables)
    momentum_slots = {
        id(variable): slot
        for variable, slot in zip(model.trainable_variables, md_optimizer.momentums, strict=True)
    }

    def aligned(value, axes):
        array = value.detach().numpy()
        return array if axes is None else array.transpose(axes)

    up_image = torch.from_numpy(np.ascontiguousarray(np.moveaxis(image, -1, 1)))
    report = []
    for step in range(steps):
        schedule.step(step)
        md_optimizer.learning_rate.assign(cfg.lr * (1.0 - step / cfg.n_epochs) ** cfg.poly_exp)
        if update_mode != "trajectory" and step:
            for variable, upstream, axes in weight_pairs:
                variable.assign(aligned(upstream, axes))
                buffer = up_optimizer.state.get(upstream, {}).get("momentum_buffer")
                slot = momentum_slots[id(variable)]
                slot.assign(0 * slot.value if buffer is None else aligned(buffer, axes))

        model.reset_metrics()
        actual = (
            model.test_on_batch(image, targets, return_dict=True)
            if update_mode == "shared_gradients"
            else model.train_on_batch(image, targets, return_dict=True)
        )
        up_optimizer.zero_grad(set_to_none=True)
        logits = reference(up_image)
        loss = up_objective(logits, upstream_targets)
        loss.backward()
        if update_mode == "shared_gradients":
            # Feed the same raw gradients to both optimizers, before clipping.
            md_optimizer.apply_gradients(
                (keras.ops.convert_to_tensor(aligned(upstream.grad, axes)), variable)
                for variable, upstream, axes in weight_pairs
                if upstream.grad is not None
            )
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(reference.parameters(), 12.0))
        up_optimizer.step()
        tp, denominator = upstream_counts(
            logits[0].detach(), upstream_targets[0], "multi_class", None, model.spatial_dims
        )
        weight_error = 0.0
        weight_path = None
        momentum_error = 0.0
        momentum_path = None
        for variable, upstream, axes in weight_pairs:
            if upstream.grad is not None:
                error = float(
                    np.max(
                        np.abs(keras.ops.convert_to_numpy(variable.value) - aligned(upstream, axes))
                    )
                )
                if error > weight_error:
                    weight_error = error
                    weight_path = variable.path
                slot = momentum_slots[id(variable)]
                expected = aligned(up_optimizer.state[upstream]["momentum_buffer"], axes)
                error = float(np.max(np.abs(keras.ops.convert_to_numpy(slot.value) - expected)))
                if error > momentum_error:
                    momentum_error = error
                    momentum_path = variable.path
        errors = {
            "loss": abs(float(actual["loss"]) - (float(loss.detach()) + 1.0)),
            "dice": abs(
                float(actual["final_foreground_dice"]) - float(2.0 * tp[0] / denominator[0])
            ),
            "lr": abs(
                float(keras.ops.convert_to_numpy(md_optimizer.learning_rate))
                - schedule.get_last_lr()[0]
            ),
            "active_weight": weight_error,
        }
        limits = {"loss": 1e-4, "dice": 1e-4, "lr": 1e-8, "active_weight": 1e-5}
        report.append(
            {
                "step": step + 1,
                "errors": errors,
                "largest_weight_error_path": weight_path,
                "momentum_max_abs_error": momentum_error,
                "largest_momentum_error_path": momentum_path,
                "upstream_gradient_norm": gradient_norm,
                "match": all(
                    np.isfinite(value) and value <= limits[key] for key, value in errors.items()
                ),
            }
        )
    return report


def run(
    root: Path,
    work: Path,
    output: Path,
    steps: int = 0,
    update_mode: UpdateMode = "trajectory",
) -> dict:
    """Use one native preprocessed case, retaining its planned depth, kernels, and width."""
    import torch

    torch.set_num_threads(2)
    case, contract, image, label = load_cache("heart", root, work)
    plan = nnUNetPlan.from_json(nnUNetPipeline(work / "medicai").plan_path)
    cfg = plan.get_configuration("3d_fullres")
    divisors = np.prod(cfg.pool_op_kernel_sizes, axis=0)
    shape = tuple(int(v) for v in np.minimum(cfg.patch_size, 2 * divisors))
    if np.prod(np.asarray(shape) // divisors) <= 1:
        shape = tuple(cfg.patch_size)
    patch, mask, location = crop_patch(image, label, shape, patch_center(label, contract.ignore))
    model = UNet(
        n_classes=2,
        n_pooling=cfg.n_pooling,
        base_filters=cfg.base_filters,
        max_filters=cfg.max_filters,
        pool_op_kernel_sizes=cfg.pool_op_kernel_sizes,
        conv_kernel_sizes=cfg.conv_kernel_sizes,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "case": case,
        "backend": keras.config.backend(),
        "versions": {
            name: version(name) for name in ("keras", "torch", "dynamic-network-architectures")
        },
        "planned_patch": cfg.patch_size,
        "audit_patch": shape,
        "lower": location,
        "foreground_voxels": int(np.count_nonzero(mask == 1)),
        "head_contract": "Matched two-channel categorical head.",
        "update_mode": update_mode,
        **compare_plain_forward(
            model,
            patch.astype(np.float32, copy=False)[None],
            np.maximum(mask, 0).astype(np.int64)[None, ..., None],
            steps,
            update_mode,
        ),
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """Run the fixed Heart audit and write per-stage and update results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=0, help="Number of shared SGD updates.")
    parser.add_argument(
        "--update-mode",
        choices=("trajectory", "shared_state", "shared_gradients"),
        default="trajectory",
        help="Replay normally, reset to upstream state per step, or also share raw gradients.",
    )
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps cannot be negative.")
    run(args.root, args.work, args.output, args.steps, args.update_mode)


if __name__ == "__main__":
    main()
