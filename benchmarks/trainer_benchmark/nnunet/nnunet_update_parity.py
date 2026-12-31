"""Compare multiple nnU-Net updates on the same tiny model and frozen batches."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import keras
import numpy as np

from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig, nnUNetPlan

from .nnunet_training_math import TASK_CHANNELS

HEADS = ("final", "aux_0", "aux_1")
WEIGHTS = (2 / 3, 1 / 3, 0.0)
FEATURES = 3
EPOCHS = 4
CLIP_NORM = 12.0
LIMITS = {"weight": 2e-6, "momentum": 2e-5, "loss": 2e-5, "dice": 2e-6, "lr": 1e-8}


def head_view(value, rank: int, stride: int, *, centered: bool = False):
    """Select scale-aligned samples without any backend-specific tensor operation."""
    start = stride // 2 if centered else 0
    return value[(slice(None), *(slice(start, None, stride),) * rank, slice(None))]


def frozen_inputs(task: str, rank: int, ignore: int | None) -> tuple[list, list]:
    """Return three fixed two-sample batches, one intentionally exceeding the clip norm."""
    rng = np.random.default_rng(73)
    shape = (2, *(8,) * rank)
    batches, reference = [], []
    for index in range(3):
        features = rng.normal(size=(*shape, FEATURES)).astype(np.float32)
        classes = 2 if task == "binary" else 3
        ids = rng.integers(0, classes, size=(*shape, 1), dtype=np.int32)
        if index == 1:
            features += np.array([45.0, -60.0, 33.0], np.float32)
            ids.fill(classes - 1)
        valid = (
            rng.uniform(size=ids.shape) >= 0.2 if ignore is not None else np.ones_like(ids, bool)
        )
        if task == "region_based":
            regions = np.concatenate(((ids > 0) & valid, (ids == 2) & valid), axis=-1)
            med = np.concatenate((regions, valid), axis=-1) if ignore is not None else regions
            up = np.concatenate((regions, ~valid), axis=-1) if ignore is not None else regions
        else:
            med = up = np.where(valid, ids, ignore) if ignore is not None else ids
        batches.append(
            (
                features,
                {name: head_view(med, rank, 2**i, centered=True) for i, name in enumerate(HEADS)},
            )
        )
        reference.append(
            (
                features,
                tuple(
                    np.moveaxis(head_view(up, rank, 2**i, centered=True), -1, 1)
                    for i in range(len(HEADS))
                ),
            )
        )
    return batches, reference


class FrozenBatches(keras.utils.PyDataset):
    """Present fixed inputs to the production trainer without a random sampling stream."""

    def __init__(self, batches: list) -> None:
        super().__init__()
        self.batches = batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> tuple:
        return self.batches[index]


class RecordUpdates(keras.callbacks.Callback):
    """Record weights, optimizer slots, and the pooled training metric before validation."""

    def __init__(self) -> None:
        super().__init__()
        self.rows = []

    def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
        logs = logs or {}
        (dice,) = (value for name, value in logs.items() if name.endswith("foreground_dice"))
        optimizer = self.model.optimizer
        self.rows.append(
            {
                "step": int(keras.ops.convert_to_numpy(optimizer.iterations)),
                "weight": tuple(
                    keras.ops.convert_to_numpy(value).copy()
                    for value in self.model.trainable_weights
                ),
                "momentum": tuple(
                    keras.ops.convert_to_numpy(value).copy() for value in optimizer.momentums
                ),
                "loss": float(logs["loss"]),
                "dice": float(dice),
                "lr": float(keras.ops.convert_to_numpy(optimizer.learning_rate)),
            }
        )


def run_medicai(
    task: str,
    rank: int,
    ignore: int | None,
    batches: list,
    weights: list,
    cfg: TrainingConfig,
    jit_compile: bool,
) -> list[dict]:
    """Use the production trainer's compile, SGD, loss weights, and epoch scheduler."""
    activation = "softmax" if task == "multi_class" else "sigmoid"
    channels = TASK_CHANNELS[task]
    shape = (8,) * rank
    inputs = keras.Input((*shape, FEATURES))
    logits = keras.layers.Dense(channels, name="shared_projection")(inputs)
    outputs = {
        name: keras.layers.Activation(activation, name=name)(head_view(logits, rank, 2**i))
        for i, name in enumerate(HEADS)
    }
    model = keras.Model(inputs, outputs)
    model.set_weights(weights)
    network = NetworkConfig(
        spatial_dims=rank,
        patch_size=shape,
        n_pooling=3,
        n_classes=channels,
        n_modalities=FEATURES,
        output_activation=activation,
    )
    stream = FrozenBatches(batches)
    trainer = nnUNetTrainer(
        model=model,
        train_dataset=stream,
        val_dataset=FrozenBatches(batches[:1]),
        plan=nnUNetPlan(
            dataset_name=f"frozen_{task}_{rank}",
            task_type=task,
            ignore_class_ids=[] if ignore is None else [ignore],
            plan_2d=network if rank == 2 else None,
            plan_3d_fullres=network if rank == 3 else None,
        ),
        train_config=cfg,
        configuration="2d" if rank == 2 else "3d_fullres",
        compile_kwargs={"jit_compile": jit_compile, "steps_per_execution": 1},
    )
    observer = RecordUpdates()
    trainer.run(callbacks=[observer], fit_kwargs={"verbose": 0})
    return observer.rows


def upstream_counts(logits, labels, task: str, ignore: int | None, rank: int) -> np.ndarray:
    """Use upstream hard-confusion counts before pooling across training batches."""
    import torch
    from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
    from torch.nn.functional import one_hot

    if task == "region_based":
        prediction = logits.sigmoid() > 0.5
        mask = ~labels[:, -1:] if ignore is not None else None
        if mask is not None:
            labels = labels[:, :-1]
    else:
        prediction = one_hot(logits.argmax(dim=1), logits.shape[1]).movedim(-1, 1)
        mask = labels != ignore if ignore is not None else None
        if mask is not None:
            labels = torch.where(mask, labels, 0)
    tp, fp, fn, _ = get_tp_fp_fn_tn(
        prediction.float(), labels, axes=(0, *range(2, rank + 2)), mask=mask
    )
    if task != "region_based":
        tp, fp, fn = tp[1:], fp[1:], fn[1:]
    return torch.stack((tp, 2 * tp + fp + fn)).detach().numpy()


def run_upstream(
    task: str, rank: int, ignore: int | None, batches: list, weights: list, cfg: TrainingConfig
) -> list[dict]:
    """Run upstream training math and PyTorch updates on the equivalent projection."""
    import torch
    from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss, DC_and_CE_loss
    from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
    from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
    from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

    dice_args = dict(batch_dice=rank == 2, do_bg=task == "region_based", smooth=1e-5, ddp=False)
    objective = (
        DC_and_BCE_loss({}, dice_args, use_ignore_label=ignore is not None)
        if task == "region_based"
        else DC_and_CE_loss(
            dice_args, {}, ignore_label=ignore, dice_class=MemoryEfficientSoftDiceLoss
        )
    )
    loss_fn = DeepSupervisionWrapper(objective, WEIGHTS)
    parameters = tuple(torch.tensor(value, requires_grad=True) for value in weights)
    opt = torch.optim.SGD(
        parameters,
        lr=cfg.lr,
        momentum=cfg.momentum,
        nesterov=cfg.nesterov,
        weight_decay=cfg.weight_decay,
    )
    scheduler = PolyLRScheduler(opt, cfg.lr, cfg.n_epochs, exponent=cfg.poly_exp)
    rows = []
    for epoch in range(cfg.n_epochs):
        scheduler.step(epoch)
        loss_sum = 0.0
        counts = None
        for index, (features, targets) in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            logits = torch.from_numpy(features) @ parameters[0] + parameters[1]
            heads = [head_view(logits, rank, 2**i).movedim(-1, 1) for i in range(len(HEADS))]
            if task == "binary":
                heads = [torch.cat((torch.zeros_like(value), value), dim=1) for value in heads]
            labels = [torch.from_numpy(value) for value in targets]
            loss = loss_fn(heads, labels)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, CLIP_NORM))
            opt.step()
            loss_sum += float(loss.detach()) + 1  # MedicAI uses 1 - Dice instead of -Dice.
            batch_counts = upstream_counts(heads[0].detach(), labels[0], task, ignore, rank)
            counts = batch_counts if counts is None else counts + batch_counts
            active = counts[1] > 0
            rows.append(
                {
                    "step": len(rows) + 1,
                    "weight": tuple(value.detach().numpy().copy() for value in parameters),
                    "momentum": tuple(
                        opt.state[value]["momentum_buffer"].numpy().copy() for value in parameters
                    ),
                    "loss": loss_sum / (index + 1),
                    "dice": float((2.0 * counts[0, active] / counts[1, active]).mean()),
                    "lr": float(opt.param_groups[0]["lr"]),
                    "reference_gradient_norm": norm,
                }
            )
    return rows


def compare_rows(medicai: list[dict], upstream: list[dict]) -> dict:
    """Check the full trajectory; a final match cannot conceal an earlier difference."""
    rows = []
    for actual, expected in zip(medicai, upstream, strict=True):
        if actual["step"] != expected["step"]:
            raise ValueError("Optimizer update counts differ.")
        errors = {
            key: max(
                float(np.max(np.abs(x - y)))
                for x, y in zip(actual[key], expected[key], strict=True)
            )
            for key in ("weight", "momentum")
        }
        errors.update({key: abs(actual[key] - expected[key]) for key in ("loss", "dice", "lr")})
        mismatches = [
            key for key, value in errors.items() if not np.isfinite(value) or value > LIMITS[key]
        ]
        rows.append(
            {
                "step": actual["step"],
                "lr": actual["lr"],
                "upstream_lr": expected["lr"],
                "upstream_gradient_norm": expected["reference_gradient_norm"],
                "max_abs_errors": errors,
                "mismatches": mismatches,
            }
        )
    clipped = sum(row["upstream_gradient_norm"] > CLIP_NORM for row in rows)
    return {
        "all_steps_match": bool(rows) and not any(row["mismatches"] for row in rows),
        "reference_clipped_steps": clipped,
        "updates": rows,
    }


def run_case(task: str, rank: int, jit_compile: bool, work: Path, *, ignored: bool = True) -> dict:
    """Replay identical deterministic inputs with native defaults on both sides."""
    import torch

    torch.set_num_threads(2)
    ignore = (2 if task == "binary" else 9) if ignored else None
    batches, reference = frozen_inputs(task, rank, ignore)
    rng = np.random.default_rng(21)
    channels = TASK_CHANNELS[task]
    weights = [
        rng.normal(0, 0.004, (FEATURES, channels)).astype(np.float32),
        np.zeros(channels, np.float32),
    ]
    cfg = TrainingConfig(n_epochs=EPOCHS, iters_per_epoch=len(batches), checkpoint_dir=str(work))
    digest = hashlib.sha256()
    for image, target in batches:
        digest.update(image.tobytes())
        for array in target.values():
            digest.update(array.tobytes())
    medicai = run_medicai(task, rank, ignore, batches, weights, cfg, jit_compile)
    upstream = run_upstream(task, rank, ignore, reference, weights, cfg)
    return {
        "task": task,
        "rank": rank,
        "ignore_id": ignore,
        "batches_sha256": digest.hexdigest(),
        "initial_weights_sha256": hashlib.sha256(
            b"".join(w.tobytes() for w in weights)
        ).hexdigest(),
        **compare_rows(medicai, upstream),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task", choices=TASK_CHANNELS, nargs="+", default=list(TASK_CHANNELS))
    parser.add_argument("--rank", type=int, choices=(2, 3), nargs="+", default=[2, 3])
    parser.add_argument("--jit-compile", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "backend": keras.config.backend(),
        "keras": keras.__version__,
        "nnunetv2": version("nnunetv2"),
        "jit_compile": args.jit_compile,
        "limits": LIMITS,
        "epochs": EPOCHS,
        "cases": [],
    }
    for task in args.task:
        for rank in args.rank:
            for ignored in (False, True):
                with TemporaryDirectory(prefix="nnunet-updates-") as work:
                    row = run_case(task, rank, args.jit_compile, Path(work), ignored=ignored)
                report["cases"].append(row)
                output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(
                    task,
                    rank,
                    ignored,
                    row["all_steps_match"],
                    row["reference_clipped_steps"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
