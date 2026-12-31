"""Compare the native ACDC full networks with shared inputs and initial weights."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .nnunet_acdc_frozen_fit import (
    medicai_streams,
    prepare_upstream_replay,
    read_batch,
    upstream_environment,
    weight_digest,
)
from .nnunet_acdc_long_fold import CONFIGURATION, read_fixture
from .nnunet_acdc_stream_crossover import archive_batch, batch_contract
from .nnunet_paired_acdc import DATASET, LABELS, SEED, write_json


def output_names(depth: int) -> tuple[str, ...]:
    """Name decoder outputs in full-to-coarsest order."""
    return ("final", *(f"aux_{i}" for i in range(depth - 1)))


def parameter_map(model, *, reference: bool) -> dict:
    """Index both native networks by semantic layer, in Keras kernel layout."""
    params = {}
    kernel_axes = (2, 3, 4, 1, 0) if reference else None

    def conv(name, layer):
        params[f"{name}.kernel"] = (layer.weight if reference else layer.kernel, kernel_axes)
        params[f"{name}.bias"] = (layer.bias, None)

    def block(name, units):
        for i, unit in enumerate(units):
            conv(f"{name}.{i}.conv", unit.conv)
            params[f"{name}.{i}.norm.scale"] = (
                unit.norm.weight if reference else unit.norm.gamma,
                None,
            )
            params[f"{name}.{i}.norm.shift"] = (
                unit.norm.bias if reference else unit.norm.beta,
                None,
            )

    if reference:
        for i, stage in enumerate(model.encoder.stages):
            block(f"encoder.{i}", stage[0].convs)
        for i, stage in enumerate(model.decoder.stages):
            conv(f"up.{i}", model.decoder.transpconvs[i])
            block(f"decoder.{i}", stage.convs)
            conv(f"head.{i}", model.decoder.seg_layers[i])
        variables = model.parameters()
    else:
        for i, stage in enumerate((model.stem, *model.encoder_blocks)):
            block(f"encoder.{i}", (stage.conv1, stage.conv2))
        for i, stage in enumerate(model.decoder_blocks):
            conv(f"up.{i}", stage.up_conv)
            block(f"decoder.{i}", (stage.double_conv.conv1, stage.double_conv.conv2))
            conv(f"head.{i}", model.seg_heads[i].conv)
        variables = model.trainable_variables
    ids = [id(variable) for variable, _ in params.values()]
    if len(ids) != len(set(ids)) or set(ids) != {id(var) for var in variables}:
        raise ValueError("The weight transfer must cover each trainable parameter exactly once.")
    return params


def error_stats(actual: np.ndarray, expected: np.ndarray) -> dict:
    """Report absolute and scale-relative errors without hiding nonfinite values."""
    if actual.shape != expected.shape:
        raise ValueError(f"Tensor shape mismatch: {actual.shape} vs. {expected.shape}.")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        return {"finite": False}
    difference = np.subtract(actual, expected, dtype=np.float32).ravel()
    expected = expected.ravel()
    a = float(np.linalg.norm(difference))
    b = float(np.linalg.norm(expected))
    return {
        "finite": True,
        "max_abs": float(np.max(np.abs(difference))),
        "relative_l2": a / b if b else (0.0 if not a else None),
        "actual_l2": float(np.linalg.norm(actual.ravel())),
        "reference_l2": b,
    }


def patch_dice(logits: np.ndarray, labels: np.ndarray) -> dict[str, float | None]:
    """Compute per-class hard Dice for one model's full-resolution patch batch."""
    if not np.isfinite(logits).all():
        return {name: None for name, index in LABELS.items() if index}
    predicted = np.argmax(logits, axis=-1)
    truth = labels[..., 0]
    scores = {}
    for name, index in LABELS.items():
        if index:
            actual, expected = predicted == index, truth == index
            size = np.count_nonzero(actual) + np.count_nonzero(expected)
            scores[name] = 2 * np.count_nonzero(actual & expected) / size if size else None
    return scores


def freeze(args: argparse.Namespace) -> dict:
    """Freeze chronological unaugmented real batches and plan both engines."""
    cases, folds = read_fixture(args.fixture)
    network, files, splits, create, _ = medicai_streams(
        args, cases, folds, validation_batches=args.steps, num_threads=1
    )
    train_ids = set(splits[0]["train"])
    batches = create([file for file in files if file.stem in train_ids], augment=False)
    directory = args.work / "frozen"
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    contract = None
    for i, batch in enumerate(batches):
        contract = contract or batch_contract(batch)
        records.append(archive_batch(directory / f"batch_{i}.npz", [], batch, contract))
    if len(records) != args.steps:
        raise ValueError("The frozen replay did not produce the requested number of batches.")
    upstream_report: dict = {}
    plans = prepare_upstream_replay(args, args.work / "upstream", cases, folds, upstream_report)
    upstream = plans["configurations"][CONFIGURATION]
    for key in ("patch_size", "batch_size", "spacing"):
        if not np.allclose(network[key], upstream[key], rtol=1e-6, atol=1e-6):
            raise ValueError(f"The native plans disagree on {key}.")
    manifest = {"network": network, "contract": contract, "batches": records, "fold": folds[0]}
    write_json(directory / "manifest.json", manifest)
    return manifest


def reference_array(value, axes: tuple[int, ...] | None = None) -> np.ndarray:
    """Copy an upstream tensor into the comparable layout."""
    array = value.detach().cpu().numpy()
    return array if axes is None else array.transpose(axes)


def run_upstream(args: argparse.Namespace, manifest: dict) -> dict:
    """Write a shared initial state and each upstream FP32 step's reference tensors."""
    work = args.work / "upstream"
    with patch.dict("os.environ", upstream_environment(work)):
        import torch
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

        torch.set_num_threads(2)
        torch.manual_seed(args.seed)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        plans = json.loads((work / "cache" / DATASET / "nnUNetPlans.json").read_text())
        dataset = json.loads((work / "raw" / DATASET / "dataset.json").read_text())
        plans["continue_training"] = False
        device = torch.device(args.device)
        trainer = nnUNetTrainer(plans, CONFIGURATION, 0, dataset, device=device)
        model = trainer.build_network_architecture(
            trainer.plans_manager,
            trainer.configuration_manager,
            len(dataset["channel_names"]),
            trainer.label_manager.num_segmentation_heads,
            enable_deep_supervision=True,
        )
        trainer.network = model.to(device)
        optimizer, schedule = trainer.configure_optimizers()
        loss = trainer._build_loss()
        params = parameter_map(model, reference=True)
        names = tuple(manifest["contract"]["targets"])
        initial = {name: reference_array(var, axes) for name, (var, axes) in params.items()}
        np.savez(work / "shared_initial.npz", **initial)
        digest = weight_digest(initial[name] for name in sorted(initial))
        del initial
        rows = []
        for step, record in enumerate(manifest["batches"]):
            image, masks = read_batch(args.work / "frozen", record)
            x = torch.from_numpy(np.ascontiguousarray(np.moveaxis(image, -1, 1))).to(device)
            y = [
                torch.from_numpy(np.ascontiguousarray(np.moveaxis(masks[name], -1, 1))).to(device)
                for name in names
            ]
            schedule.step(step)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            objective = loss(logits, y)
            objective.backward()
            archive = {
                f"logits.{name}": np.moveaxis(reference_array(value), 1, -1)
                for name, value in zip(names, logits, strict=True)
            }
            # On CPU, detached gradients still alias the buffers changed by clipping.
            archive.update(
                {
                    f"grad.{name}": reference_array(var.grad, axes).copy()
                    for name, (var, axes) in params.items()
                    if var.grad is not None
                }
            )
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0))
            optimizer.step()
            archive.update(
                {f"weight.{key}": reference_array(v, a) for key, (v, a) in params.items()}
            )
            filename = f"step_{step}.npz"
            np.savez(work / filename, **archive)
            rows.append(
                {
                    "file": filename,
                    "input_sha256": record["sha256"],
                    "loss": float(objective.detach().cpu()),
                    "lr": schedule.get_last_lr()[0],
                    "gradient_norm": norm,
                    "patch_dice": patch_dice(archive["logits.final"], masks["final"]),
                }
            )
            print(f"Upstream saved step {step + 1}", flush=True)
        report = {"initial_digest": digest, "runtime": version("nnunetv2"), "steps": rows}
        write_json(work / "replay.json", report)
        return report


def medicai_logits(model, image) -> dict:
    """Read logits from the same segmentation convolutions used by the native call."""
    skips = [model.stem(image, training=True)]
    for block in model.encoder_blocks:
        skips.append(block(skips[-1], training=True))
    x = skips[-1]
    outputs = []
    for i, (block, head) in enumerate(zip(model.decoder_blocks, model.seg_heads, strict=True)):
        x = block(x, skips[-2 - i], training=True)
        outputs.append(head(x, training=True, return_logits=True))
    return dict(zip(output_names(model.n_pooling), reversed(outputs), strict=True))


def run_medicai(args: argparse.Namespace, manifest: dict) -> dict:
    """Compare native Keras predictions, raw gradients and post-update weights."""
    import keras

    from medicai.trainers.nnunet import nnUNetPipeline
    from medicai.trainers.nnunet.training.optimizer import nnUNetSGD

    class RecordingSGD(nnUNetSGD):
        # Keras variables keep the recording valid inside a stateless compiled training step.
        def build(self, variables):
            if not self.built:
                super().build(variables)
                self.recordings = [
                    self.add_variable_from_reference(var, name="raw_gradient") for var in variables
                ]

        def _backend_apply_gradients(self, grads, trainable_variables):
            for grad, var in zip(grads, trainable_variables, strict=True):
                self.assign(self.recordings[self._get_variable_index(var)], grad)
            return super()._backend_apply_gradients(grads, trainable_variables)

    keras.mixed_precision.set_global_policy("float32")
    keras.utils.set_random_seed(args.seed)
    pipeline = nnUNetPipeline(args.work / "medicai")
    pipeline.set_configuration(CONFIGURATION)
    pipeline.compile(jit_compile=args.device == "cuda")
    trainer = pipeline._compiled_trainer
    model = trainer.model
    recorder = RecordingSGD.from_config(model.optimizer.get_config())
    model.compile(
        optimizer=recorder,
        loss=trainer.losses,
        loss_weights=trainer.loss_weights,
        metrics=trainer.metrics,
        jit_compile=args.device == "cuda",
    )
    params = parameter_map(model, reference=False)
    work = args.work / "upstream"
    reference = json.loads((work / "replay.json").read_text())
    to_array = keras.ops.convert_to_numpy
    with np.load(work / "shared_initial.npz", allow_pickle=False) as initial:
        if set(initial.files) != set(params):
            raise ValueError("The upstream and MedicAI parameter maps differ.")
        for name, (variable, _) in params.items():
            variable.assign(initial[name])
    digest = weight_digest(to_array(params[name][0]) for name in sorted(params))
    if digest != reference["initial_digest"]:
        raise ValueError("The full networks do not start with bit-identical mapped weights.")
    rows = []
    for record, expected in zip(manifest["batches"], reference["steps"], strict=True):
        if record["sha256"] != expected["input_sha256"]:
            raise ValueError("The replay batches differ.")
        image, masks = read_batch(args.work / "frozen", record)
        with np.load(work / expected["file"], allow_pickle=False) as arrays:
            native_logits = medicai_logits(model, image)
            final_dice = patch_dice(to_array(native_logits["final"]), masks["final"])
            logits = {
                name: error_stats(to_array(value), arrays[f"logits.{name}"])
                for name, value in native_logits.items()
            }
            del native_logits
            step = len(rows)
            recorder.learning_rate.assign(
                trainer.cfg.lr * (1 - step / trainer.cfg.n_epochs) ** trainer.cfg.poly_exp
            )
            model.reset_metrics()
            logs = model.train_on_batch(image, masks, return_dict=True)
            gradients, weights, upstream_inactive = {}, {}, {}
            norm_squared = 0.0
            for name, (var, _) in params.items():
                g = to_array(recorder.recordings[recorder._get_variable_index(var)])
                norm_squared += float(np.linalg.norm(g.ravel())) ** 2
                if f"grad.{name}" in arrays:
                    gradients[name] = error_stats(g, arrays[f"grad.{name}"])
                    weights[name] = error_stats(to_array(var), arrays[f"weight.{name}"])
                else:
                    upstream_inactive[name] = {
                        "gradient_l2": float(np.linalg.norm(g.ravel())),
                        "weight": error_stats(to_array(var), arrays[f"weight.{name}"]),
                    }
            rows.append(
                {
                    "input_sha256": record["sha256"],
                    "logits": logits,
                    "loss_abs_error": abs(float(logs["loss"]) - (expected["loss"] + 1)),
                    "lr_abs_error": abs(float(to_array(recorder.learning_rate)) - expected["lr"]),
                    "gradient_norm": norm_squared**0.5,
                    "upstream_gradient_norm": expected["gradient_norm"],
                    "patch_dice": final_dice,
                    "upstream_patch_dice": expected["patch_dice"],
                    "gradient": gradients,
                    "active_weight": weights,
                    "upstream_inactive": upstream_inactive,
                }
            )
            print(f"MedicAI compared step {step + 1}", flush=True)
    return {"initial_digest": digest, "runtime": keras.__version__, "steps": rows}


def main() -> None:
    """Run each stage in its own CPU or GPU process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "upstream", "medicai"))
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.epochs = 1
    if args.steps < 1:
        parser.error("At least one replay step is required.")
    if args.stage == "freeze":
        report = freeze(args)
    else:
        manifest = json.loads((args.work / "frozen/manifest.json").read_text())
        if args.stage == "upstream":
            report = run_upstream(args, manifest)
        else:
            import keras

            with keras.device("gpu:0" if args.device == "cuda" else "cpu"):
                report = run_medicai(args, manifest)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
