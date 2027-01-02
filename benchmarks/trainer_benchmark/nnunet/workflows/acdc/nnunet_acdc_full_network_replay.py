"""Compare the native ACDC full networks with shared inputs and initial weights."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_frozen_fit import (
    medicai_streams,
    prepare_upstream_replay,
    read_batch,
    upstream_environment,
    weight_digest,
)
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_long_fold import (
    CONFIGURATION,
    read_fixture,
)
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_stream_crossover import (
    archive_batch,
    batch_contract,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    DATASET,
    LABELS,
    SEED,
    write_json,
)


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
    actual = actual.ravel().astype(np.float32, copy=False)
    expected = expected.ravel().astype(np.float32, copy=False)
    difference = actual - expected
    a = float(np.linalg.norm(difference))
    b = float(np.linalg.norm(expected))
    return {
        "finite": True,
        "max_abs": float(np.max(np.abs(difference))),
        "relative_l2": a / b if b else (0.0 if not a else None),
        "actual_l2": float(np.linalg.norm(actual)),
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


def reference_directory(args: argparse.Namespace) -> Path:
    """Keep the original FP32 archive layout and put AMP results beside it."""
    root = args.work / "upstream"
    return root if args.precision == "float32" else root / "mixed_float16"


def state_digest(snapshot: dict, names: list[str]) -> str:
    """Hash mapped model weights followed by SGD momentum in parameter order."""
    return weight_digest(
        snapshot[f"{kind}.{name}"] for kind in ("weight", "momentum") for name in names
    )


def run_upstream(args: argparse.Namespace, manifest: dict) -> dict:
    """Archive reference steps, optionally including SGD momentum for isolated updates."""
    work = args.work / "upstream"
    destination = reference_directory(args)
    destination.mkdir(parents=True, exist_ok=True)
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
        param_names = sorted(params)
        names = tuple(manifest["contract"]["targets"])
        initial = {name: reference_array(var, axes) for name, (var, axes) in params.items()}
        np.savez(destination / "shared_initial.npz", **initial)
        digest = weight_digest(initial[name] for name in param_names)
        del initial
        use_amp = args.precision == "mixed_float16"
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp, init_scale=32768.0)
        updates = 0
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
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                objective = loss(logits, y)
            scale_before = scaler.get_scale()
            counter_before = scaler.state_dict().get("_growth_tracker", 0)
            scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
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
            scaler.step(optimizer)
            scaler.update()
            applied = not use_amp or scaler.get_scale() >= scale_before
            archive.update(
                {f"weight.{key}": reference_array(v, a) for key, (v, a) in params.items()}
            )
            if args.shared_state:
                for key, (var, axes) in params.items():
                    buffer = optimizer.state.get(var, {}).get("momentum_buffer")
                    archive[f"momentum.{key}"] = (
                        np.zeros_like(archive[f"weight.{key}"])
                        if buffer is None
                        else reference_array(buffer, axes)
                    )
            filename = f"step_{step}.npz"
            np.savez(destination / filename, **archive)
            loss_value = float(objective.detach().cpu())
            rows.append(
                {
                    "file": filename,
                    "input_sha256": record["sha256"],
                    "loss": loss_value if np.isfinite(loss_value) else None,
                    "lr": schedule.get_last_lr()[0],
                    "gradient_norm": norm if np.isfinite(norm) else None,
                    "patch_dice": patch_dice(archive["logits.final"], masks["final"]),
                    "logits_dtype": str(archive["logits.final"].dtype),
                    "updates_before": updates,
                    "update_applied": applied,
                    "scale_before": scale_before,
                    "scale_after": scaler.get_scale(),
                    "scale_counter_before": counter_before,
                    "state_after": (
                        state_digest(archive, param_names) if args.shared_state else None
                    ),
                }
            )
            updates += int(applied)
            print(f"Upstream saved step {step + 1}", flush=True)
        report = {
            "initial_digest": digest,
            "precision": args.precision,
            "shared_state": args.shared_state,
            "runtime": version("nnunetv2"),
            "steps": rows,
        }
        write_json(destination / "replay.json", report)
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


def logits_objective(batch_dice: bool):
    """Build the benchmark-only ACDC objective with stable logits-based CE."""
    from keras import ops

    def loss(labels, logits):
        logits = ops.cast(logits, "float32")
        ids = ops.cast(labels[..., 0], "int32")
        targets = ops.one_hot(ids, len(LABELS), dtype="float32")[..., 1:]
        probabilities = ops.softmax(logits, axis=-1)[..., 1:]
        axes = tuple(range(0 if batch_dice else 1, len(logits.shape) - 1))
        intersection = ops.sum(targets * probabilities, axis=axes)
        mass = ops.sum(targets, axis=axes) + ops.sum(probabilities, axis=axes)
        dice = ops.mean((2 * intersection + 1e-5) / (mass + 1e-5))
        ce = ops.mean(ops.sparse_categorical_crossentropy(ids, logits, from_logits=True))
        return 1 - dice + ce

    return loss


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

    keras.mixed_precision.set_global_policy(args.precision)
    keras.utils.set_random_seed(args.seed)
    pipeline = nnUNetPipeline(args.work / "medicai")
    pipeline.set_configuration(CONFIGURATION)
    pipeline.compile(jit_compile=args.device == "cuda")
    trainer = pipeline._compiled_trainer
    model = trainer.model
    base_optimizer = getattr(model.optimizer, "inner_optimizer", model.optimizer)
    recorder = RecordingSGD.from_config(base_optimizer.get_config())
    use_amp = args.precision == "mixed_float16"
    optimizer = keras.optimizers.LossScaleOptimizer(recorder) if use_amp else recorder
    # Preserve the original clipped-CE control even when the library default uses logits.
    losses = {
        name: type(loss).from_config({**loss.get_config(), "from_logits": False})
        for name, loss in trainer.losses.items()
    }
    training_model = model
    if args.objective == "logits":
        # Share the native network's variables, but expose logits only to this training probe.
        inputs = keras.Input(shape=manifest["contract"]["image"][1:], dtype=model.compute_dtype)
        training_model = keras.Model(inputs, medicai_logits(model, inputs))
        losses = dict.fromkeys(losses, logits_objective(losses["final"].batch_dice))
    training_model.compile(
        optimizer=optimizer,
        loss=losses,
        loss_weights=trainer.loss_weights,
        metrics=trainer.metrics,
        jit_compile=args.device == "cuda",
    )
    optimizer.build(training_model.trainable_variables)
    params = parameter_map(model, reference=False)
    param_names = sorted(params)
    work = reference_directory(args)
    reference = json.loads((work / "replay.json").read_text())
    if reference.get("precision", "float32") != args.precision or (
        args.shared_state and not reference.get("shared_state")
    ):
        raise ValueError("The reference archive does not match the requested replay mode.")
    to_array = keras.ops.convert_to_numpy
    with np.load(work / "shared_initial.npz", allow_pickle=False) as initial:
        if set(initial.files) != set(params):
            raise ValueError("The upstream and MedicAI parameter maps differ.")
        for name, (variable, _) in params.items():
            variable.assign(initial[name])
    digest = weight_digest(to_array(params[name][0]) for name in param_names)
    if digest != reference["initial_digest"]:
        raise ValueError("The full networks do not start with bit-identical mapped weights.")
    rows = []
    for step, (record, expected) in enumerate(
        zip(manifest["batches"], reference["steps"], strict=True)
    ):
        if record["sha256"] != expected["input_sha256"]:
            raise ValueError("The replay batches differ.")
        image, masks = read_batch(args.work / "frozen", record)
        shared_digest = None
        if args.shared_state:
            if step:
                previous = reference["steps"][step - 1]
                with np.load(work / previous["file"], allow_pickle=False) as state:
                    for name, (var, _) in params.items():
                        var.assign(state[f"weight.{name}"])
                        recorder.momentums[recorder._get_variable_index(var)].assign(
                            state[f"momentum.{name}"]
                        )
                shared_digest = weight_digest(
                    to_array(var)
                    for group in (
                        (params[name][0] for name in param_names),
                        (
                            recorder.momentums[recorder._get_variable_index(params[name][0])]
                            for name in param_names
                        ),
                    )
                    for var in group
                )
                if shared_digest != previous["state_after"]:
                    raise ValueError("The restored model weights or momentum differ from upstream.")
            recorder.iterations.assign(expected["updates_before"])
            if use_amp:
                optimizer.dynamic_scale.assign(expected["scale_before"])
                optimizer.step_counter.assign(expected["scale_counter_before"])
        with np.load(work / expected["file"], allow_pickle=False) as arrays:
            native_logits = medicai_logits(model, image)
            logits_dtype = str(native_logits["final"].dtype)
            if not step and args.objective == "logits":
                # A separate probability model remains unchanged by the training probe.
                probabilities = to_array(model(image, training=False)["final"])
                if not np.allclose(
                    probabilities, to_array(keras.ops.softmax(native_logits["final"])), atol=1e-6
                ):
                    raise ValueError("The native probability output no longer matches its logits.")
            final_dice = patch_dice(to_array(native_logits["final"]), masks["final"])
            logits = {
                name: error_stats(to_array(value), arrays[f"logits.{name}"])
                for name, value in native_logits.items()
            }
            del native_logits
            recorder.learning_rate.assign(
                trainer.cfg.lr * (1 - step / trainer.cfg.n_epochs) ** trainer.cfg.poly_exp
            )
            before = int(to_array(recorder.iterations))
            scale_before = float(to_array(optimizer.dynamic_scale)) if use_amp else 1.0
            training_model.reset_metrics()
            logs = training_model.train_on_batch(image, masks, return_dict=True)
            applied = int(to_array(recorder.iterations)) == before + 1
            loss = float(logs["loss"])
            loss_error = (
                abs(loss - (expected["loss"] + 1))
                if np.isfinite(loss) and expected["loss"] is not None
                else None
            )
            gradients, weights, upstream_inactive = {}, {}, {}
            norm_squared = 0.0
            for name, (var, _) in params.items():
                if f"grad.{name}" in arrays:
                    weights[name] = error_stats(to_array(var), arrays[f"weight.{name}"])
                else:
                    upstream_inactive[name] = {
                        "weight": error_stats(to_array(var), arrays[f"weight.{name}"]),
                    }
                if applied:
                    g = to_array(recorder.recordings[recorder._get_variable_index(var)])
                    norm = float(np.linalg.norm(g.ravel()))
                    norm_squared += norm**2
                    if f"grad.{name}" in arrays:
                        gradients[name] = error_stats(g, arrays[f"grad.{name}"])
                    else:
                        upstream_inactive[name]["gradient_l2"] = norm
            rows.append(
                {
                    "input_sha256": record["sha256"],
                    "logits": logits,
                    "logits_dtype": logits_dtype,
                    "upstream_logits_dtype": str(arrays["logits.final"].dtype),
                    "loss_abs_error": loss_error,
                    "lr_abs_error": abs(float(to_array(recorder.learning_rate)) - expected["lr"]),
                    "gradient_norm": norm_squared**0.5 if applied else None,
                    "upstream_gradient_norm": expected["gradient_norm"],
                    "patch_dice": final_dice,
                    "upstream_patch_dice": expected["patch_dice"],
                    "gradient": gradients,
                    "active_weight": weights,
                    "upstream_inactive": upstream_inactive,
                    "restored_state_digest": shared_digest,
                    "update_applied": applied,
                    "upstream_update_applied": expected.get("update_applied", True),
                    "scale_before": scale_before,
                    "scale_after": float(to_array(optimizer.dynamic_scale)) if use_amp else 1.0,
                    "upstream_scale_after": expected.get("scale_after", 1.0),
                }
            )
            print(f"MedicAI compared step {step + 1}", flush=True)
    return {
        "initial_digest": digest,
        "runtime": keras.__version__,
        "precision": args.precision,
        "objective": args.objective,
        "shared_state": args.shared_state,
        "steps": rows,
    }


def main() -> None:
    """Run each stage in its own CPU or GPU process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "upstream", "medicai"))
    parser.add_argument("--fixture", type=Path, help="Staged cohort manifest, required for freeze.")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("float32", "mixed_float16"), default="float32")
    parser.add_argument("--objective", choices=("native", "logits"), default="native")
    parser.add_argument("--shared-state", action="store_true")
    args = parser.parse_args()
    args.epochs = 1
    if args.steps < 1:
        parser.error("At least one replay step is required.")
    if args.stage == "freeze":
        if args.fixture is None:
            parser.error("freeze requires --fixture.")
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
