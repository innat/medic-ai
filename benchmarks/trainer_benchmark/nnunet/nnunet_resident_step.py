"""Compare native nnU-Net training steps on the same device-resident BraTS inputs."""

import argparse
from itertools import islice
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from benchmarks.trainer_benchmark.nnunet.nnunet_fit_batches import _array_digest
from benchmarks.trainer_benchmark.nnunet.nnunet_paired_brats import (
    _CONFIG,
    _DATASET,
    _find_cases,
    _folds,
    _prepare_medicai,
    _prepare_upstream_plan,
    _profile_fit,
    _read_json,
    _set_upstream_paths,
    _write_json,
)


def _measure(call, ready, *, batches: int, warmup: int, steps: int, updates=None) -> dict:
    samples = []
    first = None
    before = None
    for index in range(warmup + steps):
        if index == warmup and updates is not None:
            before = updates()
        start = perf_counter()
        result = call(index % batches)
        ready(result)
        elapsed = perf_counter() - start
        if index == 0:
            first = elapsed
        if index >= warmup:
            samples.append(elapsed)
    report = {
        "first_call_seconds": first,
        "warmup_calls": warmup,
        "timed_calls": steps,
        "median_seconds": median(samples),
        "samples_seconds": samples,
    }
    if updates is not None:
        report.update(timed_optimizer_updates=updates() - before, final_loss=float(result))
        if (
            not np.isfinite(report["final_loss"])
            or not 0 < report["timed_optimizer_updates"] <= steps
        ):
            raise RuntimeError(f"Invalid resident-step training result: {report}.")
    return report


def _read_batches(root: Path, count: int) -> tuple[list, list]:
    batches, digests = [], []
    for index in range(count):
        with np.load(root / f"batch_{index}.npz", allow_pickle=False) as archive:
            image = archive["image"]
            targets = {name: archive[name] for name in archive.files if name != "image"}
        final = targets["final"]
        if image.ndim != 5 or final.shape != (*image.shape[:-1], 3):
            raise ValueError("Expected DHWC MRI images and three channel-last region masks.")
        batches.append((image, targets))
        digests.append({"image": _array_digest(image), "final_target": _array_digest(final)})
    return batches, digests


def _jax_calls(model, batches):
    """Use the same compiled, stateless training call used by Keras fit."""
    import jax

    model._symbolic_build(data_batch=batches[0])
    model.make_train_function()
    model.reset_metrics()
    state = model._get_jax_state(
        trainable_variables=True,
        non_trainable_variables=True,
        optimizer_variables=True,
        metrics_variables=True,
    )
    iteration = next(
        index
        for index, variable in enumerate(model.optimizer.variables)
        if variable is model.optimizer.iterations
    )
    jax.block_until_ready((batches, state))

    def train(index):
        nonlocal state
        logs, state = model.train_function(state, iter((batches[index],)))
        return logs["loss"]

    def train_ready(loss):
        jax.block_until_ready((state, loss))

    @jax.jit
    def forward(weights, other_variables, image):
        return model.stateless_call(weights, other_variables, image, training=True)

    return (
        train,
        train_ready,
        lambda: int(state[2][iteration]),
        lambda i: forward(state[0], state[1], batches[i][0]),
        lambda: state,
    )


def _make_torch_targets(final, scales):
    import torch.nn.functional as functional

    shape = final.shape[2:]
    shapes = [
        tuple(round(size * factor) for size, factor in zip(shape, scale, strict=True))
        for scale in scales
    ]
    return [
        (
            final
            if target == shape
            else functional.interpolate(final, size=target, mode="nearest-exact")
        )
        for target in shapes
    ]


def _prepare(args, cases, root: Path) -> None:
    import jax
    import keras

    from medicai.trainers.nnunet import CrossValidationConfig

    if keras.config.backend() != "jax" or jax.default_backend() != "cpu":
        raise ValueError("Prepare the shared patches in a separate JAX CPU process.")
    root.mkdir(parents=True)
    keras.utils.set_random_seed(args.seed)
    keras.mixed_precision.set_global_policy("mixed_float16")
    report = {"fold": args.fold}
    pipeline, _ = _prepare_medicai(args, root / "source", cases, report)
    stream = pipeline.dataset(
        fold=args.fold,
        cross_validation=CrossValidationConfig(splits=_folds(list(cases))),
        num_threads=1,
        seed=args.seed,
    )
    captured = 0
    for index, (images, targets) in enumerate(islice(stream, args.batches)):
        np.savez(root / f"batch_{index}.npz", image=images, **targets)
        captured += 1
    if captured != args.batches:
        raise RuntimeError(f"Expected {args.batches} prepared batches, got {captured}.")
    _, report["inputs"] = _read_batches(root, args.batches)
    _write_json(root / "prepared.json", report)


def _gradient_measure(call, ready, args, count: int) -> dict:
    result = _measure(call, ready, batches=count, warmup=args.warmup, steps=args.steps)
    objective, gradients = call(0)
    ready((objective, gradients))
    result["checked_loss"] = float(objective)
    result["gradient_tensors"] = sum(value is not None for value in gradients)
    if not np.isfinite(result["checked_loss"]) or not result["gradient_tensors"]:
        raise RuntimeError("The gradient probe did not return a finite objective and gradients.")
    return result


def _jax_gradient_probes(model, batches, state, args) -> dict:
    import jax
    import jax.numpy as jnp

    weights, variables, optimizer, metrics = state

    def native_loss(params, other, opt, metric_state, batch):
        x, y = batch
        loss, aux = model.compute_loss_and_updates(
            params, other, metric_state, x, y, None, training=True, optimizer_variables=opt
        )
        return loss, aux[0]

    def common_loss(params, other, image):
        logits, _ = model.stateless_call(params, other, image, training=True, return_logits=True)
        return 128.0 * jnp.mean(jnp.square(logits.astype(jnp.float32)))

    native = jax.jit(jax.value_and_grad(native_loss, has_aux=True))
    common = jax.jit(jax.value_and_grad(common_loss))

    def with_native_loss(index):
        (_, unscaled), grads = native(weights, variables, optimizer, metrics, batches[index])
        return unscaled, grads

    return {
        "native_loss_gradient": _gradient_measure(
            with_native_loss, jax.block_until_ready, args, len(batches)
        ),
        "common_logits_gradient": _gradient_measure(
            lambda i: common(weights, variables, batches[i][0]),
            jax.block_until_ready,
            args,
            len(batches),
        ),
    }


def _torch_gradient_probes(trainer, batches, device, args) -> dict:
    import torch

    params = tuple(trainer.network.parameters())

    def with_native_loss(index):
        batch = batches[index]
        with torch.autocast("cuda", dtype=torch.float16):
            loss = trainer.loss(trainer.network(batch["data"]), batch["target"])
        scaled = trainer.grad_scaler.scale(loss) if trainer.grad_scaler is not None else loss
        return loss.detach(), torch.autograd.grad(scaled, params, allow_unused=True)

    def with_common_loss(index):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = trainer.network(batches[index]["data"])
        loss = 128.0 * logits.float().square().mean()
        return loss.detach(), torch.autograd.grad(loss, params, allow_unused=True)

    def ready(_):
        torch.cuda.synchronize(device)

    result = {
        "native_loss_gradient": _gradient_measure(with_native_loss, ready, args, len(batches))
    }
    trainer.set_deep_supervision_enabled(False)
    try:
        result["common_logits_gradient"] = _gradient_measure(
            with_common_loss, ready, args, len(batches)
        )
    finally:
        trainer.set_deep_supervision_enabled(True)
    return result


def _medicai(args, root: Path, batches: list, report: dict) -> None:
    import jax
    import keras

    from medicai.trainers.nnunet import nnUNetPipeline

    if len(jax.devices("gpu")) != 1 or keras.config.backend() != "jax":
        raise ValueError("The MedicAI probe requires one visible GPU and the JAX backend.")
    device = jax.devices("gpu")[0]
    keras.utils.set_random_seed(args.seed)
    keras.mixed_precision.set_global_policy("mixed_float16")
    start = perf_counter()
    pipeline = nnUNetPipeline(root / "source", intensity_augmentation=True)
    pipeline.set_configuration(_CONFIG)
    disable_metrics = args.stage == "medicai_no_metrics"
    pipeline.compile(jit_compile=True, **({"metrics": []} if disable_metrics else {}))
    model = pipeline._compiled_trainer.model
    resident = jax.device_put(batches, device)
    train, ready, updates, forward, state = _jax_calls(model, resident)
    report.update(
        backend=f"jax {jax.__version__}",
        model_parameters=model.count_params(),
        effective_geometry=_read_json(root / "prepared.json")["effective_geometry"],
        target_shapes={name: value.shape for name, value in resident[0][1].items()},
        setup_seconds=perf_counter() - start,
    )
    if args.decompose_training:
        report["initial_weights"] = [_array_digest(value) for value in model.get_weights()]
        configured = pipeline._compiled_trainer.metrics
        metrics = (
            [item for group in configured.values() for item in group]
            if isinstance(configured, dict)
            else configured
        )
        report["training_metrics"] = [item.name for item in metrics]
    with _profile_fit(report):
        report["training_step"] = _measure(
            train,
            ready,
            batches=len(batches),
            warmup=args.warmup,
            steps=args.steps,
            updates=updates,
        )
        report["forward_only"] = _measure(
            forward,
            jax.block_until_ready,
            batches=len(batches),
            warmup=args.warmup,
            steps=args.steps,
        )
        if args.decompose_training and not disable_metrics:
            report.update(_jax_gradient_probes(model, resident, state(), args))


def _upstream(args, root: Path, cases: dict, batches: list, report: dict) -> None:
    import subprocess

    work = root / "upstream"
    _set_upstream_paths(work)
    import torch
    from nnunetv2.run.run_training import get_trainer_from_args

    if torch.cuda.device_count() != 1:
        raise ValueError("The upstream probe requires one visible GPU.")
    torch.manual_seed(args.seed)
    start = perf_counter()
    _prepare_upstream_plan(args, work, cases, _folds(list(cases)), report)
    subprocess.run(["nnUNetv2_preprocess", "-d", "901", "-c", _CONFIG, "-np", "2"], check=True)
    report["preparation_seconds"] = perf_counter() - start
    start = perf_counter()
    device = torch.device("cuda:0")
    trainer = get_trainer_from_args(_DATASET, _CONFIG, args.fold, device=device)
    trainer.initialize()
    trainer.network.train()
    scales = trainer._get_deep_supervision_scales()
    resident = []
    for image, targets in batches:

        def channel_first(array):
            return torch.from_numpy(np.ascontiguousarray(np.moveaxis(array, -1, 1)))

        resident.append(
            {
                "data": channel_first(image).to(device),
                "target": [
                    value.to(device)
                    for value in _make_torch_targets(channel_first(targets["final"]), scales)
                ],
            }
        )
    torch.cuda.synchronize(device)
    report.update(
        backend=f"torch {torch.__version__}",
        model_parameters=sum(p.numel() for p in trainer.network.parameters()),
        target_shapes=[tuple(value.shape) for value in resident[0]["target"]],
        setup_seconds=perf_counter() - start,
    )
    updates = 0

    def increment(*_):
        nonlocal updates
        updates += 1

    def forward(index):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return trainer.network(resident[index]["data"])

    hook = trainer.optimizer.register_step_post_hook(increment)
    try:
        with _profile_fit(report):
            report["training_step"] = _measure(
                lambda i: trainer.train_step(resident[i])["loss"],
                lambda _: torch.cuda.synchronize(device),
                batches=len(batches),
                warmup=args.warmup,
                steps=args.steps,
                updates=lambda: updates,
            )
            report["forward_only"] = _measure(
                forward,
                lambda _: torch.cuda.synchronize(device),
                batches=len(batches),
                warmup=args.warmup,
                steps=args.steps,
            )
            if args.decompose_training:
                report.update(_torch_gradient_probes(trainer, resident, device, args))
    finally:
        hook.remove()


def _compare(root: Path, *, decompose: bool = False) -> dict:
    arms = {name: _read_json(root / f"{name}.json") for name in ("upstream", "medicai")}
    one, two = arms.values()
    for key in ("inputs", "effective_geometry", "precision", "fold"):
        if one[key] != two[key]:
            raise ValueError(f"The resident-step arms do not match {key}.")
    if any(one["gpu"][key] != two["gpu"][key] for key in ("name", "total_bytes")):
        raise ValueError("The resident-step arms must use the same GPU model.")
    for stage in ("training_step", "forward_only"):
        for key in ("timed_calls", "warmup_calls"):
            if one[stage][key] != two[stage][key]:
                raise ValueError(f"The resident-step arms use different {key}.")
    if decompose:
        ablation = _read_json(root / "medicai_no_metrics.json")
        for key in (
            "inputs",
            "effective_geometry",
            "precision",
            "fold",
            "initial_weights",
            "model_parameters",
        ):
            if ablation[key] != two[key]:
                raise ValueError(f"Removing metrics unexpectedly changed {key}.")
        if any(ablation["gpu"][key] != two["gpu"][key] for key in ("name", "total_bytes")):
            raise ValueError("The metric ablation used a different GPU model.")
        if not two["training_metrics"] or ablation["training_metrics"]:
            raise ValueError(
                "The metric ablation did not remove only the configured training metrics."
            )
        for stage in ("native_loss_gradient", "common_logits_gradient", "training_step"):
            control = ablation if stage == "training_step" else one
            for key in ("timed_calls", "warmup_calls"):
                if control[stage][key] != two[stage][key]:
                    raise ValueError(f"Mismatched budget for {stage}.")
        arms["medicai_no_metrics"] = ablation
    return {
        "arms": arms,
        "scope": "Same GPU and resident patches; native topology, loss, metrics, and optimizer.",
    }


def main() -> None:
    """Prepare patches on CPU, then measure each implementation in a fresh GPU process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("prepare", "medicai", "medicai_no_metrics", "upstream", "compare")
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--fold", type=int, choices=range(4), default=3)
    parser.add_argument("--patch-size", nargs=3, type=int, default=[128, 128, 128])
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--decompose-training", action="store_true")
    args = parser.parse_args()
    if args.cases < 4 or min(args.batches, args.warmup, args.steps, *args.patch_size) < 1:
        parser.error("Use at least four cases and positive batch, warmup, step, and patch sizes.")
    args.seed, args.batch_size = 19, 2
    root = args.work_dir.resolve()
    if args.stage == "compare":
        _write_json(
            args.output or root / "resident_steps.json",
            _compare(root, decompose=args.decompose_training),
        )
        return
    if args.stage == "prepare":
        _prepare(args, _find_cases(args.dataset_root.resolve(), args.cases), root)
        return
    batches, digests = _read_batches(root, args.batches)
    prepared = _read_json(root / "prepared.json")
    if prepared["inputs"] != digests or prepared["fold"] != args.fold:
        raise ValueError("The prepared input audit or fold differs from the requested run.")
    report = {"inputs": digests, "fold": args.fold, "precision": "mixed_float16"}
    if args.stage in ("medicai", "medicai_no_metrics"):
        _medicai(args, root, batches, report)
    else:
        _upstream(args, root, _find_cases(args.dataset_root.resolve(), args.cases), batches, report)
    report["probe_wall_seconds"] = report.pop("fit_seconds")
    _write_json(root / f"{args.stage}.json", report)


if __name__ == "__main__":
    main()
