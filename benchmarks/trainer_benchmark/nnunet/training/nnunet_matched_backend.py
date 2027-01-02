"""Time the same MedicAI nnU-Net and objective on Keras JAX and Torch."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import _array_digest
from benchmarks.trainer_benchmark.nnunet.training.nnunet_resident_step import (
    _gradient_measure,
    _measure,
    _read_batches,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _CONFIG,
    _profile_fit,
    _read_json,
    _write_json,
)


def _build_model(root: Path):
    import keras

    from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_plan
    from medicai.trainers.nnunet.utils.config import nnUNetPlan

    plan = nnUNetPlan.from_json(root / "source" / "nnunet_plans.json")
    config = plan.get_configuration(_CONFIG)
    model = build_unet_from_plan(plan, _CONFIG)
    model(keras.Input(shape=(*config.patch_size, config.input_channels)), training=False)
    return model


def _variables(model) -> list:
    return [
        {"path": value.path, "shape": list(value.shape), "dtype": str(value.dtype)}
        for value in model.weights
    ]


def _freeze(root: Path, *, build_model=_build_model, weights_path: Path | None = None) -> None:
    import keras

    with keras.device("cpu"):
        model = build_model(root)
        weights = model.get_weights()
        if weights_path is not None:
            model.save_weights(weights_path)
    np.savez(root / "shared_weights.npz", *weights)
    _write_json(
        root / "shared_weights.json",
        {"variables": _variables(model), "digests": [_array_digest(value) for value in weights]},
    )


def _restore(root: Path, model) -> list[str]:
    spec = _read_json(root / "shared_weights.json")
    if _variables(model) != spec["variables"]:
        raise ValueError("The backend model has a different weight schema.")
    with np.load(root / "shared_weights.npz", allow_pickle=False) as archive:
        weights = [archive[f"arr_{i}"] for i in range(len(spec["digests"]))]
    model.set_weights(weights)
    actual = [_array_digest(value) for value in model.get_weights()]
    if actual != spec["digests"]:
        raise ValueError("The backend did not restore the identical model weights.")
    return actual


def _objective(logits):
    from keras import ops

    return 128.0 * ops.mean(ops.square(ops.cast(logits, "float32")))


def _jax_functions(model, images, device):
    import jax

    weights = [variable.value for variable in model.trainable_variables]
    other = [variable.value for variable in model.non_trainable_variables]
    if any(value.device != device for value in (*weights, *other, *images)):
        raise ValueError("JAX weights and inputs are not resident on the requested device.")

    def logits(parameters, state, image):
        values, _ = model.stateless_call(
            parameters, state, image, training=True, return_logits=True
        )
        return values

    forward = jax.jit(logits)
    gradient = jax.jit(jax.value_and_grad(lambda p, s, x: _objective(logits(p, s, x))))
    jax.block_until_ready((weights, other, images))
    return (
        lambda i: forward(weights, other, images[i]),
        lambda i: gradient(weights, other, images[i]),
        jax.block_until_ready,
    )


def _torch_functions(model, images, device):
    import torch

    weights = tuple(variable.value for variable in model.trainable_variables)
    if any(value.value.device != device for value in model.weights) or any(
        image.device != device for image in images
    ):
        raise ValueError("Torch weights and inputs are not resident on the requested device.")

    def forward(index):
        with torch.no_grad():
            return model(images[index], training=True, return_logits=True)

    def gradient(index):
        objective = _objective(model(images[index], training=True, return_logits=True))
        return objective.detach(), torch.autograd.grad(objective, weights, allow_unused=True)

    def ready(_):
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    ready(None)
    return forward, gradient, ready


def _save_numerical_audit(root, name, model, forward, gradient, ready) -> dict:
    from keras import ops

    logits = forward(0)
    loss, grads = gradient(0)
    ready((logits, loss, grads))
    arrays = {"logits": ops.convert_to_numpy(logits).astype(np.float32)}
    for index, (variable, grad) in enumerate(zip(model.trainable_variables, grads, strict=True)):
        arrays[f"grad_{index}"] = (
            np.zeros(variable.shape, dtype=np.float32)
            if grad is None
            else ops.convert_to_numpy(grad).astype(np.float32)
        )
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise RuntimeError(f"The {name} audit produced nonfinite logits or gradients.")
    np.savez(root / f"{name}_audit.npz", **arrays)
    return {
        "objective": float(loss),
        "logit_dtype": str(logits.dtype).split(".")[-1],
        "logit_shape": list(arrays["logits"].shape),
        "gradient_tensors": len(grads),
    }


def _run_backend(args, root: Path) -> None:
    import keras

    name = args.stage
    if keras.config.backend() != name:
        raise ValueError(f"Launch this arm with KERAS_BACKEND={name}.")
    batches, inputs = _read_batches(root, args.batches)
    prepared = _read_json(root / "prepared.json")
    if inputs != prepared["inputs"]:
        raise ValueError("The resident inputs do not match the prepared input manifest.")
    keras_device = "gpu:0" if args.device == "gpu" else "cpu"
    with keras.device(keras_device):
        model = _build_model(root)
        digests = _restore(root, model)
        if name == "jax":
            import jax

            devices = jax.devices(args.device)
            device = devices[0]
            if args.device == "gpu" and len(devices) != 1:
                raise ValueError("Use one visible JAX GPU.")
            images = [jax.device_put(image, device) for image, _ in batches]
            forward, gradient, ready = _jax_functions(model, images, device)
            runtime = jax.__version__
        else:
            import torch

            if args.device == "gpu" and torch.cuda.device_count() != 1:
                raise ValueError("Use one visible Torch GPU.")
            device = torch.device("cuda:0" if args.device == "gpu" else "cpu")
            images = [torch.from_numpy(image).to(device) for image, _ in batches]
            forward, gradient, ready = _torch_functions(model, images, device)
            runtime = torch.__version__

        timing = {
            "inputs": inputs,
            "weight_digests": digests,
            "model_parameters": model.count_params(),
            "backend": name,
            "runtime": runtime,
            "device": args.device,
            "precision": keras.mixed_precision.global_policy().name,
        }
        with _profile_fit(timing) if args.device == "gpu" else nullcontext():
            timing["forward"] = _measure(
                forward, ready, batches=len(images), warmup=args.warmup, steps=args.steps
            )
            timing["gradient"] = _gradient_measure(gradient, ready, args, len(images))
        timing.pop("fit_seconds", None)
        timing["numerical_audit"] = _save_numerical_audit(
            root, name, model, forward, gradient, ready
        )
        _write_json(root / f"matched_{name}.json", timing)


def _relative_l2(left, right, keys) -> float:
    error, norm = 0.0, 0.0
    for key in keys:
        x, y = left[key].astype(np.float64), right[key].astype(np.float64)
        if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"Invalid shapes or values in the numerical audit for {key}.")
        error += float(np.square(x - y).sum())
        norm += max(float(np.square(x).sum()), float(np.square(y).sum()))
    return (error / max(norm, 1e-30)) ** 0.5


def _compare(root: Path) -> dict:
    arms = {name: _read_json(root / f"matched_{name}.json") for name in ("jax", "torch")}
    jax, torch = arms.values()
    for key in ("inputs", "weight_digests", "model_parameters", "device", "precision"):
        if jax[key] != torch[key]:
            raise ValueError(f"The same-network backend controls do not match {key}.")
    if jax["device"] == "gpu" and any(
        jax["gpu"][key] != torch["gpu"][key] for key in ("name", "total_bytes")
    ):
        raise ValueError("The backend arms used different GPUs.")
    for phase in ("forward", "gradient"):
        for key in ("timed_calls", "warmup_calls"):
            if jax[phase][key] != torch[phase][key]:
                raise ValueError(f"The backend arms do not share the same {phase} budget.")
    if jax["numerical_audit"]["logit_dtype"] != torch["numerical_audit"]["logit_dtype"]:
        raise ValueError("The logit dtypes differ.")
    with (
        np.load(root / "jax_audit.npz", allow_pickle=False) as left,
        np.load(root / "torch_audit.npz", allow_pickle=False) as right,
    ):
        if set(left.files) != set(right.files):
            raise ValueError("The backend arms returned different gradient structures.")
        logit_error = _relative_l2(left, right, ["logits"])
        gradient_error = _relative_l2(left, right, [key for key in left.files if key != "logits"])
    return {
        "arms": arms,
        "scope": "Same MedicAI network, weights and resident inputs; JAX JIT vs Keras Torch eager.",
        "numerical_audit": {
            "logit_relative_l2": logit_error,
            "gradient_relative_l2": gradient_error,
            "passes": logit_error <= 0.05 and gradient_error <= 0.10,
        },
    }


def main() -> None:
    """Freeze one set of weights, time each backend, then verify the controls."""
    import keras

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "jax", "torch", "compare"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    if min(args.batches, args.warmup, args.steps) < 1:
        parser.error("Use positive batch, warmup, and timed counts.")
    root = args.work_dir.resolve()
    keras.utils.set_random_seed(19)
    keras.mixed_precision.set_global_policy("mixed_float16")
    if args.stage == "freeze":
        _freeze(root)
    elif args.stage == "compare":
        result = _compare(root)
        _write_json(args.output or root / "matched_backend.json", result)
        if not result["numerical_audit"]["passes"]:
            raise RuntimeError("The backend numerical audit exceeded the diagnostic tolerance.")
    else:
        _run_backend(args, root)


if __name__ == "__main__":
    main()
