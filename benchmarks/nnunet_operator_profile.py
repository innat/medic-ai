"""Profile representative 3D nnU-Net operators on Keras JAX and Torch."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.nnunet_fit_batches import _array_digest
from benchmarks.nnunet_matched_backend import _relative_l2
from benchmarks.nnunet_paired_brats import _read_json, _write_json
from benchmarks.nnunet_resident_step import _measure

_PHASES = ("forward", "backward", "forward_backward")


@dataclass(frozen=True)
class _Operator:
    name: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]


def _cases(batch: int, spatial: int) -> tuple[_Operator, ...]:
    full = (batch, spatial, spatial, spatial, 64)
    half = (batch, spatial // 2, spatial // 2, spatial // 2, 128)
    return (
        _Operator("conv3d", full, full),
        _Operator("conv_transpose3d", half, full),
        _Operator("instance_norm", full, full),
    )


def _fixtures(case: _Operator, dtype: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(19)
    image = rng.standard_normal(case.input_shape, dtype=np.float32).astype(dtype)
    cotangent = rng.standard_normal(case.output_shape, dtype=np.float32)
    return image, (cotangent * 0.125).astype(dtype)


def _layer(case: _Operator):
    from keras import Sequential, layers

    from medicai.utils.model_utils import get_norm_layer

    if case.name == "conv3d":
        layer = layers.Conv3D(64, 3, padding="same", use_bias=False)
    elif case.name == "conv_transpose3d":
        layer = layers.Conv3DTranspose(64, 2, strides=2, padding="same")
    else:
        layer = get_norm_layer("instance", scale=False, center=False)
    # A bare layer's stateless_call bypasses its mixed-precision __call__ scope.
    model = Sequential([layer])
    model.build(case.input_shape)
    rng = np.random.default_rng(67)
    weights = [
        0.025 * rng.standard_normal(tuple(variable.shape), dtype=np.float32)
        for variable in model.weights
    ]
    model.set_weights(weights)
    return model, [_array_digest(value) for value in model.get_weights()]


def _jax_calls(layer, image, cotangent, device):
    import jax

    image, cotangent = jax.device_put((image, cotangent), device)
    weights = tuple(variable.value for variable in layer.trainable_variables)
    if any(value.device != device for value in (image, cotangent, *weights)):
        raise ValueError("JAX operator inputs and parameters must be device-resident.")

    @jax.jit
    def forward(x, w):
        output, _ = layer.stateless_call(w, (), x)
        return output

    @jax.jit
    def backward(pullback, cot):
        return pullback(cot)

    @jax.jit
    def combined(x, w, cot):
        _, pullback = jax.vjp(forward, x, w)
        return pullback(cot)

    def prepare_backward():
        output, pullback = jax.vjp(forward, image, weights)
        jax.block_until_ready((output, pullback))
        return lambda _: backward(pullback, cotangent)

    jax.block_until_ready((image, cotangent, weights))
    return (
        lambda _: forward(image, weights),
        prepare_backward,
        lambda _: combined(image, weights, cotangent),
        jax.block_until_ready,
    )


def _torch_calls(layer, image, cotangent, device):
    import torch

    image = torch.from_numpy(image).to(device).requires_grad_(True)
    cotangent = torch.from_numpy(cotangent).to(device)
    weights = tuple(variable.value for variable in layer.trainable_variables)
    if any(value.device != device for value in (image, cotangent, *weights)):
        raise ValueError("Torch operator inputs and parameters must be device-resident.")

    def ready(_):
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def forward(_):
        with torch.no_grad():
            return layer(image)

    def derivative(output, retain_graph=False):
        dx, *dw = torch.autograd.grad(
            output, (image, *weights), grad_outputs=cotangent, retain_graph=retain_graph
        )
        return dx, tuple(dw)

    def prepare_backward():
        output = layer(image)
        ready(None)
        return lambda _: derivative(output, retain_graph=True)

    ready(None)
    return forward, prepare_backward, lambda _: derivative(layer(image)), ready


def _profile(args, case: _Operator, root: Path, device, dtype: str) -> dict:
    from keras import ops

    layer, weights = _layer(case)
    image, cotangent = _fixtures(case, dtype)
    calls = _jax_calls if args.stage == "jax" else _torch_calls
    forward, prepare_backward, combined, ready = calls(layer, image, cotangent, device)
    budget = {"batches": 1, "warmup": args.warmup, "steps": args.steps}
    report = {
        "controls": {
            "input_shape": case.input_shape,
            "output_shape": case.output_shape,
            "image_digest": _array_digest(image),
            "cotangent_digest": _array_digest(cotangent),
            "weight_digests": weights,
        },
        "forward": _measure(forward, ready, **budget),
        "forward_backward": _measure(combined, ready, **budget),
    }
    backward = prepare_backward()
    report["backward"] = _measure(backward, ready, **budget)

    output = forward(0)
    dx, dw = combined(0)
    cached_dx, cached_dw = backward(0)
    ready((output, dx, dw, cached_dx, cached_dw))
    if tuple(output.shape) != case.output_shape or str(output.dtype).split(".")[-1] != dtype:
        raise ValueError(f"Unexpected output shape or dtype for {case.name}: {output.shape}.")
    arrays = {"output": ops.convert_to_numpy(output)}
    for index, (gradient, cached) in enumerate(
        zip((dx, *dw), (cached_dx, *cached_dw), strict=True)
    ):
        gradient, cached = ops.convert_to_numpy(gradient), ops.convert_to_numpy(cached)
        name = "input_gradient" if index == 0 else f"weight_gradient_{index - 1}"
        arrays[name] = gradient
        if _relative_l2({name: gradient}, {name: cached}, [name]) > 0.05:
            raise ValueError(f"Cached and combined VJPs disagree for {case.name}/{name}.")
    np.savez(root / f"{args.stage}_{case.name}.npz", **arrays)
    return report


def _run(args, root: Path) -> None:
    import keras

    if keras.config.backend() != args.stage:
        raise ValueError(f"Set KERAS_BACKEND={args.stage} before launching this stage.")
    if args.stage == "jax":
        import jax

        devices = jax.devices(args.device)
        if args.device == "gpu" and len(devices) != 1:
            raise ValueError("Use one visible JAX GPU.")
        device, runtime = devices[0], jax.__version__
        device_name = device.device_kind
    else:
        import torch

        if args.device == "gpu" and torch.cuda.device_count() != 1:
            raise ValueError("Use one visible Torch GPU.")
        device = torch.device("cuda:0" if args.device == "gpu" else "cpu")
        runtime = torch.__version__
        device_name = torch.cuda.get_device_name(device) if args.device == "gpu" else "cpu"

    precision = "mixed_float16" if args.device == "gpu" else "float32"
    keras.mixed_precision.set_global_policy(precision)
    dtype = keras.mixed_precision.global_policy().compute_dtype
    report = {
        "device": args.device,
        "device_name": device_name,
        "precision": precision,
        "runtime": runtime,
        "operators": {},
    }
    with keras.device("gpu:0" if args.device == "gpu" else "cpu"):
        for case in _cases(args.batch_size, args.spatial_size):
            print(f"Profiling {args.stage}/{case.name}: {case.input_shape}", flush=True)
            report["operators"][case.name] = _profile(args, case, root, device, dtype)
    _write_json(root / f"operators_{args.stage}.json", report)


def _compare(root: Path) -> dict:
    arms = {name: _read_json(root / f"operators_{name}.json") for name in ("jax", "torch")}
    jax, torch = arms.values()
    for key in ("device", "precision"):
        if jax[key] != torch[key]:
            raise ValueError(f"The operator arms used different {key} settings.")
    if jax["device"] == "gpu" and jax["device_name"] != torch["device_name"]:
        raise ValueError("The operator arms used different GPUs.")
    if jax["operators"].keys() != torch["operators"].keys() or not jax["operators"]:
        raise ValueError("The operator arms did not run the same nonempty set of cases.")

    audits = {}
    for name, left in jax["operators"].items():
        right = torch["operators"][name]
        if left["controls"] != right["controls"]:
            raise ValueError(f"Input or parameter controls do not match for {name}.")
        for phase in _PHASES:
            if any(
                left[phase][key] != right[phase][key] for key in ("warmup_calls", "timed_calls")
            ):
                raise ValueError(f"The timing budget does not match for {name}/{phase}.")
        with (
            np.load(root / f"jax_{name}.npz", allow_pickle=False) as x,
            np.load(root / f"torch_{name}.npz", allow_pickle=False) as y,
        ):
            if set(x.files) != set(y.files) or not {"output", "input_gradient"} <= set(x.files):
                raise ValueError(f"Output and gradient structures do not match for {name}.")
            errors = {key: _relative_l2(x, y, [key]) for key in x.files}
        audits[name] = {
            "relative_l2": errors,
            "passes": all(error <= 0.05 for error in errors.values()),
        }
    return {"arms": arms, "audits": audits, "passes": all(a["passes"] for a in audits.values())}


def main() -> None:
    """Run each backend in a separate process, then compare times and numerics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("jax", "torch", "compare"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--spatial-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    if min(args.batch_size, args.warmup, args.steps) < 1:
        parser.error("Batch size, warmup, and steps must be positive.")
    if args.spatial_size < 2 or args.spatial_size % 2:
        parser.error("Spatial size must be positive and even for the transpose convolution.")
    root = args.work_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "compare":
        comparison = _compare(root)
        _write_json(args.output or root / "operator_profile.json", comparison)
        if not comparison["passes"]:
            raise RuntimeError("The operator numerical audit exceeded its tolerance.")
    else:
        _run(args, root)


if __name__ == "__main__":
    main()
