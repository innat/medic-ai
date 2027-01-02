"""Profile representative 3D nnU-Net operators across Keras backends."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import _array_digest
from benchmarks.trainer_benchmark.nnunet.training.nnunet_matched_backend import _relative_l2
from benchmarks.trainer_benchmark.nnunet.training.nnunet_resident_step import _measure
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _read_json,
    _write_json,
)

_PHASES = ("forward", "backward", "forward_backward")
_BACKENDS = ("jax", "torch", "tensorflow")
_TRANSPOSE_GRADIENTS = ("input", "kernel", "bias")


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


def _decoder_cases(batch: int, spatial: int) -> tuple[_Operator, ...]:
    return tuple(
        _Operator(
            name,
            (batch, *((size // 2,) * 3), channels * 2),
            (batch, *((size,) * 3), channels),
        )
        for name, size, channels in (
            ("conv_transpose3d_small", spatial // 2, 128),
            ("conv_transpose3d", spatial, 64),
            ("conv_transpose3d_large", spatial * 2, 32),
        )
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
    elif case.name.startswith("conv_transpose3d"):
        layer = layers.Conv3DTranspose(case.output_shape[-1], 2, strides=2, padding="same")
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

    def prepare_backward(target=None):
        if target is None:
            output, pullback = jax.vjp(forward, image, weights)
        elif target == 0:
            output, pullback = jax.vjp(lambda x: forward(x, weights), image)
        else:
            index = target - 1

            def replace_weight(value):
                return forward(image, (*weights[:index], value, *weights[index + 1 :]))

            output, pullback = jax.vjp(replace_weight, weights[index])
        jax.block_until_ready((output, pullback))
        if target is None:
            return lambda _: backward(pullback, cotangent)
        return lambda _: backward(pullback, cotangent)[0]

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

    sources = (image, *weights)

    def derivative(output, retain_graph=False, target=None):
        selected = sources if target is None else (sources[target],)
        values = torch.autograd.grad(
            output, selected, grad_outputs=cotangent, retain_graph=retain_graph
        )
        if target is not None:
            return values[0]
        dx, *dw = values
        return dx, tuple(dw)

    def prepare_backward(target=None):
        output = layer(image)
        ready(None)
        return lambda _: derivative(output, retain_graph=True, target=target)

    ready(None)
    return forward, prepare_backward, lambda _: derivative(layer(image)), ready


def _tensorflow_calls(layer, image, cotangent, device):
    import tensorflow as tf

    tf.config.experimental.set_synchronous_execution(True)
    image, cotangent = tf.convert_to_tensor(image), tf.convert_to_tensor(cotangent)
    sources = (image, *(variable.value for variable in layer.trainable_variables))
    for value in (*sources, cotangent):
        actual = tf.DeviceSpec.from_string(value.device)
        if (actual.device_type, actual.device_index) != (device.device_type, device.device_index):
            raise ValueError("TensorFlow operator inputs and parameters must be device-resident.")

    def record(selected, persistent=False):
        with tf.GradientTape(persistent=persistent, watch_accessed_variables=False) as tape:
            tape.watch(selected)
            output = layer(image)
        return tape, output

    def combined(_):
        tape, output = record(sources)
        dx, *dw = tape.gradient(output, sources, output_gradients=cotangent)
        return dx, tuple(dw)

    def ready(_):
        # Synchronous eager dispatch alone does not fence the GPU stream.
        tf.test.experimental.sync_devices()

    def prepare_backward(target=None):
        selected = sources if target is None else (sources[target],)
        tape, output = record(selected, persistent=True)
        ready(None)

        def backward(_):
            dx, *dw = tape.gradient(output, selected, output_gradients=cotangent)
            return (dx, tuple(dw)) if target is None else dx

        return backward

    ready(None)
    return lambda _: layer(image), prepare_backward, combined, ready


def _profile(args, case: _Operator, root: Path, device, dtype: str) -> dict:
    from keras import ops

    layer, weights = _layer(case)
    image, cotangent = _fixtures(case, dtype)
    calls = {"jax": _jax_calls, "torch": _torch_calls, "tensorflow": _tensorflow_calls}[args.stage]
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
    actual_dtype = getattr(output.dtype, "name", str(output.dtype).split(".")[-1])
    if tuple(output.shape) != case.output_shape or actual_dtype != dtype:
        raise ValueError(f"Unexpected output for {case.name}: {output.shape}, {actual_dtype}.")
    arrays = {"output": ops.convert_to_numpy(output)}
    for index, (gradient, cached) in enumerate(
        zip((dx, *dw), (cached_dx, *cached_dw), strict=True)
    ):
        gradient, cached = ops.convert_to_numpy(gradient), ops.convert_to_numpy(cached)
        name = "input_gradient" if index == 0 else f"weight_gradient_{index - 1}"
        arrays[name] = gradient
        if _relative_l2({name: gradient}, {name: cached}, [name]) > 0.05:
            raise ValueError(f"Cached and combined VJPs disagree for {case.name}/{name}.")
    if args.decoder_sweep:
        report["selected_backward"] = {}
        report["selected_backward_relative_l2"] = {}
        del backward, output, dx, dw, cached_dx, cached_dw
        for index, target in enumerate(_TRANSPOSE_GRADIENTS):
            selected = prepare_backward(index)
            report["selected_backward"][target] = _measure(selected, ready, **budget)
            value = selected(0)
            ready(value)
            reference = "input_gradient" if index == 0 else f"weight_gradient_{index - 1}"
            error = _relative_l2(arrays, {reference: ops.convert_to_numpy(value)}, [reference])
            report["selected_backward_relative_l2"][target] = error
            if error > 0.05:
                raise ValueError(f"Selected and combined VJPs disagree for {case.name}/{target}.")
            del selected, value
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
    elif args.stage == "torch":
        import torch

        if args.device == "gpu" and torch.cuda.device_count() != 1:
            raise ValueError("Use one visible Torch GPU.")
        device = torch.device("cuda:0" if args.device == "gpu" else "cpu")
        runtime = torch.__version__
        device_name = torch.cuda.get_device_name(device) if args.device == "gpu" else "cpu"
    else:
        import tensorflow as tf

        devices = tf.config.list_physical_devices("GPU")
        if args.device == "gpu":
            if len(devices) != 1:
                raise ValueError("Use one visible TensorFlow GPU.")
            tf.config.experimental.set_memory_growth(devices[0], True)
            tf.config.set_soft_device_placement(False)
            device_name = tf.config.experimental.get_device_details(devices[0])["device_name"]
        else:
            device_name = "cpu"
        device = tf.DeviceSpec(device_type=args.device.upper(), device_index=0)
        runtime = tf.__version__

    precision = "mixed_float16" if args.device == "gpu" else "float32"
    keras.mixed_precision.set_global_policy(precision)
    dtype = keras.mixed_precision.global_policy().compute_dtype
    report = {
        "device": args.device,
        "device_name": device_name,
        "precision": precision,
        "runtime": runtime,
        "keras_version": keras.__version__,
        "execution": "jit" if args.stage == "jax" else "eager",
        "operators": {},
    }
    make_cases = _decoder_cases if args.decoder_sweep else _cases
    with keras.device("gpu:0" if args.device == "gpu" else "cpu"):
        for case in make_cases(args.batch_size, args.spatial_size):
            print(f"Profiling {args.stage}/{case.name}: {case.input_shape}", flush=True)
            report["operators"][case.name] = _profile(args, case, root, device, dtype)
    _write_json(root / f"operators_{args.stage}.json", report)


def _audit_pair(root, candidate, reference, arm) -> dict:
    for key in ("device", "precision", "keras_version"):
        if reference.get(key) != arm.get(key):
            raise ValueError(f"The operator arms used different {key} settings.")
    if reference["device"] == "gpu" and reference["device_name"] != arm["device_name"]:
        raise ValueError("The operator arms used different GPUs.")
    if reference["operators"].keys() != arm["operators"].keys() or not reference["operators"]:
        raise ValueError("The operator arms did not run the same nonempty set of cases.")

    audits = {}
    for name, left in reference["operators"].items():
        right = arm["operators"][name]
        if left["controls"] != right["controls"]:
            raise ValueError(f"Input or parameter controls do not match for {name}.")
        left_selected, right_selected = (op.get("selected_backward", {}) for op in (left, right))
        if left_selected.keys() != right_selected.keys():
            raise ValueError(f"The selected gradients do not match for {name}.")
        for phase in (*_PHASES, *left_selected):
            lhs, rhs = (
                (left[phase], right[phase])
                if phase in _PHASES
                else (left_selected[phase], right_selected[phase])
            )
            if any(lhs[key] != rhs[key] for key in ("warmup_calls", "timed_calls")):
                raise ValueError(f"The timing budget does not match for {name}/{phase}.")
        with (
            np.load(root / f"jax_{name}.npz", allow_pickle=False) as x,
            np.load(root / f"{candidate}_{name}.npz", allow_pickle=False) as y,
        ):
            if set(x.files) != set(y.files) or not {"output", "input_gradient"} <= set(x.files):
                raise ValueError(f"Output and gradient structures do not match for {name}.")
            errors = {key: _relative_l2(x, y, [key]) for key in x.files}
        audits[name] = {
            "relative_l2": errors,
            "passes": all(error <= 0.05 for error in errors.values()),
        }
    return audits


def _compare(root: Path, backends: tuple[str, ...] = ("jax", "torch")) -> dict:
    arms = {name: _read_json(root / f"operators_{name}.json") for name in backends}
    audits = {
        name: _audit_pair(root, name, arms["jax"], arm)
        for name, arm in arms.items()
        if name != "jax"
    }
    return {
        "arms": arms,
        "audits": audits,
        "passes": all(audit["passes"] for pair in audits.values() for audit in pair.values()),
    }


def main() -> None:
    """Run each backend in a separate process, then compare times and numerics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*_BACKENDS, "compare"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--spatial-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--decoder-sweep", action="store_true")
    parser.add_argument(
        "--include-tensorflow", action="store_true", help="Audit TensorFlow in compare."
    )
    args = parser.parse_args()
    if min(args.batch_size, args.warmup, args.steps) < 1:
        parser.error("Batch size, warmup, and steps must be positive.")
    if args.spatial_size < 2 or args.spatial_size % 2:
        parser.error("Spatial size must be positive and even for the transpose convolution.")
    if args.decoder_sweep and args.spatial_size % 4:
        parser.error("The decoder sweep requires a spatial size divisible by four.")
    root = args.work_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == "compare":
        comparison = _compare(root, _BACKENDS if args.include_tensorflow else ("jax", "torch"))
        _write_json(args.output or root / "operator_profile.json", comparison)
        if not comparison["passes"]:
            raise RuntimeError("The operator numerical audit exceeded its tolerance.")
    else:
        _run(args, root)


if __name__ == "__main__":
    main()
