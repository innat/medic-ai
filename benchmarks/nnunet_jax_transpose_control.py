"""Compare Keras Conv3DTranspose with the equivalent native JAX primitive."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.nnunet_fit_batches import _array_digest
from benchmarks.nnunet_matched_backend import _relative_l2
from benchmarks.nnunet_operator_profile import _cases, _fixtures, _layer
from benchmarks.nnunet_paired_brats import _write_json
from benchmarks.nnunet_resident_step import _measure


def _native_forward(image, weights):
    from jax import lax

    kernel, bias = (value.astype(image.dtype) for value in weights)
    result = lax.conv_transpose(
        image,
        kernel,
        strides=(2, 2, 2),
        padding="SAME",
        dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
        transpose_kernel=True,
    )
    return result + bias.reshape((1, 1, 1, 1, -1))


def _profile_arm(name, apply, image, weights, cotangent, output, budget):
    import jax

    forward = jax.jit(apply)

    @jax.jit
    def backward(pullback, dy):
        return pullback(dy)

    report = {
        "forward": _measure(lambda _: forward(image, weights), jax.block_until_ready, **budget),
    }
    activation, all_pullback = jax.vjp(forward, image, weights)
    kernel_activation, kernel_pullback = jax.vjp(
        lambda kernel: forward(image, (kernel, weights[1])), weights[0]
    )
    jax.block_until_ready((activation, kernel_activation, all_pullback, kernel_pullback))
    report["backward"] = _measure(
        lambda _: backward(all_pullback, cotangent), jax.block_until_ready, **budget
    )
    report["kernel_backward"] = _measure(
        lambda _: backward(kernel_pullback, cotangent)[0], jax.block_until_ready, **budget
    )

    # Export the actual cached kernel VJP after timing, without folding the inputs into constants.
    lowered = backward.lower(kernel_pullback, cotangent)
    stablehlo = str(lowered.compiler_ir(dialect="stablehlo"))
    (output / f"{name}_kernel.stablehlo.mlir").write_text(stablehlo, encoding="utf-8")
    optimized = lowered.compile().as_text()
    (output / f"{name}_kernel.optimized.hlo.txt").write_text(optimized, encoding="utf-8")

    dx, (dk, db) = backward(all_pullback, cotangent)
    (dk_only,) = backward(kernel_pullback, cotangent)
    arrays = dict(
        zip(
            ("output", "input", "kernel", "bias", "kernel_only"),
            map(np.asarray, (activation, dx, dk, db, dk_only)),
            strict=True,
        )
    )
    report["kernel_split_relative_l2"] = _relative_l2(
        {"k": arrays["kernel"]}, {"k": arrays["kernel_only"]}, ["k"]
    )
    return report, arrays


def _compare_case(case, device, output: Path, *, warmup: int, steps: int) -> dict:
    import jax
    import keras

    model, digests = _layer(case)

    def keras_forward(image, weights):
        return model.stateless_call(weights, (), image)[0]

    dtype = keras.mixed_precision.global_policy().compute_dtype
    image, cotangent = _fixtures(case, dtype)
    input_digest, cotangent_digest = _array_digest(image), _array_digest(cotangent)
    image, cotangent = jax.device_put((image, cotangent), device)
    weights = tuple(variable.value for variable in model.trainable_variables)
    if any(value.device != device for value in (image, cotangent, *weights)):
        raise ValueError("The inputs and parameters must be resident on the benchmark device.")
    jax.block_until_ready((image, cotangent, weights))
    budget = {"batches": 1, "warmup": warmup, "steps": steps}
    reports, arrays = {}, {}
    for name, forward in (("keras", keras_forward), ("native", _native_forward)):
        reports[name], arrays[name] = _profile_arm(
            name, forward, image, weights, cotangent, output, budget
        )
        activation = arrays[name]["output"]
        if activation.shape != case.output_shape or activation.dtype != np.dtype(dtype):
            raise ValueError(f"Unexpected {name} output: {activation.shape}, {activation.dtype}.")
    errors = {
        key: _relative_l2(arrays["keras"], arrays["native"], [key]) for key in arrays["keras"]
    }
    return {
        "controls": {
            "input_shape": case.input_shape,
            "output_shape": case.output_shape,
            "output_dtype": dtype,
            "image_digest": input_digest,
            "cotangent_digest": cotangent_digest,
            "weight_digests": digests,
        },
        "arms": reports,
        "relative_l2": errors,
        "passes": max(
            (*errors.values(), *(r["kernel_split_relative_l2"] for r in reports.values()))
        )
        <= 0.001,
    }


def main() -> None:
    """Time both arms and save the numerical result and compiled kernel VJP."""
    import jax
    import jaxlib
    import keras

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--spatial-size", type=int, default=64, help="Output depth, height and width."
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    if (
        min(args.batch_size, args.warmup, args.steps) < 1
        or args.spatial_size < 2
        or args.spatial_size % 2
    ):
        parser.error("Use positive counts and an even spatial size of at least two.")
    if keras.config.backend() != "jax":
        parser.error("Launch with KERAS_BACKEND=jax.")
    devices = jax.devices(args.device)
    if args.device == "gpu" and len(devices) != 1:
        parser.error("Use one visible GPU.")
    device = devices[0]
    policy = "mixed_float16" if args.device == "gpu" else "float32"
    keras.mixed_precision.set_global_policy(policy)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    case = _cases(args.batch_size, args.spatial_size)[1]
    with keras.device(f"{args.device}:0"):
        comparison = _compare_case(
            case, device, args.output_dir, warmup=args.warmup, steps=args.steps
        )
    comparison.update(
        keras_version=keras.__version__,
        jax_version=jax.__version__,
        jaxlib_version=jaxlib.__version__,
        device=device.device_kind,
        policy=policy,
    )
    _write_json(args.output_dir / "jax_transpose_control.json", comparison)
    if not comparison["passes"]:
        raise RuntimeError("The native JAX control did not match the Keras numerical audit.")


if __name__ == "__main__":
    main()
