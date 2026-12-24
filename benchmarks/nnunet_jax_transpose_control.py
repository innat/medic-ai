"""Compare Keras and native JAX Conv3DTranspose, optionally with explicit padding."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.nnunet_fit_batches import _array_digest
from benchmarks.nnunet_matched_backend import _relative_l2
from benchmarks.nnunet_operator_profile import _decoder_cases, _fixtures, _layer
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


def _explicit_padding_forward(image, weights):
    from jax import lax
    from jax import numpy as jnp

    kernel, bias = (value.astype(image.dtype) for value in weights)
    # For kernel 2, stride 2, SAME: insert zeros in place of lhs dilation.
    # Work around jax-ml/jax#31662; retire this path if upstream fixes the lowering.
    interior = ((0, 0, 1),) * 3
    expanded = lax.pad(image, jnp.zeros((), image.dtype), ((0, 0, 0), *interior, (0, 0, 0)))
    result = lax.conv_general_dilated(
        expanded,
        jnp.flip(kernel, axis=(0, 1, 2)).swapaxes(-1, -2),
        window_strides=(1, 1, 1),
        padding=((1, 1),) * 3,
        dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
    )
    return result + bias.reshape((1, 1, 1, 1, -1))


def _compiled_memory(executable) -> dict | None:
    memory = executable.memory_analysis()
    if memory is None:
        return None
    return {
        "arguments": memory.argument_size_in_bytes,
        "output": memory.output_size_in_bytes,
        "temporary": memory.temp_size_in_bytes,
        "alias": memory.alias_size_in_bytes,
    }


def _profile_arm(name, apply, image, weights, cotangent, output, budget, memory_device=None):
    import jax

    forward = jax.jit(apply)

    @jax.jit
    def backward(pullback, dy):
        return pullback(dy)

    @jax.jit
    def forward_backward(image, weights, dy):
        activation, pullback = jax.vjp(forward, image, weights)
        return activation, pullback(dy)

    def time_forward_backward():
        return _measure(
            lambda _: forward_backward(image, weights, cotangent), jax.block_until_ready, **budget
        )

    report = {}
    if memory_device is not None:
        # In an isolated process measure the peak before retaining any separate VJP state.
        report["forward_backward"] = time_forward_backward()
        report["forward_backward_allocator_peak_bytes_in_use"] = (
            memory_device.memory_stats() or {}
        ).get("peak_bytes_in_use")
    report["forward"] = _measure(lambda _: forward(image, weights), jax.block_until_ready, **budget)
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
    if memory_device is None:
        report["forward_backward"] = time_forward_backward()

    # Export the actual cached kernel VJP after timing, without folding the inputs into constants.
    lowered = backward.lower(kernel_pullback, cotangent)
    stablehlo = str(lowered.compiler_ir(dialect="stablehlo"))
    (output / f"{name}_kernel.stablehlo.mlir").write_text(stablehlo, encoding="utf-8")
    kernel_executable = lowered.compile()
    (output / f"{name}_kernel.optimized.hlo.txt").write_text(
        kernel_executable.as_text(), encoding="utf-8"
    )
    report["compiled_memory_bytes"] = {
        "forward": _compiled_memory(forward.lower(image, weights).compile()),
        "backward": _compiled_memory(backward.lower(all_pullback, cotangent).compile()),
        "kernel_backward": _compiled_memory(kernel_executable),
        "forward_backward": _compiled_memory(
            forward_backward.lower(image, weights, cotangent).compile()
        ),
    }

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
    combined_output, (combined_dx, (combined_dk, combined_db)) = forward_backward(
        image, weights, cotangent
    )
    report["combined_backward_relative_l2"] = {
        key: _relative_l2(arrays, {key: np.asarray(value)}, [key])
        for key, value in zip(
            ("output", "input", "kernel", "bias"),
            (combined_output, combined_dx, combined_dk, combined_db),
            strict=True,
        )
    }
    return report, arrays


def _compare_case(
    case,
    device,
    output: Path,
    *,
    warmup: int,
    steps: int,
    include_explicit_padding: bool = False,
    only_arm: str | None = None,
) -> dict:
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
    paths = {"keras": keras_forward, "native": _native_forward}
    if include_explicit_padding or only_arm == "explicit_padding":
        paths["explicit_padding"] = _explicit_padding_forward
    if only_arm is not None:
        paths = {only_arm: paths[only_arm]}
    for name, forward in paths.items():
        reports[name], arrays[name] = _profile_arm(
            name,
            forward,
            image,
            weights,
            cotangent,
            output,
            budget,
            memory_device=device if only_arm is not None else None,
        )
        activation = arrays[name]["output"]
        if activation.shape != case.output_shape or activation.dtype != np.dtype(dtype):
            raise ValueError(f"Unexpected {name} output: {activation.shape}, {activation.dtype}.")
    errors = {
        key: _relative_l2(arrays["keras"], arrays["native"], [key])
        for key in arrays.get("keras", ())
    }
    explicit_errors = (
        {
            key: _relative_l2(arrays["native"], arrays["explicit_padding"], [key])
            for key in arrays["explicit_padding"]
        }
        if "native" in arrays and "explicit_padding" in arrays
        else {}
    )
    result = {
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
        "passes": (
            all(error <= 0.001 for error in errors.values())
            and all(error <= 0.005 for error in explicit_errors.values())
            and all(r["kernel_split_relative_l2"] <= 0.001 for r in reports.values())
            and all(
                error <= 0.005
                for r in reports.values()
                for error in r["combined_backward_relative_l2"].values()
            )
        ),
    }
    if explicit_errors:
        result["explicit_padding_relative_l2"] = explicit_errors
    return result


def main() -> None:
    """Time the selected arms and save the numerical result and compiled kernel VJP."""
    import jax
    import jaxlib
    import keras

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--spatial-size", type=int, default=64, help="Middle-stage output depth, height and width."
    )
    parser.add_argument("--decoder-stage", choices=("small", "middle", "large"), default="middle")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    arms = parser.add_mutually_exclusive_group()
    arms.add_argument("--explicit-padding", action="store_true", help="Include the workaround arm.")
    arms.add_argument(
        "--only-arm",
        choices=("native", "explicit_padding"),
        help="Measure allocator high-water mark in a fresh process.",
    )
    args = parser.parse_args()
    if (
        min(args.batch_size, args.warmup, args.steps) < 1
        or args.spatial_size < 2
        or args.spatial_size % 2
    ):
        parser.error("Use positive counts and an even spatial size of at least two.")
    if keras.config.backend() != "jax":
        parser.error("Launch with KERAS_BACKEND=jax.")
    if args.decoder_stage == "small" and args.spatial_size % 4:
        parser.error("The small decoder stage requires a spatial size divisible by four.")
    devices = jax.devices(args.device)
    if args.device == "gpu" and len(devices) != 1:
        parser.error("Use one visible GPU.")
    device = devices[0]
    policy = "mixed_float16" if args.device == "gpu" else "float32"
    keras.mixed_precision.set_global_policy(policy)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    case = _decoder_cases(args.batch_size, args.spatial_size)[
        ("small", "middle", "large").index(args.decoder_stage)
    ]
    with keras.device(f"{args.device}:0"):
        comparison = _compare_case(
            case,
            device,
            args.output_dir,
            warmup=args.warmup,
            steps=args.steps,
            include_explicit_padding=args.explicit_padding,
            only_arm=args.only_arm,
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
        raise RuntimeError("The JAX transpose-convolution numerical audit did not pass.")


if __name__ == "__main__":
    main()
