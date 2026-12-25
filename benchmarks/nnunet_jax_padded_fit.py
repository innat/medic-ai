"""Compare resident 3D nnU-Net training with opt-in JAX decoder padding."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.nnunet_fit_batches import _array_digest
from benchmarks.nnunet_matched_backend import (
    _freeze,
    _jax_functions,
    _relative_l2,
    _restore,
    _save_numerical_audit,
)
from benchmarks.nnunet_paired_brats import _CONFIG, _profile_fit, _read_json, _write_json
from benchmarks.nnunet_resident_step import _jax_calls, _measure, _read_batches

_INFERENCE_RELATIVE_L2_LIMIT = 0.001
_CANDIDATES = ("padded", "shuffle", "shuffle_all")


def _shuffle_conv3d_transpose(image, kernel, bias):
    """Project eight disjoint output voxels per input voxel, then interleave them."""
    from jax import numpy as jnp

    batch, depth, height, width, in_channels = image.shape
    out_channels = bias.shape[0]
    # Keras stores transpose kernels as (kd, kh, kw, out, in).
    projection = kernel.astype(image.dtype).transpose(4, 0, 1, 2, 3)
    projection = projection.reshape(in_channels, 8 * out_channels)
    voxels = jnp.matmul(image, projection)
    voxels = voxels.reshape(batch, depth, height, width, 2, 2, 2, out_channels)
    voxels = voxels.transpose(0, 1, 4, 2, 5, 3, 6, 7)
    return voxels.reshape(batch, 2 * depth, 2 * height, 2 * width, out_channels) + bias.astype(
        image.dtype
    )


def _decoder_implementation(name: str):
    from medicai.trainers.nnunet.models import blocks

    if name in ("shuffle", "shuffle_all"):
        return patch.object(blocks, "_padded_conv3d_transpose", _shuffle_conv3d_transpose)
    return nullcontext()


def _recipe(enabled, *, include_highest=False):
    from medicai.trainers.nnunet import nnUNetTrainer
    from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config

    class PaddedDecoderRecipe(nnUNetTrainer):
        def create_network(self, network_context):
            model = build_unet_from_config(
                network_context.plan_config, jax_padded_upsampling=self.enabled
            )
            if self.include_highest:
                block = model.decoder_blocks[-1]
                if block.up_conv.strides != (2, 2, 2):
                    raise ValueError(
                        "Highest-stage shuffle requires an isotropic stride-two decoder."
                    )
                # Benchmark only; the production builder still excludes this stage.
                block.jax_padded_upsampling = True
            return model

        def architecture_config(self, network_context):
            return {
                **super().architecture_config(network_context),
                "jax_padded_upsampling": self.enabled,
                **({"benchmark_shuffle_highest": True} if self.include_highest else {}),
            }

    recipe = PaddedDecoderRecipe()
    recipe.enabled = enabled
    recipe.include_highest = include_highest
    return recipe


def _compiled_model(root, enabled=False, *, include_highest=False):
    from medicai.trainers.nnunet import nnUNetPipeline
    from medicai.trainers.nnunet.utils.config import TrainingConfig, nnUNetPlan

    pipeline = nnUNetPipeline(
        root / "source", trainer=_recipe(enabled, include_highest=include_highest)
    )
    pipeline.set_configuration(_CONFIG)
    trainer = pipeline._create_trainer(
        plan=nnUNetPlan.from_json(pipeline.plan_path),
        train_config=TrainingConfig(checkpoint_dir=str(pipeline.output_path)),
        fold=0,
    )
    trainer.compile(jit_compile=True)
    return trainer.model


def _run_arm(args, root: Path, *, measure_training=None, report_path: Path | None = None) -> None:
    import jax
    import keras

    devices = jax.devices(args.device)
    if args.device == "gpu" and len(devices) != 1:
        raise ValueError("Use one visible GPU per benchmark process.")
    device = devices[0]
    batches, digests = _read_batches(root, args.batches)
    report_path = report_path or root / f"padded_fit_{args.stage}.json"
    prepared = _read_json(root / "prepared.json")
    if prepared["inputs"] != digests:
        raise ValueError("The resident inputs do not match their prepared manifest.")
    target_digests = [{key: _array_digest(value) for key, value in y.items()} for _, y in batches]
    enabled = args.stage in _CANDIDATES
    include_highest = args.stage == "shuffle_all"
    with keras.device(f"{args.device}:0"), _decoder_implementation(args.stage):
        model = _compiled_model(root, enabled, include_highest=include_highest)
        weights = _restore(root, model)
        stages = [
            index for index, block in enumerate(model.decoder_blocks) if block.jax_padded_upsampling
        ]
        highest = len(model.decoder_blocks) - 1
        if bool(stages) != enabled or (highest in stages) != include_highest:
            raise ValueError(f"Unexpected decoder stages for {args.stage}: {stages}.")

        resident = jax.device_put(batches, device)
        train, ready, updates, train_forward, state = _jax_calls(model, resident)
        report = {
            "inputs": digests,
            "targets": target_digests,
            "weight_digests": weights,
            "model_parameters": model.count_params(),
            "geometry": prepared["effective_geometry"],
            "precision": keras.mixed_precision.global_policy().name,
            "device": device.device_kind,
            "runtime": jax.__version__,
            "highest_decoder_stage": highest,
            "padded_decoder_stages": stages,
        }
        if measure_training is not None:
            try:
                report["training_step"] = measure_training(train, ready, updates, device, report)
            finally:
                _write_json(report_path, report)
            return
        with _profile_fit(report) if args.device == "gpu" else nullcontext():
            report["training_step"] = _measure(
                train,
                ready,
                batches=len(batches),
                warmup=args.warmup,
                steps=args.steps,
                updates=updates,
            )
        report["allocator_peak_bytes_in_use"] = (device.memory_stats() or {}).get(
            "peak_bytes_in_use"
        )
        # Preserve completed step timings if the separate audit runs out of memory.
        _write_json(report_path, report)
        del train, ready, updates, train_forward, state

        # The JAX train function donates its argument buffers. Reload the initial
        # weights for the same-point numerical audit instead of reading donated buffers.
        _restore(root, model)
        images = [image for image, _ in resident]
        forward, gradient, ready = _jax_functions(model, images, device)
        report["training_audit"] = _save_numerical_audit(
            root, args.stage, model, forward, gradient, ready
        )
        if not getattr(args, "training_only", False):
            inference = np.asarray(model.predict_logits(images[0]))
            report["inference_digest"] = _array_digest(inference)
            np.save(root / f"{args.stage}_inference.npy", inference, allow_pickle=False)
    _write_json(report_path, report)


def _compare_inference(root: Path, arms: dict, baseline: str, candidate: str) -> dict:
    arrays = {}
    for name, arm in arms.items():
        output = np.load(root / f"{name}_inference.npy", mmap_mode="r", allow_pickle=False)
        if _array_digest(output) != arm["inference_digest"]:
            raise ValueError(f"The {name} inference artifact does not match its digest.")
        arrays[name] = output
    return _inference_drift(arrays[baseline], arrays[candidate])


def _inference_drift(left, right) -> dict:
    if left.dtype != right.dtype:
        raise ValueError("The inference logit dtypes differ.")
    error = _relative_l2({"logits": left}, {"logits": right}, ["logits"])
    return {
        "inference_exact_match": _array_digest(left) == _array_digest(right),
        "inference_relative_l2": error,
        "inference_max_abs": float(np.max(np.abs(np.subtract(left, right, dtype=np.float32)))),
        "inference_matches": error <= _INFERENCE_RELATIVE_L2_LIMIT,
    }


def _compare(
    root: Path, *, baseline: str = "native", candidate: str = "padded", training_only: bool = False
) -> dict:
    arms = {name: _read_json(root / f"padded_fit_{name}.json") for name in (baseline, candidate)}
    reference, alternative = arms.values()
    for key in (
        "inputs",
        "targets",
        "weight_digests",
        "model_parameters",
        "geometry",
        "precision",
        "device",
        "runtime",
    ):
        if reference[key] != alternative[key]:
            raise ValueError(f"The matched training controls differ on {key}.")
    reference_stages = reference["padded_decoder_stages"]
    alternative_stages = alternative["padded_decoder_stages"]
    if bool(reference_stages) != (baseline == "shuffle") or not alternative_stages:
        raise ValueError("The two training arms did not select the intended decoder paths.")
    if candidate == "shuffle_all":
        highest = alternative["highest_decoder_stage"]
        if highest not in alternative_stages or reference["highest_decoder_stage"] != highest:
            raise ValueError(
                "The all-stage comparison must include the same highest-resolution stage."
            )
        if baseline == "shuffle" and alternative_stages != [*reference_stages, highest]:
            raise ValueError("The highest-resolution stage must be the only added shuffle stage.")
    for key in ("timed_calls", "warmup_calls", "timed_optimizer_updates"):
        if reference["training_step"][key] != alternative["training_step"][key]:
            raise ValueError(f"The training arms differ on {key}.")
    left_loss, right_loss = (arm["training_step"]["final_loss"] for arm in arms.values())
    loss_error = abs(left_loss - right_loss) / max(abs(left_loss), abs(right_loss), 1e-8)
    inference = {} if training_only else _compare_inference(root, arms, baseline, candidate)
    with (
        np.load(root / f"{baseline}_audit.npz", allow_pickle=False) as left,
        np.load(root / f"{candidate}_audit.npz", allow_pickle=False) as right,
    ):
        if set(left.files) != set(right.files):
            raise ValueError("The training gradient structures differ.")
        logit_error = _relative_l2(left, right, ["logits"])
        gradient_error = _relative_l2(left, right, [key for key in left.files if key != "logits"])
    return {
        "arms": arms,
        **inference,
        "logit_relative_l2": logit_error,
        "gradient_relative_l2": gradient_error,
        "final_training_loss_relative_difference": loss_error,
        "passes": inference.get("inference_matches", True)
        and logit_error <= 0.01
        and gradient_error <= 0.02
        and loss_error <= 0.02,
    }


def main() -> None:
    """Freeze one set of weights, time each JAX arm, then audit the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "native", *_CANDIDATES, "compare"))
    parser.add_argument("--baseline", choices=("native", "shuffle"), default="native")
    parser.add_argument("--candidate", choices=_CANDIDATES, default="padded")
    parser.add_argument("--training-only", action="store_true", help="Skip the inference audit.")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    if args.stage == "compare" and args.baseline == "shuffle" and args.candidate != "shuffle_all":
        parser.error("The shuffle baseline is only for comparison with shuffle_all.")
    if (
        args.stage == "shuffle_all" or (args.stage == "compare" and args.candidate == "shuffle_all")
    ) and not args.training_only:
        parser.error("The all-stage shuffle experiment requires --training-only.")
    if min(args.batches, args.warmup, args.steps) < 1:
        parser.error("Use positive batch and timing counts.")
    root = args.work_dir.resolve()
    if args.stage == "compare":
        audit = _compare(
            root, baseline=args.baseline, candidate=args.candidate, training_only=args.training_only
        )
        _write_json(args.output or root / "padded_fit.json", audit)
        if not audit["passes"]:
            raise RuntimeError("The matched full-network numerical audit exceeded tolerance.")
        return

    import keras

    if keras.config.backend() != "jax":
        parser.error("Launch with KERAS_BACKEND=jax.")
    keras.utils.set_random_seed(19)
    keras.mixed_precision.set_global_policy("mixed_float16" if args.device == "gpu" else "float32")
    if args.stage == "freeze":
        _freeze(root, build_model=_compiled_model)
    else:
        _run_arm(args, root)


if __name__ == "__main__":
    main()
