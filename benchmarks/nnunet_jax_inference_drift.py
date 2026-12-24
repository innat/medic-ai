"""Separate native JAX inference variability from decoder-workaround drift."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.nnunet_fit_batches import _array_digest
from benchmarks.nnunet_jax_padded_fit import _compiled_model, _inference_drift
from benchmarks.nnunet_matched_backend import _jax_functions, _restore
from benchmarks.nnunet_paired_brats import _read_json, _write_json
from benchmarks.nnunet_resident_step import _jax_calls, _read_batches

_ARMS = ("native_a", "native_b", "padded")
_PHASES = ("cold", "post_train")


def _capture(args, root: Path, output: Path) -> None:
    import jax
    import keras

    devices = jax.devices(args.device)
    if args.device == "gpu" and len(devices) != 1:
        raise ValueError("Expose exactly one GPU per inference probe.")
    device = devices[0]
    batches, inputs = _read_batches(root, args.batches)
    prepared = _read_json(root / "prepared.json")
    if prepared["inputs"] != inputs:
        raise ValueError("The batches differ from the prepared input manifest.")
    report = {
        "controls": {
            "inputs": inputs,
            "targets": [
                {key: _array_digest(value) for key, value in y.items()} for _, y in batches
            ],
            "geometry": prepared["effective_geometry"],
            "device": device.device_kind,
            "runtime": jax.__version__,
            "keras_version": keras.__version__,
            "precision": keras.mixed_precision.global_policy().name,
        },
        "optimizer_updates": 0,
        "training_steps": args.training_steps if args.phase == "post_train" else 0,
    }
    with keras.device(f"{args.device}:0"):
        model = _compiled_model(root, enabled=args.arm == "padded")
        digests = _restore(root, model)
        report["controls"]["weight_digests"] = digests
        report["padded_decoder_stages"] = [
            index for index, block in enumerate(model.decoder_blocks) if block.jax_padded_upsampling
        ]
        resident = jax.device_put(batches, device)
        images = [x for x, _ in resident]
        if args.phase == "post_train":
            train, ready, updates, forward, state = _jax_calls(model, resident)
            before = updates()
            for step in range(args.training_steps):
                loss = train(step % len(resident))
                ready(loss)
            report["optimizer_updates"] = updates() - before
            report["post_train_loss"] = float(loss)
            if not np.isfinite(report["post_train_loss"]):
                raise RuntimeError("The training history ended with nonfinite loss.")
            del train, ready, updates, forward, state
            # Match the v99 inference history without reusing a pre-training executable.
            _restore(root, model)
            forward, gradient, ready = _jax_functions(model, images, device)
            ready((forward(0), gradient(0)))
            del forward, gradient, ready

        label = f"{args.phase}_{args.arm}"
        report["inference_digests"] = []
        for index in range(2):
            logits = np.asarray(model.predict_logits(images[0]))
            if not np.isfinite(logits).all():
                raise RuntimeError(f"{label} returned nonfinite inference logits.")
            report["inference_digests"].append(_array_digest(logits))
            np.save(output / f"{label}_{index}.npy", logits, allow_pickle=False)
        _write_json(output / f"{label}.json", report)


def _drift(left, right) -> dict:
    stats = _inference_drift(left, right)
    # Diagnostic for BraTS region logits, not decoded source-space quality.
    changed = (left > 0) != (right > 0)
    stats["raw_region_entries_changed"] = int(np.count_nonzero(changed))
    stats["raw_voxels_changed"] = int(np.count_nonzero(np.any(changed, axis=-1)))
    stats["raw_voxel_changed_fraction"] = stats["raw_voxels_changed"] / changed[..., 0].size
    return stats


def _compare(output: Path) -> dict:
    captures, arrays = {}, {}
    controls = None
    for phase in _PHASES:
        counts = set()
        for arm in _ARMS:
            label = f"{phase}_{arm}"
            report = _read_json(output / f"{label}.json")
            captures[label] = report
            if controls is None:
                controls = report["controls"]
            if report["controls"] != controls:
                raise ValueError(f"Mismatched inference controls for {label}.")
            if bool(report["padded_decoder_stages"]) != (arm == "padded"):
                raise ValueError(f"Unexpected decoder path for {label}.")
            counts.add((report["training_steps"], report["optimizer_updates"]))
            values = tuple(
                np.load(output / f"{label}_{i}.npy", mmap_mode="r", allow_pickle=False)
                for i in range(2)
            )
            if [_array_digest(value) for value in values] != report["inference_digests"]:
                raise ValueError(f"Unexpected inference artifact for {label}.")
            arrays[label] = values
        if len(counts) != 1:
            raise ValueError(f"Mismatched training histories for {phase}.")
        steps, updates = counts.pop()
        if (phase == "cold" and (steps, updates) != (0, 0)) or (
            phase == "post_train" and not 0 < updates <= steps
        ):
            raise ValueError(f"Invalid training history for {phase}.")

    return {
        "captures": captures,
        "between_processes": {
            phase: {
                f"{a}_vs_{b}": _drift(arrays[f"{phase}_{a}"][0], arrays[f"{phase}_{b}"][0])
                for a, b in combinations(_ARMS, 2)
            }
            for phase in _PHASES
        },
        "same_process_repeats": {label: _drift(*values) for label, values in arrays.items()},
        "cold_vs_post_train": {
            arm: _drift(arrays[f"cold_{arm}"][0], arrays[f"post_train_{arm}"][0]) for arm in _ARMS
        },
    }


def main() -> None:
    """Capture one fresh-process inference pair, or compare the completed diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "compare"))
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--arm", choices=_ARMS)
    parser.add_argument("--phase", choices=_PHASES)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--training-steps", type=int, default=20)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.stage == "compare":
        _write_json(output / "inference_drift.json", _compare(output))
        return
    if (
        not (args.work_dir and args.arm and args.phase)
        or min(args.batches, args.training_steps) < 1
    ):
        parser.error("Capture requires work directory, arm, phase, and positive counts.")

    import keras

    if keras.config.backend() != "jax":
        parser.error("Launch with KERAS_BACKEND=jax.")
    keras.utils.set_random_seed(19)
    keras.mixed_precision.set_global_policy("mixed_float16" if args.device == "gpu" else "float32")
    output.mkdir(parents=True, exist_ok=True)
    _capture(args, args.work_dir.resolve(), output)


if __name__ == "__main__":
    main()
