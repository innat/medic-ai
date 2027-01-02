"""Isolate resident tile compute, transfers, stitching, and test-time augmentation."""

import argparse
import json
from collections.abc import Callable
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_batched_sliding_window import (
    medicai_model,
    run_medicai,
    save_window_fixture,
    timed_windows,
)
from benchmarks.trainer_benchmark.nnunet.inference.nnunet_sliding_window_parity import (
    load_frozen_case,
)

ARMS = ("upstream", "resident", "transfers", "windows", "tta")


def measure(
    call: Callable[[Any], Any],
    ready: Callable[[Any], Any],
    repeats: int,
    prepare: Callable[[], Any],
) -> tuple[Any, dict]:
    """Time a synchronized operation; exclude input preparation for each repeat."""
    samples = []
    for _ in range(repeats + 1):
        inputs = prepare()
        started = perf_counter()
        output = call(inputs)
        ready(output)
        samples.append(perf_counter() - started)
    return output, {
        "first_s": samples[0],
        "warm_s": samples[1:],
        "median_warm_s": median(samples[1:]),
    }


def first_tile(image: np.ndarray, patch: tuple[int, ...]) -> np.ndarray:
    """Extract a contiguous single-sample tile, using centered zero padding if needed."""
    extra = [max(0, width - size) for size, width in zip(image.shape[:-1], patch, strict=True)]
    if any(extra):
        image = np.pad(image, (*[(n // 2, n - n // 2) for n in extra], (0, 0)))
    region = tuple(slice(0, width) for width in patch)
    return np.ascontiguousarray(image[region][None], dtype=np.float32)


def score_delta(left: np.ndarray, right: np.ndarray) -> dict:
    """Summarize finite same-model score differences without hiding threshold changes."""
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Expected same-shaped finite logits for comparison.")
    diff = np.abs(left - right)
    return {
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "different_signs": int(np.count_nonzero((left > 0) != (right > 0))),
    }


def read_jax_fixture(args: argparse.Namespace) -> tuple:
    """Load a frozen model without executing the full-size tile shape."""
    import jax
    import keras

    from medicai.trainers.nnunet.preprocessing import hash_source_file

    expected = "gpu" if args.device == "cuda" else "cpu"
    if keras.config.backend() != "jax" or jax.default_backend() != expected:
        raise ValueError(f"This arm requires Keras JAX with an active {expected} device.")
    info = json.loads((args.work / "input.json").read_text(encoding="utf-8"))
    model, network = medicai_model(info)
    checkpoint = args.work / "frozen.weights.h5"
    model.load_weights(checkpoint)
    network.target_spacing = info["spacing"]
    image = np.load(args.work / "input.npy", allow_pickle=False)
    provenance = {
        "case_id": info["case_id"],
        "input_sha256": info["preprocessed_sha256"],
        "checkpoint_sha256": hash_source_file(checkpoint),
        "device": str(jax.devices()[0]),
        "patch_size": network.patch_size,
    }
    return model, network, image, info, provenance


def resident_function(head, example: Any) -> Callable[[Any], Any]:
    """Compile just the stateless tile forward, passing weights as runtime inputs."""
    import jax

    head(example)
    state = (
        [v.value for v in head.trainable_variables],
        [v.value for v in head.non_trainable_variables],
    )

    @jax.jit
    def forward(trainable, non_trainable, tile):
        scores, _ = head.stateless_call(trainable, non_trainable, tile)
        return scores

    return lambda tile: forward(*state, tile)


def run_upstream_reference(args: argparse.Namespace) -> dict:
    """Time upstream's native volume path and an already-device-resident tile."""
    import torch

    predictor, image, provenance = load_frozen_case(args.artifacts, args.dataset_root, args.device)
    network = predictor.network.to(predictor.device).eval()
    patch = tuple(predictor.configuration_manager.patch_size)
    host = first_tile(np.moveaxis(image, 0, -1), patch)
    tile = torch.from_numpy(np.ascontiguousarray(np.moveaxis(host, -1, 1))).to(predictor.device)
    device_image = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
    sync = (lambda _: torch.cuda.synchronize()) if args.device == "cuda" else (lambda _: None)
    with torch.inference_mode():
        _, windows = timed_windows(
            lambda: predictor.predict_sliding_window_return_logits(device_image).cpu().numpy(),
            args.repeats,
            args.device,
        )
        autocast = torch.autocast("cuda") if args.device == "cuda" else nullcontext()
        with autocast:
            _, resident = measure(lambda x: network(x).float(), sync, args.repeats, lambda: tile)
    return {"input": provenance, "windows": windows, "resident": resident}


def run_resident(model, tile: np.ndarray, repeats: int) -> dict:
    """Compare eager dispatch and a compiled graph with the same resident input."""
    import jax

    from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor

    head = FinalOutputPredictor(model, jit_compile=False, score_space="logits")
    resident = jax.device_put(tile).block_until_ready()
    eager, eager_time = measure(
        head.predict_tensor, jax.block_until_ready, repeats, lambda: resident
    )
    compiled, compiled_time = measure(
        resident_function(head, resident), jax.block_until_ready, repeats, lambda: resident
    )
    return {
        "direct": eager_time,
        "compiled": compiled_time,
        "scores": score_delta(np.asarray(eager), np.asarray(compiled)),
    }


def run_transfers(model, tile: np.ndarray, repeats: int) -> dict:
    """Measure synchronized input and output transfers, with no forward in the timed region."""
    import jax

    device, upload = measure(jax.device_put, jax.block_until_ready, repeats, lambda: tile)
    scores = model.predict_logits(device).astype("float32").block_until_ready()
    # Give each download a fresh device result so JAX cannot reuse a cached host copy.
    download_inputs = iter(range(1, repeats + 2))

    def next_device_result():
        return (scores + np.float32(next(download_inputs) * 1e-4)).block_until_ready()

    _, download = measure(np.asarray, lambda _: None, repeats, next_device_result)
    return {
        "h2d": upload,
        "d2h": download,
        "input_bytes": tile.nbytes,
        "output_bytes": scores.nbytes,
    }


def run_windows(model, network, image: np.ndarray, args: argparse.Namespace) -> dict:
    """Measure single-tile volume inference through three same-process execution paths."""
    import jax

    from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor
    from medicai.trainers.nnunet.inference.sliding_window import stitch_windows

    plain = FinalOutputPredictor(model, jit_compile=False, score_space="logits")
    keras_jit = FinalOutputPredictor(model, jit_compile=True, score_space="logits")
    patch = tuple(network.patch_size)

    class BareJit:
        """Run the same tile graph without the Keras prediction iterator."""

        forward = None

        def predict(self, x: np.ndarray) -> np.ndarray:
            resident = jax.device_put(x)
            if self.forward is None:
                self.forward = resident_function(plain, resident)
            return np.asarray(self.forward(resident))

    results = {}
    reference = None
    stats = jax.devices()[0].memory_stats if args.device == "cuda" else None
    for name, head in (("direct", plain), ("bare_jit", BareJit()), ("keras_jit", keras_jit)):
        scores, timing = timed_windows(
            lambda: stitch_windows(
                image, head, patch, n_classes=network.n_classes, overlap=0.5, tiles_per_call=1
            ),
            args.repeats,
            args.device,
            stats,
        )
        if reference is None:
            reference = scores
        results[name] = {**timing, "vs_direct": score_delta(reference, scores)}
    return results


def numpy_tta(
    model, tile: np.ndarray, axes: tuple[int, ...], turns: tuple[int, ...]
) -> tuple[np.ndarray, int]:
    """Build an independent NumPy flip/rotation reference with inverse-order mapping."""
    flips = (group for size in range(len(axes) + 1) for group in combinations(axes, size))
    groups = tuple(flips)
    plane = (-3, -2)
    signature = np.arange(8).reshape(1, 2, 2, 2, 1)
    seen = set()
    total = None
    for turns_count in turns:
        for group in groups:
            key = np.flip(np.rot90(signature, turns_count, plane), group).tobytes()
            if key in seen:
                continue
            seen.add(key)
            image = np.ascontiguousarray(np.flip(np.rot90(tile, turns_count, plane), group))
            logits = np.asarray(model.predict_logits(image), dtype=np.float32)
            aligned = np.rot90(np.flip(logits, group), -turns_count, plane)
            total = aligned.copy() if total is None else total + aligned
    return total / len(seen), len(seen)


def run_tta(model, network, tile: np.ndarray, info: dict, repeats: int) -> dict:
    """Check raw GPU tile logits against independently inverted flip/rot90 views."""
    from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor
    from medicai.trainers.nnunet.inference.tta import TTAConfig

    provenance = {"run_metadata": {"inference_mirror_axes": info["mirror_axes"]}}
    results = []
    for names in (("mirror",), ("rot90",), ("mirror", "rot90")):
        policy = TTAConfig.resolve(names, network, provenance)
        direct = FinalOutputPredictor(model, tta=policy, jit_compile=False, score_space="logits")
        observed, timing = measure(direct.predict, lambda _: None, repeats, lambda: tile)
        axes = tuple(axis + 1 for axis in policy.mirror_axes)
        expected, count = numpy_tta(model, tile, axes, (0, 1, 2, 3) if "rot90" in names else (0,))
        if count != len(policy.views):
            raise RuntimeError(
                f"Unexpected view count for {names}: {len(policy.views)} vs {count}."
            )
        np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=1e-5)
        result = {
            "tta": names,
            "views": count,
            "direct": timing,
            "vs_numpy": score_delta(expected, observed),
        }
        if names == ("rot90",):
            compiled = FinalOutputPredictor(
                model, tta=policy, jit_compile=True, score_space="logits"
            )
            output, compiled_timing = measure(
                compiled.predict, lambda _: None, repeats, lambda: tile
            )
            # Whole-step compilation can round mixed-precision logits differently.
            np.testing.assert_allclose(output, expected, rtol=1e-3, atol=2e-2)
            result.update(
                keras_jit=compiled_timing, keras_jit_vs_numpy=score_delta(expected, output)
            )
        results.append(result)
    return {"policies": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("prepare", "seed", *ARMS))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or (
        args.arm in {"prepare", "upstream"} and not (args.artifacts and args.dataset_root)
    ):
        parser.error("Use positive repeats and provide artifact and data paths for upstream arms.")
    args.work.mkdir(parents=True, exist_ok=True)
    if args.arm == "prepare":
        predictor, image, report = load_frozen_case(args.artifacts, args.dataset_root, "cpu")
        save_window_fixture(predictor, image, report, args.work)
    elif args.arm == "seed":
        report = run_medicai(args)
    elif args.arm == "upstream":
        report = run_upstream_reference(args)
    else:
        model, network, image, info, provenance = read_jax_fixture(args)
        tile = first_tile(image, tuple(network.patch_size))
        if args.arm == "resident":
            report = run_resident(model, tile, args.repeats)
        elif args.arm == "transfers":
            report = run_transfers(model, tile, args.repeats)
        elif args.arm == "windows":
            report = run_windows(model, network, image, args)
        else:
            report = run_tta(model, network, tile, info, args.repeats)
        report["input"] = provenance
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"arm": args.arm, **report}, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
