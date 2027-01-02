"""Isolate upstream's no-TTA tile execution and replay its native stitcher."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import keras
import numpy as np
from keras import ops

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_mirror_scaling import (
    prepare_upstream_volume,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _write_json


def profile_stitch(predictor, source, *, tiles: int, repeats: int) -> dict:
    """Time native no-TTA calls separately from a replay of frozen tile outputs."""
    predictor.use_mirroring = False
    forward = predictor._internal_maybe_mirror_and_predict
    frozen = []

    def window():
        return ops.convert_to_numpy(predictor.predict_sliding_window_return_logits(source))

    def capture(tile):
        scores = forward(tile)
        # Native blending multiplies the output tile by the Gaussian in-place.
        frozen.append(ops.copy(scores))
        return scores

    reference = window()
    with patch.object(predictor, "_internal_maybe_mirror_and_predict", capture):
        captured = window()
    if len(frozen) != tiles or not np.isfinite(reference).all():
        raise ValueError("Failed to capture the native no-TTA tile scores.")

    def replay():
        scores = iter(frozen)
        calls = 0

        def next_tile(_tile):
            nonlocal calls
            calls += 1
            return ops.copy(next(scores))

        with patch.object(predictor, "_internal_maybe_mirror_and_predict", next_tile):
            result = window()
        if calls != tiles:
            raise ValueError(f"Expected {tiles} replay tiles, got {calls}.")
        return result

    def timed(call):
        started = perf_counter()
        values = call()
        return values, perf_counter() - started

    def delta(values):
        if values.shape != reference.shape or not np.isfinite(values).all():
            raise ValueError("Invalid stitched replay scores.")
        if np.array_equal(reference, values):
            return 0.0
        return float(np.max(np.abs(reference.astype(np.float32) - values.astype(np.float32))))

    replay_error = delta(replay())
    samples = {"native_window": [], "frozen_tile_replay": []}
    arms = (("native_window", window), ("frozen_tile_replay", replay))
    for index in range(repeats):
        for name, run in arms if index % 2 == 0 else reversed(arms):
            result, seconds = timed(run)
            samples[name].append(seconds)
            if name == "frozen_tile_replay":
                replay_error = max(replay_error, delta(result))

    def trace():
        tile_seconds = []

        def ready(tile):
            started = perf_counter()
            scores = forward(tile)
            zeros = (0,) * len(scores.shape)
            ops.convert_to_numpy(ops.slice(scores, zeros, (1,) * len(zeros)))
            tile_seconds.append(perf_counter() - started)
            return scores

        with patch.object(predictor, "_internal_maybe_mirror_and_predict", ready):
            result, wall_s = timed(window)
        if len(tile_seconds) != tiles:
            raise ValueError("The native timed run changed its tile count.")
        return {"trace_wall_s": wall_s, "tile_ready_s": sum(tile_seconds), "error": delta(result)}

    trace()
    traces = [trace() for _ in range(repeats)]
    return {
        "capture_score_error": delta(captured),
        "replay_max_score_error": replay_error,
        "score_dtype": str(reference.dtype),
        "samples_s": samples,
        "median_s": {name: median(seconds) for name, seconds in samples.items()},
        "synchronized_trace": traces,
        "median_synchronized_tile_ready_s": median(row["tile_ready_s"] for row in traces),
    }


def main() -> None:
    """Profile the native stitcher in its own upstream PyTorch process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if keras.config.backend() != "torch" or args.repeats < 1:
        parser.error("The upstream probe requires Keras Torch and positive repeats.")
    predictor, source, starts, protocol = prepare_upstream_volume(args)
    report = profile_stitch(predictor, source, tiles=len(starts), repeats=args.repeats)
    _write_json(args.output, {**protocol, **report})


if __name__ == "__main__":
    main()
