"""Profile one nnU-Net image resampling recipe in a fresh JAX process."""

import argparse
import json
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter

import jax
import keras
import numpy as np
import psutil
from keras import ops

from benchmarks.nnunet_spline_reference import _read_volume
from medicai.trainers.nnunet.data.preprocessing.pipeline import _resample_channels
from medicai.trainers.nnunet.data.preprocessing.resampling import _resize_spline_image
from medicai.transforms import Resize


def _profile(data, shape, recipe, device, mode, repeats):
    if mode == "slices":
        shape = (data.shape[0], *shape[1:])
    if shape == data.shape[:-1]:
        raise ValueError("Target shape must change at least one resampled axis.")
    configuration = "2d" if mode == "slices" else "3d_fullres"
    spacing = (1.0,) * 3
    target_spacing = tuple(float(a / b) for a, b in zip(data.shape[:-1], shape, strict=True))
    if device == "cpu":
        channels = [data[..., index] for index in range(data.shape[-1])]

        def resample():
            return np.stack(
                _resample_channels(
                    channels, spacing, target_spacing, configuration, image_resampling=recipe
                ),
                axis=-1,
            )

    else:
        resize = Resize(
            keys=["image"], target_shape=shape, interpolation="trilinear", input_layout="DHWC"
        )

        def resample():
            outputs = []
            with keras.device("gpu:0"):
                for index in range(data.shape[-1]):
                    tensor = ops.convert_to_tensor(data[..., index : index + 1])
                    result = (
                        resize({"image": tensor})["image"]
                        if recipe == "linear"
                        else _resize_spline_image(
                            tensor, shape, coarse_axis=0 if mode == "slices" else None
                        )
                    )
                    if result.device.platform != "gpu":
                        raise RuntimeError(f"Resampling unexpectedly ran on {result.device}.")
                    outputs.append(ops.convert_to_numpy(result))
            return np.concatenate(outputs, axis=-1)

    process = psutil.Process()
    baseline = process.memory_info().rss
    peak = baseline
    stop = Event()

    def sample_rss():
        nonlocal peak
        while not stop.wait(0.005):
            peak = max(peak, process.memory_info().rss)

    sampler = Thread(target=sample_rss, daemon=True)
    sampler.start()
    times = []
    try:
        for _ in range(repeats + 1):
            started = perf_counter()
            output = resample()
            times.append(perf_counter() - started)
            if output.shape != (*shape, data.shape[-1]) or not np.isfinite(output).all():
                raise RuntimeError(f"Invalid resampling result with shape {output.shape}.")
            del output
    finally:
        stop.set()
        sampler.join()
    return {
        "path": "pipeline_image_resampling" if device == "cpu" else "device_kernels",
        "input_shape": data.shape,
        "output_shape": (*shape, data.shape[-1]),
        "cold_seconds": times[0],
        "warm_seconds": times[1:],
        "median_warm_seconds": median(times[1:]),
        "baseline_process_rss_bytes": baseline,
        "sampled_peak_process_rss_bytes": peak,
    }


def main() -> None:
    """Time float32 host-to-host calls and record RSS and GPU allocator peaks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--target-shape", type=int, nargs=3, required=True)
    parser.add_argument("--recipe", choices=("linear", "cubic_spline"), required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--mode", choices=("volume", "slices"), required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or any(size < 1 for size in args.target_shape):
        parser.error("repeats and target sizes must be positive")
    if keras.config.backend() != "jax":
        parser.error("set KERAS_BACKEND=jax before launching this profiler")
    device = jax.devices(args.device)[0]
    report = _profile(
        _read_volume(args.image),
        tuple(args.target_shape),
        args.recipe,
        args.device,
        args.mode,
        args.repeats,
    )
    allocator = device.memory_stats() if args.device == "gpu" else None
    if args.device == "gpu" and not (allocator or {}).get("peak_bytes_in_use"):
        raise RuntimeError("GPU allocator peak is unavailable.")
    report.update(
        image=args.image.name,
        recipe=args.recipe,
        mode=args.mode,
        device=device.device_kind,
        jax_version=jax.__version__,
        keras_version=keras.__version__,
        gpu_allocator_peak_bytes=(allocator or {}).get("peak_bytes_in_use"),
    )
    encoded = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
