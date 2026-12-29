"""Measure ordinary MedicAI UNet fit memory without importing nnU-Net."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import grain.python as pygrain
import keras
import numpy as np

from medicai.models import UNet


def make_batch(index: int, batch_size: int, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate the same NHWC input on every backend for a given batch index."""
    rng = np.random.default_rng(57 + index)
    image = rng.standard_normal((batch_size, side, side, 3), dtype=np.float32)
    label = (image[..., :1] > 0).astype(np.float32)
    return image, label


@contextmanager
def sample_gpu(report: dict):
    """Sample total memory on the one visible GPU, including allocator reservations."""
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        first = pynvml.nvmlDeviceGetMemoryInfo(handle)
        samples = [int(first.used)]
        stop = Event()

        def poll() -> None:
            while not stop.wait(0.1):
                samples.append(int(pynvml.nvmlDeviceGetMemoryInfo(handle).used))

        worker = Thread(target=poll, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join()
            samples.append(int(pynvml.nvmlDeviceGetMemoryInfo(handle).used))
            name = pynvml.nvmlDeviceGetName(handle)
            report.update(
                gpu=name.decode() if isinstance(name, bytes) else name,
                total_bytes=int(first.total),
                baseline_bytes=samples[0],
                peak_sampled_bytes=max(samples),
            )
    finally:
        pynvml.nvmlShutdown()


class Progress(keras.callbacks.Callback):
    """Synchronize each loss value and identify the last attempted batch."""

    def __init__(self, report: dict) -> None:
        super().__init__()
        self.report = report

    def on_train_batch_begin(self, batch: int, logs: dict | None = None) -> None:
        self.report.update(stage="train_batch", batch_index=batch)

    def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
        self.report.update(stage="loss_readback")
        self.report["losses"].append(float(keras.ops.convert_to_numpy(logs["loss"])))


def software_versions() -> dict:
    """Record the loaded Keras version and installed runtime packages."""
    packages = {"keras": keras.__version__}
    for name in ("keras-nightly", "grain", "tensorflow", "jax", "torch"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return packages


def run(args: argparse.Namespace) -> None:
    """Fit a ResNet18-backed MedicAI UNet on a short Grain stream."""
    backend = keras.config.backend()
    policy = "mixed_float16" if args.device == "gpu" else "float32"
    report = {
        "backend": backend,
        "versions": software_versions(),
        "input_shape": [args.batch_size, args.side, args.side, 3],
        "policy": policy,
        "jit_compile": args.jit,
        "stage": "setup",
        "losses": [],
        "memory": {},
    }
    start = perf_counter()
    try:
        monitor = sample_gpu(report["memory"]) if args.device == "gpu" else nullcontext()
        with monitor:
            devices = keras.distribution.list_devices(args.device)
            if not devices:
                raise RuntimeError(f"No {args.device} device is available for {backend}.")
            keras.utils.set_random_seed(57)
            keras.mixed_precision.set_global_policy(policy)
            dataset = (
                pygrain.MapDataset.range(args.steps)
                .map(lambda index: make_batch(index, args.batch_size, args.side))
                .to_iter_dataset(read_options=pygrain.ReadOptions(num_threads=4))
            )
            with keras.device(devices[0]):
                report["stage"] = "build"
                model = UNet(
                    input_shape=(args.side, args.side, 3),
                    encoder_name="resnet18",
                    classifier_activation="linear",
                    num_classes=1,
                )
                report["parameters"] = model.count_params()
                model.compile(
                    optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.99),
                    loss=keras.losses.BinaryCrossentropy(from_logits=True),
                    jit_compile=args.jit,
                )
                report["jit_compile"] = model.jit_compile
                report["stage"] = "fit_setup"
                model.fit(
                    dataset,
                    epochs=1,
                    steps_per_epoch=args.steps,
                    callbacks=[Progress(report)],
                    shuffle=False,
                    verbose=2,
                )
                report["updates"] = int(keras.ops.convert_to_numpy(model.optimizer.iterations))
                if len(report["losses"]) != args.steps or not np.isfinite(report["losses"]).all():
                    raise RuntimeError("The fit did not complete the expected finite steps.")
                if report["updates"] < 1:
                    raise RuntimeError("No optimizer update completed.")
        report["stage"] = "complete"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["seconds"] = perf_counter() - start
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Run a single benchmark arm in a fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--batch-size", type=int, default=13)
    parser.add_argument("--side", type=int, default=512)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--jit", action="store_true")
    args = parser.parse_args()
    if args.side < 32 or args.side % 32 != 0:
        parser.error("--side must be a positive multiple of 32.")
    if args.batch_size < 1 or args.steps < 1:
        parser.error("--batch-size and --steps must be positive.")
    run(args)


if __name__ == "__main__":
    main()
