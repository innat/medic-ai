"""Measure native 2D loader throughput and RSS with identical sampling and augmentation.

Use the JAX backend and start a fresh process per mode and recipe. For example::

    python -m benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_native_2d_batch_augmentation --mode batch --intensity
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from typing import Any, Sequence

import keras
import numpy as np
import psutil

from medicai.losses import SparseDiceCELoss
from medicai.trainers.nnunet.models.unet import UNet
from medicai.trainers.nnunet.sampling.dataset import build_pygrain_dataset, nnUNetDataset
from medicai.trainers.nnunet.transforms.augmentation import AugmentationConfig, AugmentationPipeline
from medicai.trainers.nnunet.utils.config import TrainingConfig


def make_dataset(directory: Path, args: argparse.Namespace) -> nnUNetDataset:
    side = args.patch_size
    augmentor = AugmentationPipeline(
        AugmentationConfig(intensity_augmentation=args.intensity, label_fill_value=-1),
        patch_size=(side, side),
        seed=27,
        label_ids=(0, 1, 2),
        normalization_mask_channels=(0,),
    )
    rng = np.random.default_rng(17)
    cases = []
    y, x = np.ogrid[: side * 2, : side * 2]
    for i in range(3):
        radius = (y - side) ** 2 + (x - side + i * 2) ** 2
        label = (radius < (side * 0.85) ** 2).astype(np.int32)
        label[radius < (side * 0.35) ** 2] = 2
        image = rng.normal(size=(side * 2, side * 2, args.channels)).astype(np.float32)
        image += label[..., None]
        image[label == 0] = 0
        case = directory / f"case_{i}.npz"
        np.savez(case, image=image, label=label, normalization_mask=label > 0)
        cases.append(case)
    dataset = nnUNetDataset(
        cases,
        batch_size=args.batch_size,
        patch_size=augmentor.initial_patch_size,
        final_patch_size=augmentor.patch_size,
        augmentor=augmentor,
        train_cfg=TrainingConfig(iters_per_epoch=args.batches, deep_supervision=False),
        net_cfg=None,
        case_cache_size=len(cases),
        source_spatial_dims=2,
    )
    if args.mode == "patch":
        # Use the per-patch reference without exposing a pipeline option.
        dataset._batch_augmentor = None
    return dataset


class FitBatchCount(keras.metrics.Metric):
    """Count consumed batches even when mixed precision skips a weight update."""

    def __init__(self) -> None:
        super().__init__(name="fit_batches", dtype="int32")
        self.batches = self.add_variable((), initializer="zeros", dtype="int32")

    def update_state(self, y_true: Any, y_pred: Any, sample_weight: Any = None) -> None:
        """Count one fit step without a per-batch host callback."""
        self.batches.assign_add(1)

    def result(self) -> Any:
        """Return the batch count for the current epoch."""
        return keras.ops.convert_to_tensor(self.batches)


class EpochTimer(keras.callbacks.Callback):
    """Record epoch timings and applied optimizer updates."""

    def __init__(self) -> None:
        super().__init__()
        self.seconds: list[float] = []
        self._cumulative_updates = [0]

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        self._started = perf_counter()

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        self.seconds.append(perf_counter() - self._started)
        self._cumulative_updates.append(
            int(keras.ops.convert_to_numpy(self.model.optimizer.iterations))
        )

    def summarize(
        self,
        history: dict[str, Sequence[float]],
        *,
        epochs: int,
        steps_per_epoch: int,
        mixed_precision: bool,
    ) -> dict:
        """Validate fit coverage and separate skipped updates from missed batches."""
        if not np.isfinite(history["loss"]).all():
            raise ValueError("Fit produced a non-finite loss.")
        batches = [int(count) for count in history["fit_batches"]]
        if batches != [steps_per_epoch] * epochs:
            raise ValueError(f"Unexpected fit batch counts: {batches}.")
        updates = [
            after - before
            for before, after in zip(self._cumulative_updates[:-1], self._cumulative_updates[1:])
        ]
        skipped = [count - applied for count, applied in zip(batches, updates, strict=True)]
        if any(count < 0 for count in skipped) or (not mixed_precision and any(skipped)):
            raise ValueError(f"Unexpected optimizer updates per epoch: {updates}.")
        return {
            "fit_epoch_s": self.seconds,
            "fit_median_warm_epoch_s": median(self.seconds[1:]),
            "fit_batches_per_epoch": batches,
            "fit_optimizer_updates_per_epoch": updates,
            "fit_skipped_updates_per_epoch": skipped,
            "optimizer_updates": sum(updates),
            "fit_loss": history["loss"],
        }


def time_fit(dataset: nnUNetDataset, args: argparse.Namespace) -> dict:
    """Fit the same small 2D nnU-Net in both arms without validation or checkpoint I/O."""
    keras.utils.set_random_seed(27)
    if args.mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")
    model = UNet(
        spatial_dims=2,
        n_classes=3,
        n_input_channels=args.channels,
        n_pooling=3,
        base_filters=16,
        max_filters=128,
        deep_supervision=False,
    )
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.99, nesterov=True),
        loss=SparseDiceCELoss(num_classes=3, from_logits=False),
        metrics=[FitBatchCount()],
        jit_compile=True,
    )
    stream = build_pygrain_dataset(
        dataset,
        shuffle=True,
        seed=27,
        num_threads=args.threads,
        prefetch_buffer_size=args.threads,
        num_epochs=args.epochs,
    )
    timer = EpochTimer()
    history = model.fit(
        stream,
        epochs=args.epochs,
        steps_per_epoch=len(dataset),
        shuffle=False,
        verbose=0,
        callbacks=[timer],
    )
    return timer.summarize(
        history.history,
        epochs=args.epochs,
        steps_per_epoch=len(dataset),
        mixed_precision=args.mixed_precision,
    )


def run(args: argparse.Namespace) -> dict:
    with TemporaryDirectory(prefix="nnunet-native-2d-") as directory:
        dataset = make_dataset(Path(directory), args)
        process = psutil.Process()
        before = process.memory_info().rss
        started = perf_counter()
        dataset[0]
        first_batch = perf_counter() - started
        warm_rss = process.memory_info().rss
        peak = warm_rss
        stop = Event()

        def sample_rss():
            nonlocal peak
            while not stop.wait(0.005):
                peak = max(peak, process.memory_info().rss)

        monitor = Thread(target=sample_rss, daemon=True)
        monitor.start()
        elapsed = []
        digest = hashlib.sha256()
        stream = build_pygrain_dataset(
            dataset,
            shuffle=True,
            seed=27,
            num_threads=args.threads,
            prefetch_buffer_size=args.threads,
            num_epochs=args.epochs,
        )
        try:
            batches = iter(stream)
            for _ in range(args.epochs):
                started = perf_counter()
                for _ in range(args.batches):
                    images, targets = next(batches)
                elapsed.append(perf_counter() - started)
                if images.shape != (
                    args.batch_size,
                    args.patch_size,
                    args.patch_size,
                    args.channels,
                ):
                    raise ValueError(f"Unexpected image batch shape: {images.shape}.")
                digest.update(targets.tobytes())
        finally:
            stop.set()
            monitor.join()
        mib = 1024**2
        return {
            **vars(args),
            "cold_first_batch_s": first_batch,
            "loader_seconds_per_epoch": elapsed,
            "median_loader_ms_per_batch": 1000 * median(elapsed) / args.batches,
            "rss_before_mib": before / mib,
            "rss_after_first_batch_mib": warm_rss / mib,
            "peak_warm_rss_mib": peak / mib,
            "last_target_per_epoch_sha256": digest.hexdigest(),
            **(time_fit(dataset, args) if args.fit else {}),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("patch", "batch"), required=True)
    parser.add_argument("--intensity", action="store_true")
    parser.add_argument("--fit", action="store_true", help="Also measure matched Keras fit epochs.")
    parser.add_argument("--mixed-precision", action="store_true", help="Use mixed_float16 for fit.")
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batches", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if keras.config.backend() != "jax":
        parser.error("Set KERAS_BACKEND=jax before starting the benchmark.")
    if (
        min(
            args.patch_size, args.batch_size, args.channels, args.threads, args.batches, args.epochs
        )
        < 1
    ):
        parser.error("All numeric arguments must be positive.")
    if args.fit and (args.epochs < 2 or args.patch_size % 8):
        parser.error("Fit requires at least two epochs and a patch size divisible by eight.")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
