"""Instrument the native Heart fit without changing its sampler or model."""

import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import probe_jax_steps

SPLITS = ("train", "validation")


class FitProfile:
    """Record per-epoch walls, actual iterator reads, and epoch-end overhead."""

    def __init__(self, clock: Any = perf_counter) -> None:
        self.clock = clock
        self.epochs: list[dict] = []
        self.active: dict | None = None

    def begin_epoch(self, epoch: int) -> None:
        """Start a fresh set of observations before consuming the epoch."""
        self.active = {
            "epoch": epoch,
            "started": self.clock(),
            "reads": {split: [] for split in SPLITS},
            "steps": {split: [] for split in SPLITS},
            "checkpoint_seconds": 0.0,
        }

    def begin_validation(self) -> None:
        """End the train phase, including its final device-state synchronization."""
        self.active["validation_started"] = self.clock()

    def end_validation(self) -> None:
        """Stop the main epoch timer before logging or checkpoint writes."""
        self.active["validation_ended"] = self.clock()

    def checkpoint(self, call: Any, *args: Any, **kwargs: Any) -> Any:
        """Record checkpoint I/O separately without changing the checkpoint policy."""
        started = self.clock()
        result = call(*args, **kwargs)
        if self.active is not None:
            self.active["checkpoint_seconds"] += self.clock() - started
        return result

    def end_epoch(self) -> None:
        """Save one epoch after its normal callbacks and checkpoint work."""
        active = self.active
        started = active["started"]
        row = {
            "epoch": active["epoch"],
            "train_phase_seconds": active["validation_started"] - started,
            "validation_phase_seconds": active["validation_ended"] - active["validation_started"],
            "before_epoch_end_seconds": active["validation_ended"] - started,
            "epoch_end_overhead_seconds": self.clock() - active["validation_ended"],
            "checkpoint_seconds": active["checkpoint_seconds"],
        }
        for split in SPLITS:
            steps = active["steps"][split]
            reads = active["reads"][split]
            row[split] = {
                "batches": len(reads),
                "step_calls": len(steps),
                "input_wait_seconds": sum(reads),
                "input_wait_median_ms": 1000 * median(reads) if reads else 0.0,
                "post_read_step_seconds": sum(steps),
            }
        self.epochs.append(row)
        self.active = None

    def step(self, split: str, call: Any, batch: Any) -> Any:
        """Time an upstream step after its batch has been read."""
        started = self.clock()
        result = call(batch)
        self.active["steps"][split].append(self.clock() - started)
        return result

    def keras_function(self, split: str, call: Any, ready: Any = None) -> Any:
        """Observe batches actually presented to the compiled Keras step."""
        records: list[dict] = []
        traced = probe_jax_steps(call, records, limit=float("inf"), ready=ready, clock=self.clock)

        def measured(state, iterator):
            result = traced(state, iterator)
            row = records.pop()
            if row["batches_read"] != 1:
                raise RuntimeError("Heart profiling requires steps_per_execution=1.")
            wait = row["input_wait_seconds"]
            self.active["reads"][split].append(wait)
            self.active["steps"][split].append(row["step_wall_seconds"] - wait)
            return result

        return measured


class TimedLoader:
    """Time only the visible wait for a batch on the upstream consumer thread."""

    def __init__(self, loader: Any, profile: FitProfile, split: str) -> None:
        self.loader = loader
        self.profile = profile
        self.split = split

    def __next__(self) -> Any:
        started = self.profile.clock()
        batch = next(self.loader)
        self.profile.active["reads"][self.split].append(self.profile.clock() - started)
        return batch


class UpstreamFitProfile:
    """Measure the stock upstream loop without adding an extra device fence."""

    def on_train_start(self) -> None:
        super().on_train_start()
        self.fit_profile = FitProfile()
        self.dataloader_train = TimedLoader(self.dataloader_train, self.fit_profile, "train")
        self.dataloader_val = TimedLoader(self.dataloader_val, self.fit_profile, "validation")

    def on_epoch_start(self) -> None:
        self.fit_profile.begin_epoch(self.current_epoch)
        super().on_epoch_start()

    def train_step(self, batch: dict) -> dict:
        return self.fit_profile.step("train", super().train_step, batch)

    def on_validation_epoch_start(self) -> None:
        self.fit_profile.begin_validation()
        super().on_validation_epoch_start()

    def validation_step(self, batch: dict) -> dict:
        return self.fit_profile.step("validation", super().validation_step, batch)

    def on_epoch_end(self) -> None:
        self.fit_profile.end_validation()
        super().on_epoch_end()
        self.fit_profile.end_epoch()

    def save_checkpoint(self, filename: str) -> None:
        self.fit_profile.checkpoint(super().save_checkpoint, filename)

    def on_train_end(self) -> None:
        # Upstream needs the real loader types to shut down their worker pools.
        self.dataloader_train = self.dataloader_train.loader
        self.dataloader_val = self.dataloader_val.loader
        output = Path(os.environ["MEDICAI_HEART_UPSTREAM_PROFILE"])
        output.write_text(json.dumps(self.fit_profile.epochs, indent=2), encoding="utf-8")
        super().on_train_end()


def make_keras_epoch_callback(
    report: dict, profile: FitProfile | None = None, *, synchronize: bool = False
) -> Any:
    """Build a fold callback that profiles Keras JAX without changing its fit loop."""
    import keras

    def loss_ready(result):
        # Read one scalar rather than transferring the model or optimizer state.
        keras.ops.convert_to_numpy(result[0]["loss"])

    ready = loss_ready if synchronize else None

    class TimeEpoch(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            if profile is not None:
                self.train_function = self.model.train_function
                self.model.train_function = profile.keras_function(
                    "train", self.train_function, ready
                )

        def on_epoch_begin(self, epoch, logs=None):
            self.start = perf_counter()
            if profile is not None:
                profile.begin_epoch(epoch)

        def on_test_begin(self, logs=None):
            if profile is not None:
                profile.begin_validation()
                self.test_function = self.model.test_function
                self.model.test_function = profile.keras_function(
                    "validation", self.test_function, ready
                )

        def on_test_end(self, logs=None):
            if profile is not None:
                self.model.test_function = self.test_function
                profile.end_validation()

        def on_epoch_end(self, epoch, logs=None):
            report["epoch_seconds"].append(perf_counter() - self.start)
            if profile is not None:
                profile.end_epoch()
            report["optimizer_updates"] = int(
                keras.ops.convert_to_numpy(self.model.optimizer.iterations)
            )

        def on_train_end(self, logs=None):
            if profile is not None:
                self.model.train_function = self.train_function

    return TimeEpoch


def warm_summary(epochs: list[dict], train_steps: int, validation_steps: int) -> dict:
    """Check the observed work and summarize warmed epochs without hiding cold starts."""
    if len(epochs) < 2:
        raise ValueError("Heart fitting needs at least one cold and one warm epoch.")
    for row in epochs:
        for split, count in (("train", train_steps), ("validation", validation_steps)):
            if row[split]["batches"] != count or row[split]["step_calls"] != count:
                raise ValueError(f"Unexpected Heart {split} count at epoch {row['epoch']}.")
    warm = epochs[1:]
    result = {
        key: median(row[key] for row in warm)
        for key in (
            "train_phase_seconds",
            "validation_phase_seconds",
            "before_epoch_end_seconds",
            "epoch_end_overhead_seconds",
            "checkpoint_seconds",
        )
    }
    for split in SPLITS:
        result[split] = {
            key: median(row[split][key] for row in warm)
            for key in ("input_wait_seconds", "input_wait_median_ms", "post_read_step_seconds")
        }
    return result
