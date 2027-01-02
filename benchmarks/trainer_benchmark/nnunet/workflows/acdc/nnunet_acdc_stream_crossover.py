"""Cross native ACDC training streams with the two native training engines."""

import argparse
import json
import os
import random
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_frozen_fit import (
    medicai_steps,
    medicai_streams,
    prepare_upstream_replay,
    replay_epochs,
    upstream_environment,
    upstream_steps,
)
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_long_fold import (
    CONFIGURATION,
    read_fixture,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    DATASET,
    DATASET_ID,
    LABELS,
    SEED,
    checksum,
    run_command,
    write_json,
)


def upstream_batch(batch: dict) -> tuple[list[str], tuple[np.ndarray, dict]]:
    """Convert the reference's NCDHW output into lossless, named NDHWC arrays."""
    targets = batch["target"]
    if not isinstance(targets, (list, tuple)) or len(targets) < 2:
        raise ValueError("Expected the upstream loader to return deep-supervision targets.")
    arrays = {}
    for index, value in enumerate(targets):
        name = "final" if index == 0 else f"aux_{index - 1}"
        labels = np.asarray(value)
        if labels.dtype.kind not in "iu":
            raise ValueError("Expected integer upstream segmentation IDs.")
        arrays[name] = np.moveaxis(labels, 1, -1).astype(np.int32, copy=False)
    return list(batch["keys"]), (np.moveaxis(np.asarray(batch["data"]), 1, -1), arrays)


def batch_contract(batch: tuple[np.ndarray, dict]) -> dict:
    """Describe image layout and the ordered deep-supervision outputs."""
    images, targets = batch
    names = ["final", *(f"aux_{index}" for index in range(len(targets) - 1))]
    if (
        images.ndim != 5
        or images.shape[-1] != 1
        or images.dtype != np.float32
        or len(targets) < 2
        or list(targets) != names
        or targets["final"].shape != images.shape
        or any(
            array.ndim != 5
            or array.shape[0] != images.shape[0]
            or array.shape[-1] != 1
            or array.dtype != np.int32
            for array in targets.values()
        )
    ):
        raise ValueError(
            "Expected float32 NDHWC volumes and ordered int32 deep-supervision targets."
        )
    return {
        "image": list(images.shape),
        "targets": {name: list(target.shape) for name, target in targets.items()},
    }


def archive_batch(
    path: Path, keys: list[str], batch: tuple[np.ndarray, dict], contract: dict
) -> dict:
    """Archive a verified patch batch with its exact tensor and class identities."""
    if batch_contract(batch) != contract or not np.isfinite(batch[0]).all():
        raise ValueError(f"{path.name} does not match the shared tensor contract.")
    images, targets = batch
    if any(target.min() < 0 or target.max() >= len(LABELS) for target in targets.values()):
        raise ValueError(f"Unexpected label ID in {path.name}.")
    counts = np.bincount(targets["final"].ravel(), minlength=len(LABELS))
    np.savez_compressed(path, image=images, **targets)
    return {
        "file": path.name,
        "sha256": checksum(path),
        "bytes": path.stat().st_size,
        "source_cases": keys,
        "target_voxels": {name: int(counts[label]) for name, label in LABELS.items()},
    }


def capture_stream(
    stream: Iterable[tuple[list[str], tuple[np.ndarray, dict]]],
    directory: Path,
    *,
    count: int,
    allowed_cases: set[str],
    contract: dict | None = None,
) -> tuple[list[dict], dict]:
    """Write one batch at a time, preserving order, empty classes, and label counts."""
    directory.mkdir(parents=True)
    records = []
    for index, (keys, batch) in enumerate(islice(stream, count)):
        if keys and (len(keys) != batch[0].shape[0] or not set(keys) <= allowed_cases):
            raise ValueError(f"Unexpected cases in batch {index}: {keys}.")
        if contract is None:
            contract = batch_contract(batch)
        records.append(archive_batch(directory / f"batch_{index:04}.npz", keys, batch, contract))
    if len(records) != count or contract is None:
        raise ValueError(f"Expected {count} successive batches, got {len(records)}.")
    return records, contract


def medicai_capture(args: argparse.Namespace, cases: dict, folds: list, report: dict) -> None:
    """Capture the actual indexed and augmented MedicAI stream plus common validation."""
    import keras

    if keras.config.backend() != "jax":
        raise ValueError("Capture MedicAI's JAX augmentation path using the JAX backend.")
    keras.utils.set_random_seed(args.seed)
    network, paths, splits, create, _ = medicai_streams(
        args, cases, folds, validation_batches=args.validation_batches, num_threads=2
    )
    train, val = (set(splits[0][key]) for key in ("train", "val"))
    train_paths = [path for path in paths if path.stem in train]
    val_paths = [path for path in paths if path.stem in val]
    directory = args.work / "streams" / "medicai"
    train_records, contract = capture_stream(
        (([], batch) for batch in create(train_paths, augment=True, num_epochs=args.epochs)),
        directory / "train",
        count=args.epochs * args.steps,
        allowed_cases=train,
    )
    val_records, _ = capture_stream(
        (([], batch) for batch in create(val_paths, augment=False)),
        directory / "validation",
        count=args.validation_batches,
        allowed_cases=val,
        contract=contract,
    )
    report.update(
        **network, batches=train_records, validation_batches=val_records, tensor_contract=contract
    )


def upstream_capture(args: argparse.Namespace, cases: dict, folds: list, report: dict) -> None:
    """Use the upstream trainer's preprocessing, sampling, and augmentation."""
    work = args.work / "upstream"
    plans = prepare_upstream_replay(args, work, cases, folds, report)
    network = plans["configurations"][CONFIGURATION]
    reference = read_manifest(args, "medicai")
    for key in ("patch_size", "batch_size", "spacing"):
        if not np.allclose(network[key], reference[key], rtol=1e-6, atol=1e-6):
            raise ValueError(f"The native plans disagree on {key}.")
    # Worker count zero keeps capture deterministic; transforms still run inside the stock loader.
    env = dict(upstream_environment(work), nnUNet_n_proc_DA="0")
    report["preprocess_seconds"] = run_command(
        "nnUNetv2_preprocess",
        "-d",
        DATASET_ID,
        "-c",
        CONFIGURATION,
        "-np",
        "1",
        env=dict(os.environ, **env),
    )
    with patch.dict(os.environ, env):
        import torch
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

        torch.set_num_threads(2)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        dataset = json.loads((work / "raw" / DATASET / "dataset.json").read_text(encoding="utf-8"))
        plans["continue_training"] = False
        trainer = nnUNetTrainer(plans, CONFIGURATION, 0, dataset, device=torch.device("cpu"))
        trainer._set_batch_size_and_oversample()
        stream, _ = trainer.get_dataloaders()
        train = set(folds[0]["train"])
        records, contract = capture_stream(
            (upstream_batch(batch) for batch in stream),
            args.work / "streams" / "upstream" / "train",
            count=args.epochs * args.steps,
            allowed_cases=train,
            contract=reference["tensor_contract"],
        )
    report.update(
        **{key: network[key] for key in ("patch_size", "batch_size", "spacing")},
        batches=records,
        tensor_contract=contract,
        augmentation_workers=0,
        observed_training_frames=sorted(
            {key for record in records for key in record["source_cases"]}
        ),
    )


def read_manifest(args: argparse.Namespace, stream: str) -> dict:
    """Refuse captures from a different fixture, seed, or training horizon."""
    path = args.work / "streams" / stream / "manifest.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    expected = dict(
        fixture_sha256=checksum(args.fixture),
        input_stream=stream,
        seed=args.seed,
        steps=args.steps,
        replay_epochs=args.epochs,
        augmentation=True,
    )
    if any(saved[key] != value for key, value in expected.items()):
        raise ValueError(f"Capture does not match the requested crossover: {path}.")
    return saved


def epoch_orders(epochs: int, steps: int, count: int) -> list[list[int]]:
    """Replay each successive native batch once, without reshuffling or repetition."""
    if count != epochs * steps:
        raise ValueError(f"Expected {epochs * steps} captured batches, got {count}.")
    return [list(range(epoch * steps, (epoch + 1) * steps)) for epoch in range(epochs)]


def run(args: argparse.Namespace) -> None:
    """Capture one native stream or train one arm and save a report even on failure."""
    started = perf_counter()
    cases, folds = read_fixture(args.fixture)
    report: dict[str, Any] = dict(
        arm=args.arm,
        seed=args.seed,
        steps=args.steps,
        replay_epochs=args.epochs,
        fixture_sha256=checksum(args.fixture),
        training_frames=sorted(folds[0]["train"]),
        validation_frames=sorted(folds[0]["val"]),
        training_patients=sorted({cases[key]["patient"] for key in folds[0]["train"]}),
    )
    try:
        if args.arm.startswith("capture_"):
            stream = args.arm.removeprefix("capture_")
            report.update(input_stream=stream, augmentation=True)
            (medicai_capture if stream == "medicai" else upstream_capture)(
                args, cases, folds, report
            )
            report["training_capture_bytes"] = sum(row["bytes"] for row in report["batches"])
            report["training_target_voxels"] = {
                name: sum(row["target_voxels"][name] for row in report["batches"])
                for name in LABELS
            }
            write_json(args.work / "streams" / stream / "manifest.json", report)
        else:
            reference = read_manifest(args, "medicai")
            captured = read_manifest(args, args.stream)
            validation = reference["validation_batches"]
            if (
                len(validation) != args.validation_batches
                or captured["tensor_contract"] != reference["tensor_contract"]
            ):
                raise ValueError("The capture and validation tensor contracts differ.")
            records = captured["batches"]
            orders = epoch_orders(args.epochs, args.steps, len(records))
            report.update(
                input_stream=args.stream, frozen_batches=[record["sha256"] for record in records]
            )
            args.exports = args.work / "exports" / f"{args.arm}_on_{args.stream}"
            args.upstream_prepared = True
            context = (
                medicai_steps(args, report)
                if args.arm == "medicai"
                else upstream_steps(args, captured, report)
            )
            with context as engine:
                replay_epochs(
                    args,
                    engine,
                    args.work / "streams" / args.stream / "train",
                    {**captured, "validation_batches": validation},
                    report,
                    epoch_orders=orders,
                    validation_directory=args.work / "streams" / "medicai" / "validation",
                )
                if engine.updates() < 1:
                    raise RuntimeError("No optimizer update completed.")
        report["complete"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["seconds"] = perf_counter() - started
        write_json(args.output, report)


def main() -> None:
    """Run one isolated capture or fit subprocess."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm", choices=("capture_medicai", "capture_upstream", "medicai", "upstream")
    )
    parser.add_argument("--stream", choices=("medicai", "upstream"))
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if min(args.epochs, args.steps, args.validation_batches) < 1:
        parser.error("Use positive epoch and batch counts.")
    if not args.arm.startswith("capture_") and args.stream is None:
        parser.error("A replay arm needs --stream.")
    run(args)


if __name__ == "__main__":
    main()
