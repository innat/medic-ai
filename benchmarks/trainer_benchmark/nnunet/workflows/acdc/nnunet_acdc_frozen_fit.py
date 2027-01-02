"""Compare early learning on identical, unaugmented ACDC training patches."""

import argparse
import json
import os
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from itertools import chain, islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_long_fold import (
    CONFIGURATION,
    read_fixture,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    DATASET,
    LABELS,
    SEED,
    checksum,
    prepare_upstream,
    score_exports,
    write_json,
)


@dataclass
class ReplayEngine:
    """Native training and inference primitives for one replay arm."""

    train: Callable[[tuple[np.ndarray, dict]], float]
    predict: Callable[[np.ndarray], np.ndarray]
    updates: Callable[[], int]
    set_rate: Callable[[float], None]
    evaluate: Callable[[], dict]


def snapshot_scores(scores: list[np.ndarray], targets: list[np.ndarray]) -> dict:
    """Pool hard class predictions across the fixed patches on the model grid."""
    result = {}
    for name, class_id in LABELS.items():
        if class_id == 0:
            continue
        true_count, pred_count, overlap = 0, 0, 0
        for score, target in zip(scores, targets, strict=True):
            if score.shape[:-1] != target.shape or score.shape[-1] != len(LABELS):
                raise ValueError("Expected four output channels on the frozen target grid.")
            if not np.isfinite(score).all():
                raise ValueError("The final head produced nonfinite scores.")
            pred = score.argmax(axis=-1) == class_id
            true = target == class_id
            true_count += int(np.count_nonzero(true))
            pred_count += int(np.count_nonzero(pred))
            overlap += int(np.count_nonzero(pred & true))
        result[name] = {
            "target_voxels": true_count,
            "predicted_voxels": pred_count,
            "dice": 2 * overlap / (true_count + pred_count) if true_count + pred_count else None,
        }
    return result


def freeze_batches(stream, directory: Path, count: int) -> list[dict]:
    """Keep distinct batches with at least 32 voxels of every foreground class."""
    records = []
    images_seen = set()
    directory.mkdir(parents=True)
    for images, targets in stream:
        flat = targets["final"][..., 0]
        counts = {
            name: int(np.count_nonzero(flat == class_id))
            for name, class_id in LABELS.items()
            if class_id
        }
        if min(counts.values()) < 32:
            continue
        image_digest = checksum_array(images)
        if image_digest in images_seen:
            continue
        images_seen.add(image_digest)
        path = directory / f"batch_{len(records)}.npz"
        np.savez_compressed(path, image=images, **targets)
        records.append({"file": path.name, "sha256": checksum(path), "target_voxels": counts})
        if len(records) == count:
            return records
    raise ValueError(f"Found only {len(records)} distinct batches with all ACDC classes.")


def checksum_array(array: np.ndarray) -> str:
    """Identify identical input patches without retaining all sampled arrays."""
    return sha256(np.ascontiguousarray(array)).hexdigest()


def weight_digest(weights: Iterable[np.ndarray]) -> str:
    """Fingerprint initialization within one engine without retaining its host weights."""
    digest = sha256()
    for weight in weights:
        digest.update(f"{weight.dtype.str}:{weight.shape}:".encode("ascii"))
        digest.update(np.ascontiguousarray(weight))
    return digest.hexdigest()


def read_batches(directory: Path, records: list[dict]) -> list[tuple[np.ndarray, dict]]:
    """Read each verified replay batch in its recorded head order."""
    return [read_batch(directory, record) for record in records]


def read_batch(directory: Path, record: dict) -> tuple[np.ndarray, dict]:
    """Read exactly one verified batch so training memory stays bounded."""
    path = directory / record["file"]
    if checksum(path) != record["sha256"]:
        raise ValueError(f"Frozen batch bytes changed: {path}.")
    with np.load(path, allow_pickle=False) as arrays:
        return arrays["image"], {key: arrays[key] for key in arrays.files if key != "image"}


def store_replay_batches(
    samples: Iterable[tuple[list[str], tuple[np.ndarray, dict]]], directory: Path
) -> list[dict]:
    """Capture an ordered stream without filtering out rare or absent foreground."""
    directory.mkdir(parents=True)
    records = []
    for index, (source_cases, (images, targets)) in enumerate(samples):
        path = directory / f"batch_{index}.npz"
        np.savez_compressed(path, image=images, **targets)
        records.append(
            {
                "file": path.name,
                "sha256": checksum(path),
                "source_cases": source_cases,
                "bytes": path.stat().st_size,
            }
        )
    return records


def balanced_samples(
    paths: list[Path], create_dataset: Callable, count: int
) -> Iterable[tuple[list[str], tuple[np.ndarray, dict]]]:
    """Force one batch from every frame, then sample the training fold normally."""
    if count < len(paths) or not paths:
        raise ValueError("Capture needs at least one batch per training frame.")
    guaranteed = (
        ([path.stem], next(iter(create_dataset([path], augment=False)))) for path in paths
    )
    pooled = (
        ([], batch) for batch in islice(create_dataset(paths, augment=False), count - len(paths))
    )
    return chain(guaranteed, pooled)


def medicai_streams(
    args: argparse.Namespace,
    cases: dict,
    folds: list,
    *,
    validation_batches: int,
    num_threads: int,
    dataset_name: str = "ACDCFrozenFit",
) -> tuple[dict, list[Path], list, Callable, Callable]:
    """Preprocess once and return the production Grain split and stream factory."""
    from medicai.trainers.nnunet import (
        CaseRecord,
        CrossValidationConfig,
        DatasetManifest,
        TaskSpec,
        nnUNetPipeline,
    )
    from medicai.trainers.nnunet.utils.config import TrainingConfig

    pipeline = nnUNetPipeline(args.work / "medicai")
    DatasetManifest(
        task=TaskSpec(["cineMRI"], LABELS),
        cases=[CaseRecord(key, c["image"], c["label"]) for key, c in cases.items()],
        name=dataset_name,
    ).to_json(pipeline.manifest_file)
    plan = pipeline.plan()
    pipeline.set_configuration(CONFIGURATION)
    pipeline.preprocess(configurations=CONFIGURATION, num_workers=1)
    files, splits, create_dataset, augmentor = pipeline._build_datasets(
        plan,
        TrainingConfig(n_epochs=args.epochs or 1, iters_per_epoch=args.steps),
        cross_validation=CrossValidationConfig(splits=folds),
        num_threads=num_threads,
        validation_batches=validation_batches,
    )
    network = plan.get_configuration(CONFIGURATION)
    return (
        dict(
            patch_size=list(network.patch_size),
            batch_size=network.batch_size,
            spacing=list(network.target_spacing),
        ),
        files,
        splits,
        create_dataset,
        augmentor,
    )


def freeze(args: argparse.Namespace, report: dict) -> None:
    """Plan the cohort and sample patches from fold zero's training cases."""
    cases, folds = read_fixture(args.fixture)
    network, files, splits, create_dataset, _ = medicai_streams(
        args,
        cases,
        folds,
        validation_batches=max(16, args.batches, args.validation_batches),
        num_threads=1,
    )
    train = set(splits[0]["train"])
    train_files = [path for path in files if path.stem in train]
    report.update(fixture_sha256=checksum(args.fixture), augmentation=False, **network)
    directory = args.work / "frozen"
    if args.epochs is None:
        stream = create_dataset(train_files, augment=False)
        report["batches"] = freeze_batches(stream, directory, args.batches)
    else:
        val = splits[0]["val"]
        val_files = [path for path in files if path.stem in val]
        report["batches"] = store_replay_batches(
            balanced_samples(train_files, create_dataset, args.batches), directory
        )
        report["validation_batches"] = store_replay_batches(
            (
                ([], batch)
                for batch in islice(
                    create_dataset(val_files, augment=False), args.validation_batches
                )
            ),
            directory / "validation",
        )
        if (len(report["batches"]), len(report["validation_batches"])) != (
            args.batches,
            args.validation_batches,
        ):
            raise RuntimeError("Capture did not yield the requested train and validation batches.")
        report["training_frames"] = sorted(train)
        report["training_patients"] = sorted({cases[key]["patient"] for key in train})
        report["validation_frames"] = list(val)
        report["capture_bytes"] = sum(
            row["bytes"] for row in chain(report["batches"], report["validation_batches"])
        )
    write_json(directory / "manifest.json", report)


def evaluate_medicai(pipeline, model, cases: dict, ids: list[str], destination: Path) -> dict:
    """Run production source-space inference on the live final-epoch model."""
    from medicai.trainers.nnunet import DatasetManifest
    from medicai.trainers.nnunet.inference.predictor import (
        FinalOutputPredictor,
        export_prediction,
        predict_volume,
        prepare_volume,
    )
    from medicai.trainers.nnunet.inference.tta import TTAConfig
    from medicai.trainers.nnunet.utils.config import DatasetFingerprint, nnUNetPlan

    plan = nnUNetPlan.from_json(pipeline.plan_path)
    network = plan.get_configuration(CONFIGURATION)
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    predictor = FinalOutputPredictor(model, tta=TTAConfig.resolve([], network, {}))
    destination.mkdir(parents=True)
    for case_id in ids:
        volume = prepare_volume(
            [Path(cases[case_id]["image"])],
            manifest=manifest,
            plan=plan,
            network=network,
            fingerprint=fingerprint,
            configuration=CONFIGURATION,
        )
        prediction = predict_volume(
            predictor,
            volume.image,
            network,
            overlap=0.5,
            mode="gaussian",
            padding_mode="constant",
            cval=0,
        )
        export_prediction(
            volume, prediction, manifest.task, destination / f"{case_id}.nii.gz", None
        )
    return score_exports(destination, cases, ids)


@contextmanager
def medicai_steps(args: argparse.Namespace, report: dict):
    """Exercise the default Keras training objective and optimizer."""
    import keras

    from medicai.trainers.nnunet import nnUNetPipeline

    if keras.config.backend() != "jax":
        raise ValueError("The MedicAI arm requires the JAX backend.")
    keras.utils.set_random_seed(args.seed)
    keras.mixed_precision.set_global_policy("mixed_float16" if args.device == "cuda" else "float32")
    with keras.device("gpu:0" if args.device == "cuda" else "cpu"):
        pipeline = nnUNetPipeline(args.work / "medicai")
        pipeline.set_configuration(CONFIGURATION)
        pipeline.compile(jit_compile=args.device == "cuda")
        model = pipeline._compiled_trainer.model
        report["parameters"] = model.count_params()
        report["runtime"] = keras.__version__
        report["loss_convention"] = "cross_entropy_plus_one_minus_dice"
        if getattr(args, "upstream_prepared", False):
            report["initial_weight_sha256"] = weight_digest(
                keras.ops.convert_to_numpy(weight) for weight in model.weights
            )

        def train(batch):
            if args.epochs is not None:
                model.reset_metrics()
            return float(model.train_on_batch(*batch, return_dict=True)["loss"])

        def predict(images):
            return np.asarray(model.predict_on_batch(images)["final"])

        def evaluate():
            cases, folds = read_fixture(args.fixture)
            return evaluate_medicai(
                pipeline,
                model,
                cases,
                folds[0]["val"],
                getattr(args, "exports", None) or args.work / "medicai_exports",
            )

        yield ReplayEngine(
            train,
            predict,
            lambda: int(keras.ops.convert_to_numpy(model.optimizer.iterations)),
            model.optimizer.learning_rate.assign,
            evaluate,
        )


def upstream_environment(work: Path) -> dict[str, str]:
    """Set upstream's runtime paths for an isolated native reference workspace."""
    return {
        "nnUNet_raw": str(work / "raw"),
        "nnUNet_preprocessed": str(work / "cache"),
        "nnUNet_results": str(work / "models"),
        "nnUNet_compile": "false",
    }


def prepare_upstream_replay(
    args: argparse.Namespace, work: Path, cases: dict, folds: list, report: dict
) -> dict:
    """Stage and plan the stock reference once, without starting a training run."""
    planning = argparse.Namespace(
        **{
            **vars(args),
            "work": work,
            "epochs": args.epochs or 1,
            "fingerprint_only": True,
            "val_steps": 1,
        }
    )
    prepare_upstream(planning, cases, folds, report)
    return report.pop("plan")


@contextmanager
def upstream_steps(args: argparse.Namespace, frozen: dict, report: dict):
    """Exercise a native nnU-Net trainer without its own data loader or schedule."""
    cases, folds = read_fixture(args.fixture)
    work = args.work / "upstream"
    if getattr(args, "upstream_prepared", False):
        plans = json.loads((work / "cache" / DATASET / "nnUNetPlans.json").read_text())
    else:
        plans = prepare_upstream_replay(args, work, cases, folds, report)
    network = plans["configurations"][CONFIGURATION]
    for key in ("patch_size", "batch_size", "spacing"):
        if not np.allclose(network[key], frozen[key], rtol=1e-6, atol=1e-6):
            raise ValueError(f"The upstream and frozen plans disagree on {key}.")
    dataset = json.loads((work / "raw" / DATASET / "dataset.json").read_text())
    with patch.dict(os.environ, upstream_environment(work)):
        import torch
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

        torch.manual_seed(args.seed)
        device = torch.device(args.device)
        # The upstream CLI injects this runtime flag before constructing the trainer.
        plans["continue_training"] = False
        trainer = nnUNetTrainer(plans, CONFIGURATION, 0, dataset, device=device)
        trainer.network = trainer.build_network_architecture(
            trainer.plans_manager,
            trainer.configuration_manager,
            len(dataset["channel_names"]),
            trainer.label_manager.num_segmentation_heads,
            enable_deep_supervision=True,
        ).to(device)
        trainer.optimizer, _ = trainer.configure_optimizers()
        trainer.loss = trainer._build_loss()
        report["parameters"] = sum(p.numel() for p in trainer.network.parameters())
        report["runtime"] = version("nnunetv2")
        report["loss_convention"] = "cross_entropy_minus_dice"
        if getattr(args, "upstream_prepared", False):
            report["initial_weight_sha256"] = weight_digest(
                weight.detach().cpu().numpy() for weight in trainer.network.state_dict().values()
            )
        actual = []
        hook = trainer.optimizer.register_step_post_hook(lambda *_: actual.append(None))

        def train(batch):
            images, targets = batch
            # Only the native reference needs this channels-first interface.
            data = {
                "data": torch.from_numpy(np.ascontiguousarray(np.moveaxis(images, -1, 1))),
                "target": [
                    torch.from_numpy(np.ascontiguousarray(np.moveaxis(target, -1, 1))).long()
                    for target in targets.values()
                ],
            }
            trainer.network.train()
            return float(trainer.train_step(data)["loss"])

        def predict(images):
            data = torch.from_numpy(np.ascontiguousarray(np.moveaxis(images, -1, 1)))
            trainer.network.eval()
            with torch.no_grad(), torch.autocast("cuda", enabled=args.device == "cuda"):
                logits = trainer.network(data.to(device))[0]
            return np.moveaxis(logits.float().cpu().numpy(), 1, -1)

        def set_rate(rate):
            for group in trainer.optimizer.param_groups:
                group["lr"] = rate

        def evaluate():
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

            trainer.set_deep_supervision_enabled(False)
            predictor = nnUNetPredictor(use_mirroring=False, device=device)
            predictor.manual_initialization(
                trainer.network,
                trainer.plans_manager,
                trainer.configuration_manager,
                [trainer.network.state_dict()],
                dataset,
                type(trainer).__name__,
                None,
            )
            destination = getattr(args, "exports", None) or work / "exports"
            destination.mkdir(parents=True)
            predictor.predict_from_files_sequential(
                str(work / "raw" / DATASET / "holdout"), str(destination)
            )
            return score_exports(destination, cases, folds[0]["val"])

        try:
            yield ReplayEngine(train, predict, lambda: len(actual), set_rate, evaluate)
        finally:
            hook.remove()


def score_patches(engine: ReplayEngine, batches: list) -> dict:
    """Score a fixed patch set consistently for both native heads."""
    return snapshot_scores(
        [engine.predict(images) for images, _ in batches],
        [labels["final"][..., 0] for _, labels in batches],
    )


def replay_epochs(
    args: argparse.Namespace,
    engine: ReplayEngine,
    directory: Path,
    frozen: dict,
    report: dict,
    *,
    epoch_orders: list[list[int]] | None = None,
    validation_directory: Path | None = None,
) -> None:
    """Replay disk-backed batches with the long-fold polynomial LR schedule."""
    records = frozen["batches"]
    validation = frozen["validation_batches"]
    val_batches = read_batches(validation_directory or directory / "validation", validation)
    rng = np.random.default_rng(args.seed)
    report.update(
        epochs=[],
        frozen_validation=validation,
        validation_frames=frozen["validation_frames"],
        training_frames=frozen["training_frames"],
        training_patients=frozen["training_patients"],
        initial_validation=score_patches(engine, val_batches),
    )
    for epoch in range(args.epochs):
        started = perf_counter()
        order = (
            epoch_orders[epoch]
            if epoch_orders is not None
            else rng.permutation(len(records)).tolist()
        )
        rate = 0.01 * (1 - epoch / args.epochs) ** 0.9
        engine.set_rate(rate)
        losses = [engine.train(read_batch(directory, records[index])) for index in order]
        finite = np.isfinite(losses)
        row = {
            "epoch": epoch,
            "batch_order": order,
            "updates": engine.updates(),
            "learning_rate": rate,
            "training_loss": float(np.mean(np.asarray(losses)[finite])) if finite.any() else None,
            "nonfinite_losses": int((~finite).sum()),
            "validation_patches": score_patches(engine, val_batches),
            "epoch_seconds": perf_counter() - started,
        }
        report["epochs"].append(row)
        print(
            json.dumps({key: value for key, value in row.items() if key != "batch_order"}),
            flush=True,
        )
        write_json(args.output, report)
    report["held_out_scores"] = engine.evaluate()


def replay_short(
    args: argparse.Namespace, engine: ReplayEngine, batches: list, report: dict
) -> None:
    """Preserve the original short, fixed-rate overfit diagnostic."""
    report.update(checkpoints=[], learning_rate=0.01)
    steps = {0, 1, 8, 32, 64, 128, args.steps}
    for step in range(args.steps + 1):
        loss = engine.train(batches[(step - 1) % len(batches)]) if step else None
        if step in steps:
            row = {
                "steps": step,
                "updates": engine.updates(),
                "training_loss": loss if loss is not None and np.isfinite(loss) else None,
                "classes": score_patches(engine, batches),
            }
            report["checkpoints"].append(row)
            print(json.dumps(row), flush=True)
            write_json(args.output, report)


def run(args: argparse.Namespace) -> None:
    """Write per-class snapshots before training and at fixed replay steps."""
    report = {"arm": args.arm, "seed": args.seed, "steps": args.steps, "replay_epochs": args.epochs}
    started = perf_counter()
    try:
        if args.arm == "freeze":
            freeze(args, report)
        else:
            directory = args.work / "frozen"
            frozen = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            if checksum(args.fixture) != frozen["fixture_sha256"]:
                raise ValueError("The shared case fixture changed after patch capture.")
            records = frozen["batches"]
            if args.epochs is not None and (
                len(records) != args.steps
                or len(frozen.get("validation_batches", ())) != args.validation_batches
            ):
                raise ValueError("The replay schedule does not match the captured batch counts.")
            report["frozen_batches"] = records
            context = (
                medicai_steps(args, report)
                if args.arm == "medicai"
                else upstream_steps(args, frozen, report)
            )
            with context as engine:
                if args.epochs is None:
                    replay_short(args, engine, read_batches(directory, records), report)
                else:
                    replay_epochs(args, engine, directory, frozen, report)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("freeze", "medicai", "upstream"))
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--epochs", type=int, help="Replay the whole shared stream once per epoch.")
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if min(args.steps, args.batches, args.validation_batches) < 1:
        parser.error("Train and validation batch counts must be positive.")
    if args.epochs is not None and (args.epochs < 1 or args.batches != args.steps):
        parser.error("Epoch replay needs positive epochs and matching --batches and --steps.")
    run(args)


if __name__ == "__main__":
    main()
