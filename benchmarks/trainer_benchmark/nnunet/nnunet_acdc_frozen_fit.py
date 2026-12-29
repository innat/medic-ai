"""Compare early learning on identical, unaugmented ACDC training patches."""

import argparse
import json
import os
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_long_fold import CONFIGURATION, read_fixture
from benchmarks.trainer_benchmark.nnunet.nnunet_paired_acdc import (
    DATASET,
    LABELS,
    SEED,
    checksum,
    prepare_upstream,
    write_json,
)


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


def read_batches(directory: Path, records: list[dict]) -> list[tuple[np.ndarray, dict]]:
    """Read each verified replay batch in its recorded head order."""
    batches = []
    for record in records:
        path = directory / record["file"]
        if checksum(path) != record["sha256"]:
            raise ValueError(f"Frozen batch bytes changed: {path}.")
        with np.load(path, allow_pickle=False) as arrays:
            batches.append((arrays["image"], {key: arrays[key] for key in arrays.files[1:]}))
    return batches


def freeze(args: argparse.Namespace, report: dict) -> None:
    """Plan the cohort and sample patches from fold zero's training cases."""
    from medicai.trainers.nnunet import (
        CaseRecord,
        CrossValidationConfig,
        DatasetManifest,
        TaskSpec,
        nnUNetPipeline,
    )
    from medicai.trainers.nnunet.utils.config import TrainingConfig

    cases, folds = read_fixture(args.fixture)
    pipeline = nnUNetPipeline(args.work / "medicai")
    DatasetManifest(
        task=TaskSpec("multi_class", ["cineMRI"], LABELS),
        cases=[CaseRecord(key, c["image"], c["label"]) for key, c in cases.items()],
        name="ACDCFrozenFit",
    ).to_json(pipeline.manifest_file)
    plan = pipeline.plan()
    pipeline.set_configuration(CONFIGURATION)
    pipeline.preprocess(configurations=CONFIGURATION, num_workers=1)
    files, splits, create_dataset, _ = pipeline._build_datasets(
        plan,
        TrainingConfig(),
        cross_validation=CrossValidationConfig(splits=folds),
        num_threads=1,
        validation_batches=16,
    )
    train = set(splits[0]["train"])
    stream = create_dataset([path for path in files if path.stem in train], augment=False)
    network = plan.get_configuration(CONFIGURATION)
    report.update(
        fixture_sha256=checksum(args.fixture),
        patch_size=list(network.patch_size),
        batch_size=network.batch_size,
        spacing=list(network.target_spacing),
        augmentation=False,
        batches=freeze_batches(stream, args.work / "frozen", args.batches),
    )
    write_json(args.work / "frozen" / "manifest.json", report)


@contextmanager
def medicai_steps(args: argparse.Namespace, batches: list, report: dict):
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

        def train(index):
            return float(model.train_on_batch(*batches[index], return_dict=True)["loss"])

        def predict(index):
            return np.asarray(model.predict_on_batch(batches[index][0])["final"])

        yield train, predict, lambda: int(keras.ops.convert_to_numpy(model.optimizer.iterations))


@contextmanager
def upstream_steps(args: argparse.Namespace, frozen: dict, batches: list, report: dict):
    """Exercise a native nnU-Net trainer without its own data loader or schedule."""
    cases, folds = read_fixture(args.fixture)
    work = args.work / "upstream"
    planning = argparse.Namespace(**vars(args))
    planning.work, planning.fingerprint_only, planning.val_steps = work, True, 1
    prepare_upstream(planning, cases, folds, report)
    plans = report.pop("plan")
    network = plans["configurations"][CONFIGURATION]
    for key in ("patch_size", "batch_size", "spacing"):
        if not np.allclose(network[key], frozen[key], rtol=1e-6, atol=1e-6):
            raise ValueError(f"The upstream and frozen plans disagree on {key}.")
    dataset = json.loads((work / "raw" / DATASET / "dataset.json").read_text())
    paths = {
        "nnUNet_raw": str(work / "raw"),
        "nnUNet_preprocessed": str(work / "cache"),
        "nnUNet_results": str(work / "models"),
        "nnUNet_compile": "false",
    }
    with patch.dict(os.environ, paths):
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
        actual = []
        hook = trainer.optimizer.register_step_post_hook(lambda *_: actual.append(None))
        # Only the native reference needs this channels-first interface.
        data = [
            {
                "data": torch.from_numpy(np.ascontiguousarray(np.moveaxis(images, -1, 1))),
                "target": [
                    torch.from_numpy(np.ascontiguousarray(np.moveaxis(target, -1, 1))).long()
                    for target in targets.values()
                ],
            }
            for images, targets in batches
        ]

        def train(index):
            trainer.network.train()
            return float(trainer.train_step(data[index])["loss"])

        def predict(index):
            trainer.network.eval()
            with torch.no_grad(), torch.autocast("cuda", enabled=args.device == "cuda"):
                logits = trainer.network(data[index]["data"].to(device))[0]
            return np.moveaxis(logits.float().cpu().numpy(), 1, -1)

        try:
            yield train, predict, lambda: len(actual)
        finally:
            hook.remove()


def run(args: argparse.Namespace) -> None:
    """Write per-class snapshots before training and at fixed replay steps."""
    report = {"arm": args.arm, "seed": args.seed, "steps": args.steps}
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
            batches = read_batches(directory, records)
            report.update(frozen_batches=records, checkpoints=[], learning_rate=0.01)
            steps = {0, 1, 8, 32, 64, 128, args.steps}
            engine = (
                medicai_steps(args, batches, report)
                if args.arm == "medicai"
                else upstream_steps(args, frozen, batches, report)
            )
            with engine as (train, predict, updates):
                for step in range(args.steps + 1):
                    loss = train((step - 1) % len(batches)) if step else None
                    if step in steps:
                        scores = snapshot_scores(
                            [predict(i) for i in range(len(batches))],
                            [labels["final"][..., 0] for _, labels in batches],
                        )
                        row = {
                            "steps": step,
                            "updates": updates(),
                            "training_loss": (
                                loss if loss is not None and np.isfinite(loss) else None
                            ),
                            "classes": scores,
                        }
                        report["checkpoints"].append(row)
                        print(json.dumps(row), flush=True)
                        write_json(args.output, report)
                if updates() < 1:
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
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if min(args.steps, args.batches) < 1:
        parser.error("--steps and --batches must be positive.")
    run(args)


if __name__ == "__main__":
    main()
