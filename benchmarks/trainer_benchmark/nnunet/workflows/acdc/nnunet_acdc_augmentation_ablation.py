"""Change only augmentation on shared preprocessed ACDC crops."""

import argparse
import json
import os
import random
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_frozen_fit import (
    checksum_array,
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
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_stream_crossover import (
    archive_batch,
    capture_stream,
    epoch_orders,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    DATASET,
    SEED,
    checksum,
    write_json,
)


def common_patch_shape(final: tuple[int, ...], *inputs: tuple[int, ...]) -> tuple[int, ...]:
    """Use enough context for both transforms without moving the final patch's center."""
    return tuple(
        largest + (largest - target) % 2
        for target, largest in zip(final, map(max, zip(final, *inputs, strict=True)), strict=True)
    )


def center_patch(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Center-crop spatial axes, keeping any trailing channels."""
    if len(shape) > value.ndim or any(size < need for size, need in zip(value.shape, shape)):
        raise ValueError("Array must contain the requested central patch.")
    starts = [(size - need) // 2 for size, need in zip(value.shape, shape)]
    return value[
        tuple(slice(start, start + size) for start, size in zip(starts, shape, strict=True))
    ]


def make_upstream_augmentation(args: argparse.Namespace, cases: dict, folds: list, report: dict):
    """Reuse the stock upstream transforms without sampler, cache, or target generation."""
    work = args.work / "upstream"
    plans = prepare_upstream_replay(args, work, cases, folds, report)
    network = plans["configurations"][CONFIGURATION]
    with patch.dict(os.environ, upstream_environment(work)):
        import torch
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

        torch.set_num_threads(2)
        dataset = json.loads((work / "raw" / DATASET / "dataset.json").read_text(encoding="utf-8"))
        plans["continue_training"] = False
        trainer = nnUNetTrainer(plans, CONFIGURATION, 0, dataset, device=torch.device("cpu"))
        rotation, dummy_2d, initial, mirrors = (
            trainer.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        )
        if any(trainer.configuration_manager.use_mask_for_norm):
            raise ValueError("This fixed-crop ACDC comparison expects unmasked normalization.")
        augment = trainer.get_training_transforms(
            network["patch_size"], rotation, None, mirrors, dummy_2d
        )

    def transform(image, label, key):
        seed = int(np.random.SeedSequence(key).generate_state(1)[0])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        output = augment(
            image=torch.from_numpy(np.ascontiguousarray(np.moveaxis(image, -1, 0))),
            segmentation=torch.from_numpy(np.ascontiguousarray(label[None, ...], dtype=np.int16)),
        )
        return (
            np.moveaxis(np.asarray(output["image"]), 0, -1),
            np.asarray(output["segmentation"])[0],
        )

    return network, tuple(map(int, initial)), transform


def capture(args: argparse.Namespace, cases: dict, folds: list, report: dict) -> None:
    """Draw each enlarged crop once and persist its paired augmentation outputs."""
    import keras

    from medicai.trainers.nnunet import nnUNetPipeline
    from medicai.trainers.nnunet.sampling.dataset import nnUNetDataset
    from medicai.trainers.nnunet.utils.config import TrainingConfig, nnUNetPlan

    if keras.config.backend() != "jax":
        raise RuntimeError("Use the JAX backend for MedicAI's native augmentation path.")
    keras.utils.set_random_seed(args.seed)
    contract, files, splits, make_dataset, augmentor = medicai_streams(
        args, cases, folds, validation_batches=args.validation_batches, num_threads=2
    )
    reference, initial, native_augment = make_upstream_augmentation(args, cases, folds, report)
    for key in ("patch_size", "batch_size", "spacing"):
        if not np.allclose(contract[key], reference[key], rtol=1e-6, atol=1e-6):
            raise ValueError(f"The plans disagree on {key}.")
    if augmentor.normalization_mask_channels:
        raise ValueError("This fixed-crop ACDC comparison expects unmasked normalization.")
    plan = nnUNetPlan.from_json(nnUNetPipeline(args.work / "medicai").plan_path)
    target = tuple(contract["patch_size"])
    initial = common_patch_shape(target, augmentor.initial_patch_size, initial)
    train, val = (set(splits[0][key]) for key in ("train", "val"))
    paths = [path for path in files if path.stem in train]
    sampler = nnUNetDataset(
        case_files=paths,
        batch_size=contract["batch_size"],
        patch_size=initial,
        augmentor=None,
        augment=True,
        final_patch_size=target,
        train_cfg=TrainingConfig(),
        net_cfg=plan.get_configuration(CONFIGURATION),
        properties_dirname=plan.preprocessed_properties_dirname,
        source_spatial_dims=3,
    )
    root = args.work / "ablation"
    validation, shape = capture_stream(
        (
            ([], batch)
            for batch in make_dataset([path for path in files if path.stem in val], augment=False)
        ),
        root / "validation",
        count=args.validation_batches,
        allowed_cases=val,
    )
    policies = {"none": ("none", 0)}
    policies.update(
        {
            f"{policy}_{seed}": (policy, seed)
            for policy in ("medicai", "upstream")
            for seed in args.aug_seeds
        }
    )
    variants: dict[str, list[dict]] = {name: [] for name in policies}
    for name in variants:
        (root / name).mkdir()
    crop_ids = []
    for index in range(args.epochs * args.steps):
        rng = random.Random(f"{args.crop_seed}:{index}")
        crops = []
        keys = []
        for slot in range(sampler.batch_size):
            case = rng.choice(paths)
            image, label, _, _ = sampler._crop_patch(rng, case, slot)
            if label.ndim == image.ndim:
                label = label[..., 0]
            crops.append((image, label))
            keys.append(case.stem)
        raw_hash = sha256(
            "".join(checksum_array(array) for crop in crops for array in crop).encode("ascii")
        ).hexdigest()
        crop_ids.append(raw_hash)
        for name, (policy, seed) in policies.items():
            images, labels = [], []
            for slot, (source_image, source_label) in enumerate(crops):
                image, label = source_image.copy(), source_label.copy()
                key = (seed, index, slot)
                if policy == "medicai":
                    image, label = augmentor(image, label, patch_key=key)
                elif policy == "upstream":
                    image, label = native_augment(image, label, key)
                else:
                    image, label = center_patch(image, target), center_patch(label, target)
                images.append(np.asarray(image, dtype=np.float32))
                label = np.asarray(label, dtype=np.int32)
                labels.append(np.where(label == -1, 0, label))
            targets = sampler._make_deep_supervision_targets(np.stack(labels)[..., None])
            location = root / name / f"batch_{index:04}.npz"
            record = archive_batch(location, keys, (np.stack(images), targets), shape)
            variants[name].append({**record, "crop_sha256": raw_hash})
        if (index + 1) % args.steps == 0:
            print(
                f"Captured {index + 1} shared crop batches for {len(variants)} policies.",
                flush=True,
            )
    report.update(
        **contract,
        initial_patch_size=list(initial),
        validation_batches=validation,
        validation_frames=sorted(val),
        training_frames=sorted(train),
        training_patients=sorted({cases[key]["patient"] for key in train}),
        variants=variants,
        crop_ids=crop_ids,
        crop_seed=args.crop_seed,
        aug_seeds=args.aug_seeds,
    )
    write_json(root / "manifest.json", report)


def run(args: argparse.Namespace) -> None:
    """Capture paired variants or replay one with the same native upstream optimizer."""
    started = perf_counter()
    cases, folds = read_fixture(args.fixture)
    protocol = dict(
        fixture_sha256=checksum(args.fixture),
        epochs=args.epochs,
        steps=args.steps,
        seed=args.seed,
        validation_count=args.validation_batches,
    )
    report = {"arm": args.arm, **protocol}
    try:
        if args.arm == "capture":
            capture(args, cases, folds, report)
        else:
            root = args.work / "ablation"
            saved = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if any(saved[key] != value for key, value in protocol.items()):
                raise ValueError("The fit does not match the saved shared-crop protocol.")
            records = saved["variants"][args.arm]
            if [row["crop_sha256"] for row in records] != saved["crop_ids"]:
                raise ValueError("The variant doesn't follow the shared crop order.")
            order = epoch_orders(args.epochs, args.steps, len(records))
            args.upstream_prepared = True
            args.exports = args.work / "exports" / args.arm
            report["input_sha256"] = [row["sha256"] for row in records]
            with upstream_steps(args, saved, report) as engine:
                replay_epochs(
                    args,
                    engine,
                    root / args.arm,
                    {**saved, "batches": records},
                    report,
                    epoch_orders=order,
                    validation_directory=root / "validation",
                )
                if engine.updates() < 1:
                    raise RuntimeError("No optimizer updates completed.")
        report["complete"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["seconds"] = perf_counter() - started
        write_json(args.output, report)


def main() -> None:
    """Run one fixed-crop capture or one fresh-process upstream fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", help="capture, none, medicai_<seed>, or upstream_<seed>.")
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--crop-seed", type=int, default=41)
    parser.add_argument("--aug-seeds", nargs="+", default=[71, 99], type=int)
    args = parser.parse_args()
    if min(args.epochs, args.steps, args.validation_batches) < 1 or min(args.aug_seeds) < 0:
        parser.error("Use positive budgets and nonnegative augmentation seeds.")
    if len(set(args.aug_seeds)) != len(args.aug_seeds):
        parser.error("Augmentation seeds must be distinct.")
    run(args)


if __name__ == "__main__":
    main()
