"""Audit class exposure in the native ACDC training and validation loaders."""

import argparse
import json
import os
import random
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_augmentation_ablation import (
    center_patch,
)
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_frozen_fit import (
    medicai_streams,
    prepare_upstream_replay,
    upstream_environment,
)
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_long_fold import (
    CONFIGURATION,
    read_fixture,
)
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_stream_crossover import (
    upstream_batch,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    DATASET,
    DATASET_ID,
    LABELS,
    SEED,
    run_command,
    write_json,
)


class Exposure:
    """Count patch presence and voxel exposure, split by foreground-forced slot."""

    def __init__(self, patch_size: tuple[int, ...]) -> None:
        self.patch_size = patch_size
        self.case_counts: dict[str, int] = {}
        self.groups: dict[str, dict] = {}
        self.target_shapes: dict[str, list[int]] = {}

    @staticmethod
    def count(label: np.ndarray) -> np.ndarray:
        """Count bins for padding (-1), background, RV, myocardium and LV."""
        if label.dtype.kind not in "iu" or label.min() < -1 or label.max() >= len(LABELS):
            raise ValueError("Unexpected ACDC label ID or dtype.")
        shifted = label.ravel().astype(np.int32, copy=False) + 1
        return np.bincount(shifted, minlength=len(LABELS) + 1)

    def crop(self, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Measure the full crop and its unwarped center before mutating transforms run."""
        expanded = self.count(label)
        center = (
            expanded
            if label.shape == self.patch_size
            else self.count(center_patch(label, self.patch_size))
        )
        return expanded, center

    def record(
        self,
        case: str,
        forced: bool,
        crop: tuple[np.ndarray, np.ndarray],
        targets: dict[str, np.ndarray],
    ) -> None:
        """Aggregate one sample without storing any patch arrays."""
        if targets["final"].shape != (*self.patch_size, 1):
            raise ValueError("Full-resolution target does not match the planned patch.")
        shapes = {name: list(label.shape[:-1]) for name, label in targets.items()}
        if self.target_shapes and shapes != self.target_shapes:
            raise ValueError("Deep-supervision scales changed within the stream.")
        self.target_shapes = shapes
        self.case_counts[case] = self.case_counts.get(case, 0) + 1
        counts = dict(zip(("expanded", "center"), crop, strict=True))
        counts.update({name: self.count(label) for name, label in targets.items()})
        group = self.groups.setdefault("forced" if forced else "random", {})
        for stage, bins in counts.items():
            row = group.setdefault(
                stage,
                dict(patches=0, padding=0, voxels={}, present={}, losses={}, gains={}),
            )
            reference = counts["center"] if stage == "final" else counts["final"]
            row["patches"] += 1
            row["padding"] += int(bins[0])
            for name, index in LABELS.items():
                n = int(bins[index + 1])
                row["voxels"][name] = row["voxels"].get(name, 0) + n
                row["present"][name] = row["present"].get(name, 0) + int(n > 0)
                if index and (stage == "final" or stage.startswith("aux_")):
                    before = reference[index + 1] > 0
                    row["losses"][name] = row["losses"].get(name, 0) + int(before and not n)
                    row["gains"][name] = row["gains"].get(name, 0) + int(not before and n > 0)

    def summary(self, allowed: set[str], expected_patches: int) -> dict:
        """Verify volume membership and row counts before reporting."""
        if (
            not set(self.case_counts) <= allowed
            or sum(self.case_counts.values()) != expected_patches
        ):
            raise ValueError("Captured patches do not match the planned fold or sample budget.")
        for group in self.groups.values():
            if any(row["patches"] != group["final"]["patches"] for row in group.values()):
                raise ValueError("Some patches are missing an exposure stage.")
        return {
            "case_counts": self.case_counts,
            "target_shapes": self.target_shapes,
            "by_foreground_slot": self.groups,
        }


def medicai(args: argparse.Namespace, cases: dict, folds: list, report: dict) -> None:
    """Trace native Grain crops and the targets actually returned to Keras."""
    import keras

    from medicai.trainers.nnunet.pipeline import _DEFAULT_SEED
    from medicai.trainers.nnunet.sampling.dataset import nnUNetDataset

    keras.utils.set_random_seed(args.seed)
    network, paths, splits, create, augmentor = medicai_streams(
        args, cases, folds, validation_batches=args.validation_batches, num_threads=1
    )
    patch_size = tuple(network["patch_size"])

    for split, budget in (("train", args.steps), ("val", args.validation_batches)):
        allowed = set(splits[0][split])
        exposure = Exposure(patch_size)

        class AuditedDataset(nnUNetDataset):
            def _crop_patch(self, rng, case_file, slot):
                result = super()._crop_patch(rng, case_file, slot)
                forced = self.train_cfg.use_fg_oversampling and slot >= round(
                    self.batch_size * (1 - self.oversample_foreground_percent)
                )
                self.records.append((case_file.stem, forced, exposure.crop(result[1])))
                return result

            def _sample_batch(self, index, *, seed):
                self.records = []
                images, targets = super()._sample_batch(index, seed=seed)
                for slot, (case, forced, crop) in enumerate(self.records):
                    exposure.record(case, forced, crop, {k: v[slot] for k, v in targets.items()})
                return images, targets

        with patch("medicai.trainers.nnunet.pipeline.nnUNetDataset", AuditedDataset):
            stream = create([p for p in paths if p.stem in allowed], augment=split == "train")
            for _ in stream:
                pass
        report[split] = exposure.summary(allowed, budget * network["batch_size"])
    report.update(
        **network, initial_patch_size=list(augmentor.initial_patch_size), sampler_seed=_DEFAULT_SEED
    )


def upstream(args: argparse.Namespace, cases: dict, folds: list, report: dict) -> None:
    """Trace the stock reference loader before and after its own transforms."""
    work = args.work / "upstream"
    plans = prepare_upstream_replay(args, work, cases, folds, report)
    network = plans["configurations"][CONFIGURATION]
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
        train, val = trainer.get_dataloaders()
        for split, stream, budget in (
            ("train", train, args.steps),
            ("val", val, args.validation_batches),
        ):
            loader = stream.data_loader
            transforms = loader.transforms
            exposure = Exposure(tuple(network["patch_size"]))
            crops = []

            def capture(**values):
                crops.append(exposure.crop(np.asarray(values["segmentation"])[0]))
                return transforms(**values)

            with patch.object(loader, "transforms", capture):
                for _ in range(budget):
                    crops.clear()
                    keys, (_, targets) = upstream_batch(next(stream))
                    for slot, (case, crop) in enumerate(zip(keys, crops, strict=True)):
                        exposure.record(
                            case,
                            loader.get_do_oversample(slot),
                            crop,
                            {k: v[slot] for k, v in targets.items()},
                        )
            report[split] = exposure.summary(set(folds[0][split]), budget * network["batch_size"])
        report.update(
            **{key: network[key] for key in ("patch_size", "batch_size", "spacing")},
            initial_patch_size=list(map(int, train.data_loader.patch_size)),
            sampler_seed=args.seed,
        )


def main() -> None:
    """Run one engine in a clean CPU-only subprocess."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("medicai", "upstream"))
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--validation-batches", type=int, default=24)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if min(args.steps, args.validation_batches) < 1:
        parser.error("Both sampling budgets must be positive.")
    args.device = "cpu"
    args.epochs = 1
    cases, folds = read_fixture(args.fixture)
    report = {
        "engine": args.engine,
        "runtime": version("keras" if args.engine == "medicai" else "nnunetv2"),
        "fold": folds[0],
        "framework_seed": args.seed,
        "reference": {"final": "center", "auxiliary": "final"},
    }
    (medicai if args.engine == "medicai" else upstream)(args, cases, folds, report)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
