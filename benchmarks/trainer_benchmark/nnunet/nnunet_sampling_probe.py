"""Check whether extra Grain reads change seeded nnU-Net patches."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import replace
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import keras

from benchmarks.trainer_benchmark.nnunet.nnunet_augmentation_profile import _CONFIGURATION, _SEED
from benchmarks.trainer_benchmark.nnunet.nnunet_fit_batches import _array_digest, _batch_arrays
from benchmarks.trainer_benchmark.nnunet.recipes import SpatialOnlyPipeline
from medicai.trainers.nnunet import CrossValidationConfig, nnUNetPipeline
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.transforms.augmentation import AugmentationPipeline


def _crop_only(config, **kwargs):
    return AugmentationPipeline(
        replace(config, prob_rotation=0, prob_scale=0, prob_mirror=0), **kwargs
    )


def _read(
    work_dir: Path, *, batches: int, probes: int, threads: int, crop_only: bool
) -> list[dict[str, str]]:
    keras.utils.set_random_seed(_SEED)
    pipeline = (SpatialOnlyPipeline if crop_only else nnUNetPipeline)(work_dir)
    transform_context = (
        patch.object(pipeline_module, "AugmentationPipeline", _crop_only)
        if crop_only
        else nullcontext()
    )
    with transform_context:
        stream = pipeline.dataset(
            configuration=_CONFIGURATION,
            cross_validation=CrossValidationConfig(n_folds=3),
            num_threads=threads,
            seed=_SEED,
        )
    if probes:
        for _ in islice(stream, probes):
            pass
    return [
        {key: _array_digest(value) for key, value in _batch_arrays(batch).items()}
        for batch in islice(stream, batches)
    ]


def main() -> None:
    """Compare one seeded stream before and after a shape-probe-like read."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=4)
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("--batches must be positive.")
    report = {}
    for name, crop_only in (("crop_only", True), ("augmented", False)):
        original = _read(
            args.work_dir, batches=args.batches, probes=0, threads=1, crop_only=crop_only
        )
        for variant, probes, threads in (("after_probe", 2, 1), ("threaded", 0, 3)):
            actual = _read(
                args.work_dir,
                batches=args.batches,
                probes=probes,
                threads=threads,
                crop_only=crop_only,
            )
            mismatches = {
                index: sorted(key for key in before if before[key] != after[key])
                for index, (before, after) in enumerate(zip(original, actual, strict=True))
                if before != after
            }
            report.setdefault(name, {})[variant] = {
                "batches": len(actual),
                "mismatches": mismatches,
            }
    encoded = json.dumps(report, indent=2)
    args.report.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
