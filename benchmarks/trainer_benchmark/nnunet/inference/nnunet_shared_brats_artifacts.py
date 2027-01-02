"""Train upstream once and freeze BraTS validation artifacts for parity checks."""

import argparse
import json
from functools import wraps
from pathlib import Path
from shutil import copy2
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_postprocessing_parity import (
    compare_postprocessing,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _CONFIG,
    _DATASET,
    _find_cases,
    _folds,
    _read_json,
    _run_upstream,
    _set_upstream_paths,
    _write_json,
)


def partition_validation(split: dict) -> tuple[list[str], str]:
    """Reserve the final validation case before fitting any cleanup rules."""
    validation = list(split["val"])
    ids = set(validation)
    if len(ids) < 3 or len(ids) != len(validation) or ids.intersection(split["train"]):
        raise ValueError("Use at least three distinct validation cases outside the training fold.")
    return validation[:-1], validation[-1]


def _numpy_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot save upstream property of type {type(value).__name__}.")


def capture_logits(export, directory: Path):
    """Keep a copy of the logits and properties received by upstream's exporter."""

    @wraps(export)
    def capture(
        predicted_logits,
        properties,
        configuration_manager,
        plans_manager,
        dataset_json,
        output_prefix,
        *args,
        **kwargs,
    ):
        case = Path(output_prefix).name
        stored = directory / f"{case}.npz"
        if stored.exists():
            raise ValueError(f"Already captured pre-export logits for {case}.")
        scores = predicted_logits.detach().cpu().numpy()
        metadata = json.dumps(properties, default=_numpy_json, allow_nan=False)
        np.savez_compressed(stored, logits=scores, properties=np.asarray(metadata))
        return export(
            predicted_logits,
            properties,
            configuration_manager,
            plans_manager,
            dataset_json,
            output_prefix,
            *args,
            **kwargs,
        )

    return capture


def run_benchmark(dataset_root: Path, work: Path, output: Path, *, mode: str) -> dict:
    """Freeze one fold's raw masks, checkpoint, plans, and logits, then compare cleanup."""
    cases = _find_cases(dataset_root, 12)
    splits = _folds(list(cases))
    fold = 0
    fit_ids, replay_id = partition_validation(splits[fold])
    args = SimpleNamespace(
        fold=fold,
        epochs=2,
        train_steps=32,
        val_steps=4,
        batch_size=2,
        seed=19,
        patch_size=[128, 128, 128],
        upstream_mode=mode,
        training_only=False,
    )
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Use an empty artifact output directory: {output}.")
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError(f"Use an empty working directory: {work}.")
    logits_dir = output / "pre_export"
    logits_dir.mkdir()
    report = {
        "fold": fold,
        "split": splits[fold],
        "configuration": _CONFIG,
        "precision": "mixed_float16",
        "mirroring": False,
        "requested_patch_size": args.patch_size,
        **{
            key: getattr(args, key)
            for key in ("epochs", "train_steps", "val_steps", "batch_size", "seed")
        },
        "postprocessing_fit_cases": fit_ids,
        "postprocessing_replay_case": replay_id,
    }
    _write_json(output / "run.json", report)

    # nnU-Net reads these paths at import time.
    _set_upstream_paths(work)
    from nnunetv2.inference import predict_from_raw_data

    export = capture_logits(predict_from_raw_data.export_prediction_from_logits, logits_dir)
    with patch.object(predict_from_raw_data, "export_prediction_from_logits", export):
        _run_upstream(args, work, cases, splits, report)
    _write_json(output / "run.json", report)

    validation_ids = {*fit_ids, replay_id}
    if {p.stem for p in logits_dir.glob("*.npz")} != validation_ids:
        raise RuntimeError("The captured logits do not match the designated validation cases.")
    raw_dataset = work / "raw" / _DATASET
    copy2(raw_dataset / "dataset.json", output / "dataset.json")
    copy2(work / "cache" / _DATASET / "nnUNetPlans.json", output / "plans.json")
    (checkpoint,) = (work / "models" / _DATASET).glob(f"*/fold_{fold}/checkpoint_final.pth")
    copy2(checkpoint, output / checkpoint.name)

    from medicai.trainers.nnunet.preprocessing import hash_source_file

    report["checkpoint"] = {"file": checkpoint.name, "sha256": hash_source_file(checkpoint)}
    report["pre_export_cases"] = sorted(validation_ids)
    _write_json(output / "run.json", report)

    fit, references, replay, replay_reference = (
        output / name for name in ("fit", "references", "replay", "replay_reference")
    )
    for folder in (fit, references, replay, replay_reference):
        folder.mkdir()
    for case in sorted(validation_ids):
        filename = f"{case}.nii.gz"
        mask_dir, truth_dir = (replay, replay_reference) if case == replay_id else (fit, references)
        copy2(work / "predictions" / filename, mask_dir / filename)
        copy2(raw_dataset / "labelsTr" / filename, truth_dir / filename)

    comparison = compare_postprocessing(
        fit,
        references,
        replay,
        _read_json(output / "dataset.json"),
        _read_json(output / "plans.json"),
        work / "postprocessing",
    )
    _write_json(output / "postprocessing_parity.json", comparison)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--upstream-mode", choices=("cuda_eager", "cuda_default"), default="cuda_default"
    )
    args = parser.parse_args()
    comparison = run_benchmark(
        args.dataset_root.resolve(),
        args.work_dir.resolve(),
        args.output_dir.resolve(),
        mode=args.upstream_mode,
    )
    print(f"Postprocessing parity matched: {comparison['matches']}")


if __name__ == "__main__":
    main()
