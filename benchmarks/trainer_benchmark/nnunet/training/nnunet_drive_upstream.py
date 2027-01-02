"""Check native upstream planning and ResEnc M fit capacity on DRIVE."""

import argparse
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from benchmarks.trainer_benchmark.nnunet.planning.nnunet_real_planner_memory import drive_manifest
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import run_command, write_json
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _profile_fit
from medicai.trainers.nnunet.splits import generate_splits

DATASET_ID = "939"
DATASET = f"Dataset{DATASET_ID}_DRIVEMemory"
RESENC = "DriveResEncM"


def stage_drive(dataset_root: Path, work: Path) -> list[str]:
    """Write three lossless RGB channels and 0/1 masks from the shared DRIVE input."""
    from PIL import Image

    manifest = drive_manifest(dataset_root, work / "decoded")
    raw = work / "raw" / DATASET
    images, labels = (raw / name for name in ("imagesTr", "labelsTr"))
    for path in (images, labels):
        path.mkdir(parents=True)
    for case in manifest.cases:
        image = np.load(case.image, allow_pickle=False)
        for index, values in enumerate(np.moveaxis(image, -1, 0)):
            Image.fromarray(values).save(images / f"{case.id}_{index:04d}.png")
        Image.fromarray(np.load(case.label, allow_pickle=False)).save(labels / f"{case.id}.png")
    write_json(
        raw / "dataset.json",
        {
            "channel_names": dict(enumerate(manifest.channel_names)),
            "labels": manifest.task.class_names,
            "numTraining": len(manifest.cases),
            "file_ending": ".png",
            "overwrite_image_reader_writer": "NaturalImage2DIO",
        },
    )
    return [case.id for case in manifest.cases]


def run_reference(args: argparse.Namespace) -> None:
    """Plan both upstream presets and run one bounded native 2D ResEnc M fit."""
    cases = stage_drive(args.dataset_root, args.work)
    cache = args.work / "cache" / DATASET
    env = dict(
        os.environ,
        nnUNet_raw=str(args.work / "raw"),
        nnUNet_preprocessed=str(cache.parent),
        nnUNet_results=str(args.work / "models"),
        nnUNet_extTrainer=str(args.work / "trainers"),
        nnUNet_n_proc_DA="2",
        nnUNet_compile="false",
    )
    splits = generate_splits(cases, n_folds=5)
    write_json(cache / "splits_final.json", splits)
    run_command(
        "nnUNetv2_extract_fingerprint",
        "-d",
        DATASET_ID,
        "-np",
        "1",
        "--verify_dataset_integrity",
        env=env,
    )
    report = {
        "upstream_version": version("nnunetv2"),
        "torch_version": version("torch"),
        "fold": splits[0],
        "output_heads": 2,
        "plans": {},
    }
    for planner, name in (("ExperimentPlanner", "DrivePlain"), ("nnUNetPlannerResEncM", RESENC)):
        run_command(
            "nnUNetv2_plan_experiment",
            "-d",
            DATASET_ID,
            "-pl",
            planner,
            "-overwrite_plans_name",
            name,
            env=env,
        )
        plan = json.loads((cache / f"{name}.json").read_text(encoding="utf-8"))
        network = plan["configurations"]["2d"]
        report["plans"][name] = {
            key: network[key] for key in ("patch_size", "batch_size", "spacing", "architecture")
        }
    write_json(args.output, report)
    if args.plan_only:
        return

    run_command(
        "nnUNetv2_preprocess",
        "-d",
        DATASET_ID,
        "-plans_name",
        RESENC,
        "-c",
        "2d",
        "-np",
        "1",
        env=env,
    )
    trainer = args.work / "trainers" / "drive_capacity.py"
    trainer.parent.mkdir()
    epochs_file = args.work / "epochs.jsonl"
    trainer.write_text(
        "import json\n"
        "from time import perf_counter\n"
        "from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n"
        "class DRIVECapacityTrainer(nnUNetTrainer):\n"
        "    def __init__(self, plans, configuration, fold, dataset_json, device):\n"
        "        super().__init__(plans, configuration, fold, dataset_json, device)\n"
        "        self.num_epochs = 3\n"
        "        self.num_iterations_per_epoch = 8\n"
        "        self.num_val_iterations_per_epoch = 2\n"
        "    def on_epoch_start(self):\n"
        "        self._start_time = perf_counter()\n"
        "        super().on_epoch_start()\n"
        "    def on_epoch_end(self):\n"
        "        super().on_epoch_end()\n"
        f"        with open({str(epochs_file)!r}, 'a', encoding='utf-8') as stream:\n"
        "            row = {'elapsed_s': perf_counter() - self._start_time}\n"
        "            for key in ('train_losses', 'val_losses'):\n"
        "                row[key] = float(self.logger.get_value(key, step=-1))\n"
        "            stream.write(json.dumps(row) + '\\n')\n"
        "    def perform_actual_validation(self, save_probabilities=False):\n"
        "        pass  # This probe measures fit capacity, not validation quality.\n",
        encoding="utf-8",
    )
    memory = {}
    started = perf_counter()
    with _profile_fit(memory, sample_interval_seconds=0.02):
        child = subprocess.run(
            [
                "nnUNetv2_train",
                DATASET,
                "2d",
                "0",
                "-p",
                RESENC,
                "-tr",
                "DRIVECapacityTrainer",
                "-device",
                "cuda",
            ],
            env=env,
            check=False,
        )
    rows = (
        [json.loads(row) for row in epochs_file.read_text(encoding="utf-8").splitlines()]
        if epochs_file.exists()
        else []
    )
    report["fit"] = {
        "returncode": child.returncode,
        "wall_s": perf_counter() - started,
        "memory": memory,
        "epochs": rows,
        "median_warm_epoch_s": (
            median(row["elapsed_s"] for row in rows[1:]) if len(rows) > 1 else None
        ),
        "completed": child.returncode == 0
        and len(rows) == 3
        and all(np.isfinite(row[key]) for row in rows for key in ("train_losses", "val_losses")),
    }
    write_json(args.output, report)
    if not report["fit"]["completed"]:
        raise RuntimeError("The native upstream ResEnc M fit did not complete; inspect the report.")


def main() -> None:
    """Compare native upstream DRIVE planning without changing either planner's defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.work = args.work.resolve()
    run_reference(args)


if __name__ == "__main__":
    main()
