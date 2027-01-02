"""Compare one- and two-T4 DRIVE runs at the first measured Dice threshold."""

import argparse
import json
from pathlib import Path

THRESHOLDS = (0.70, 0.72, 0.73, 0.74)
MATCHED_FIT_FIELDS = (
    "batch_size",
    "steps_per_epoch",
    "fit_kwargs",
    "fold_train_cases",
    "intensity_augmentation",
    "ensemble_contract",
    "training_data",
    "validation_sources",
)


def points(report: dict) -> list[dict]:
    """Combine the source-space scores with measured fit and warm epoch times."""
    epochs = report["epochs"]
    curve = report["held_out_curve"]
    seen = [row["epoch"] for row in curve]
    times = [row["fit_seconds"] for row in curve]
    if not seen or seen != sorted(set(seen)) or not 1 <= seen[0] <= seen[-1] <= len(epochs):
        raise ValueError("Expected ordered, distinct scored epochs within the fit.")
    if times[0] <= 0 or any(after <= before for before, after in zip(times, times[1:])):
        raise ValueError("Expected strictly increasing positive fit times.")
    return [
        {
            "epoch": row["epoch"],
            "dice": row["foreground_mean"]["Dice"],
            "updates": row["updates"],
            "fit_seconds": row["fit_seconds"],
            "warm_epoch_seconds": sum(
                item["elapsed_s"] for item in epochs[report["warmup_epochs"] : row["epoch"]]
            ),
        }
        for row in curve
    ]


def compare_time_to_dice(single: dict, pair: dict, targets: tuple = THRESHOLDS) -> dict:
    """Compare matched snapshots without interpolating or extrapolating Dice."""
    configs = single["fit_configuration"], pair["fit_configuration"]
    if (
        (single["arm"], pair["arm"]) != ("single", "global")
        or (len(single["devices"]), len(pair["devices"])) != (1, 2)
        or any(report["result"] != "complete" for report in (single, pair))
        or any(config["batch_size"] != 12 for config in configs)
        or any(configs[0][key] != configs[1][key] for key in MATCHED_FIT_FIELDS)
        or any(
            single[key] != pair[key] for key in ("keras", "resume", "warmup_epochs", "cache_sha256")
        )
        or single.get("fold", 0) != pair.get("fold", 0)
        or len(single["epochs"]) != len(pair["epochs"])
        or [row["batches"] for row in single["epochs"]]
        != [row["batches"] for row in pair["epochs"]]
    ):
        raise ValueError("Expected a matched one- and two-device global-batch-12 pair.")
    one, two = points(single), points(pair)
    held_out = sorted(configs[0]["fold_validation_cases"])
    if (
        not held_out
        or held_out != sorted(configs[1]["fold_validation_cases"])
        or [row["epoch"] for row in one] != [row["epoch"] for row in two]
        or any(
            sorted(row["case_ids"]) != held_out
            for report in (single, pair)
            for row in report["held_out_curve"]
        )
    ):
        raise ValueError("Expected the same held-out cases and scored epochs in both arms.")

    comparisons = []
    for target in targets:
        first = [
            next((row for row in curve if row["dice"] is not None and row["dice"] >= target), None)
            for curve in (one, two)
        ]
        row = {"target_dice": target, "one_device": first[0], "two_devices": first[1]}
        if first[0] is not None and first[1] is not None:
            saved = first[0]["fit_seconds"] - first[1]["fit_seconds"]
            row.update(fit_seconds_saved=saved, fit_fraction_saved=saved / first[0]["fit_seconds"])
        comparisons.append(row)
    return {
        "fold": single.get("fold", 0),
        "case_ids": held_out,
        "checkpoints": {"one_device": one, "two_devices": two},
        "targets": comparisons,
    }


def main() -> None:
    """Summarize a pair of existing distributed DRIVE benchmark reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("single", type=Path)
    parser.add_argument("pair", type=Path)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in (args.single, args.pair)]
    print(json.dumps(compare_time_to_dice(*reports), indent=2))


if __name__ == "__main__":
    main()
