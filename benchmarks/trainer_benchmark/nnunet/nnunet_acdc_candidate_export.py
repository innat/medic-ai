"""Verify the production export grid against upstream and the prior grid."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_logit_precision import read_case
from benchmarks.trainer_benchmark.nnunet.nnunet_export_parity import compare_export
from benchmarks.trainer_benchmark.nnunet.nnunet_paired_acdc import write_json


def run(archive_path: Path, scratch: Path, output: Path, atol: float) -> None:
    """Compare production and the prior export on the same held-out fold."""
    import keras

    from medicai.trainers.nnunet.inference import predictor
    from medicai.trainers.nnunet.transforms.spatial.resampling import resize_spatial

    scratch.mkdir(parents=True, exist_ok=True)

    report = {"atol": atol, "backend": keras.config.backend(), "cases": {}}
    try:
        with ZipFile(archive_path) as archive, keras.device("cpu"):
            plans = json.loads(archive.read("plans.json"))
            dataset = json.loads(archive.read("dataset.json"))
            protocol = json.loads(archive.read("run.json"))
            configuration = protocol["configuration"]
            records = protocol["records"]
            if not records or set(records) != set(protocol["split"]["val"]):
                raise ValueError("The archive does not contain the complete held-out fold.")
            for case, record in sorted(records.items()):
                reference_bytes = archive.read(record["reference"])
                if (
                    sha256(reference_bytes).hexdigest() != record["reference_sha256"]
                    or sha256(archive.read(f"{case}.npz")).hexdigest() != record["logits_sha256"]
                ):
                    raise ValueError(
                        f"Archived case bytes do not match the recorded hashes: {case}."
                    )
                logits, properties = read_case(archive, case)
                with TemporaryDirectory(dir=scratch) as work:
                    root = Path(work)
                    reference = root / "reference.nii.gz"
                    reference.write_bytes(reference_bytes)
                    args = (logits, properties, reference, plans, dataset, configuration)
                    production = compare_export(*args, root / "production", probability_atol=atol)
                    with patch.object(predictor, "resize_export_scores", resize_spatial):
                        legacy = compare_export(*args, root / "legacy", probability_atol=atol)
                report["cases"][case] = {
                    "planned_shape": list(logits.shape[1:]),
                    "pre_resampling_shape": properties[
                        "shape_after_cropping_and_before_resampling"
                    ],
                    "spacing_dhw": properties["spacing"],
                    "production": production,
                    "legacy": legacy,
                }
                write_json(output, report)
        report["legacy_passed"] = all(row["legacy"]["matches"] for row in report["cases"].values())
        report["production_passed"] = all(
            row["production"]["matches"] for row in report["cases"].values()
        )
        if not report["production_passed"]:
            raise RuntimeError("Production export differs from upstream; see the saved report.")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(output, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()
    run(args.archive, args.scratch, args.output, args.atol)


if __name__ == "__main__":
    main()
