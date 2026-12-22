"""Check that two BraTS recipe smoke fits used matched controls and targets."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

_MATCHED_FIELDS = (
    "network_config",
    "compile_config",
    "train_cases",
    "validation_cases",
    "initial_weights_sha256",
    "training_batches",
    "validation_batches",
    "optimizer_updates",
    "mask_modalities",
    "precision",
)
_CACHE = Path("preprocessed") / "3d_fullres"


def compare_recipes(
    baseline_work: Path, candidate_work: Path, baseline_report: Path, candidate_report: Path
) -> dict[str, Any]:
    """Compare separate linear/spatial and cubic/intensity smoke artifacts.

    Both arms must use the pipeline recipes on the same fold, model, and
    resampled grid. The cached images must differ, but labels and masks must
    match exactly. This is a workflow check, not a model-quality comparison.

    Args:
        baseline_work: Work directory with linear 3D full-resolution caches.
        candidate_work: Work directory with cubic 3D full-resolution caches.
        baseline_report: JSON report for the linear and spatial-only fit.
        candidate_report: JSON report for the cubic and intensity fit.

    Returns:
        Matched case IDs and the original fit reports for both arms.

    Raises:
        ValueError: If the reports, recipes, cache membership, or arrays fail
            the matched comparison.
    """
    baseline = json.loads(baseline_report.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_report.read_text(encoding="utf-8"))
    for key in _MATCHED_FIELDS:
        if key not in baseline or key not in candidate or baseline[key] != candidate[key]:
            raise ValueError(f"Fit reports do not match for {key}.")

    if not (
        baseline.get("pipeline_recipe") is True
        and baseline.get("image_resampling") == "linear"
        and baseline.get("recipe") == "spatial"
        and baseline.get("augmentation") is None
    ):
        raise ValueError("The baseline must use the pipeline's linear/spatial-only recipe.")
    if not (
        candidate.get("pipeline_recipe") is True
        and candidate.get("image_resampling") == "cubic_spline"
        and candidate.get("recipe") == "intensity"
        and (candidate.get("augmentation") or {}).get("stages")
    ):
        raise ValueError("The candidate must use the pipeline's cubic/intensity recipe.")

    baseline_files = {path.stem: path for path in (baseline_work / _CACHE).glob("*.npz")}
    candidate_files = {path.stem: path for path in (candidate_work / _CACHE).glob("*.npz")}
    case_ids = set(baseline["train_cases"]) | set(baseline["validation_cases"])
    if not case_ids or baseline_files.keys() != case_ids or candidate_files.keys() != case_ids:
        raise ValueError("Both caches must contain exactly the cases in the fit reports.")

    for case_id in sorted(case_ids):
        with (
            np.load(baseline_files[case_id], allow_pickle=False) as linear,
            np.load(candidate_files[case_id], allow_pickle=False) as cubic,
        ):
            for key in ("label", "normalization_mask"):
                if key not in linear or key not in cubic:
                    raise ValueError(f"Case {case_id} lacks cached {key} in one arm.")
                left, right = linear[key], cubic[key]
                if left.dtype != right.dtype or not np.array_equal(left, right):
                    raise ValueError(f"Case {case_id} has different cached {key} across recipes.")
            left, right = linear["image"], cubic["image"]
            if (
                left.shape != right.shape
                or not np.isfinite(left).all()
                or not np.isfinite(right).all()
            ):
                raise ValueError(f"Case {case_id} has incompatible cached image arrays.")
            if np.array_equal(left, right):
                raise ValueError(f"Case {case_id} has unchanged cached image values.")

    return {
        "matched_cases": sorted(case_ids),
        "identical_cached_labels_and_masks": True,
        "arms": {"baseline": baseline, "candidate": candidate},
    }


def main() -> None:
    """Run the artifact comparison in a fresh Python process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-work", type=Path, required=True)
    parser.add_argument("--candidate-work", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_recipes(
        args.baseline_work, args.candidate_work, args.baseline_report, args.candidate_report
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
