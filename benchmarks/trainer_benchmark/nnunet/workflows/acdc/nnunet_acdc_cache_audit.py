"""Compare native ACDC cache geometry and voxel values before patch sampling."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_long_fold import (
    CONFIGURATION,
    read_fixture,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    DATASET,
    LABELS,
    write_json,
)


def compare_case(
    medicai: tuple[np.ndarray, np.ndarray, dict], upstream: tuple[np.ndarray, np.ndarray, dict]
) -> dict:
    """Only compare corresponding voxels after confirming both planned grids match."""
    image, label, geometry = medicai
    ref_image, ref_label, ref_geometry = upstream
    checks = {
        name: geometry[name] == ref_geometry[name]
        for name in ("shape", "bbox", "source_shape", "axes")
    }
    checks["spacing"] = bool(
        np.allclose(geometry["spacing"], ref_geometry["spacing"], atol=1e-6, rtol=1e-6)
    )
    result = {
        "same_grid": all(checks.values()),
        "grid_checks": checks,
        "medicai_geometry": geometry,
        "upstream_geometry": ref_geometry,
        "foreground_voxels": {
            name: {
                "medicai": int((label == value).sum()),
                "upstream": int((ref_label == value).sum()),
            }
            for name, value in LABELS.items()
            if value
        },
        "outside_label_voxels": {
            "medicai": int((label < 0).sum()),
            "upstream": int((ref_label < 0).sum()),
        },
    }
    if not result["same_grid"]:
        return result
    if (
        image.shape != ref_image.shape
        or label.shape != ref_label.shape
        or image.shape[:-1] != label.shape
    ):
        raise ValueError("Cache shapes do not match their recorded channel-last grid.")
    difference = np.abs(image.astype(np.float64) - ref_image)
    if not np.isfinite(difference).all():
        raise ValueError("A preprocessed image contains nonfinite intensities.")
    support = (label > 0) | (ref_label > 0)
    result.update(
        image_mae=float(difference.mean()),
        foreground_image_mae=float(difference[support].mean()) if support.any() else None,
        image_abs_error_p99=float(np.percentile(difference, 99)),
        categorical_agreement=float((np.maximum(label, 0) == np.maximum(ref_label, 0)).mean()),
        label_dice={},
    )
    for name, value in LABELS.items():
        if value:
            left, right = label == value, ref_label == value
            size = int(left.sum() + right.sum())
            result["label_dice"][name] = float(2 * (left & right).sum() / size) if size else None
    return result


def audit(fixture: Path, work: Path) -> dict:
    """Read both verified caches and report per-case preprocessing parity."""
    from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

    cases, splits = read_fixture(fixture)
    medicai = work / "medicai" / "preprocessed" / CONFIGURATION
    upstream = work / "upstream" / "cache" / DATASET
    plan = json.loads((upstream / "nnUNetPlans.json").read_text(encoding="utf-8"))
    network = plan["configurations"][CONFIGURATION]
    cache = upstream / network["data_identifier"]
    native = infer_dataset_class(str(cache))(str(cache), identifiers=list(cases))
    expected = set(splits[0]["train"])
    report = {"cases": {}, "num_train": len(expected), "num_val": len(splits[0]["val"])}
    for case_id in cases:
        props = json.loads((medicai / "properties" / f"{case_id}.json").read_text(encoding="utf-8"))
        with np.load(medicai / f"{case_id}.npz", allow_pickle=False) as archive:
            image, label = archive["image"], archive["label"]
        if label.ndim == image.ndim:
            label = label[..., 0]
        native_case = native.load_case(case_id)
        native_props = (
            native.get_properties(case_id) if hasattr(native, "get_properties") else native_case[-1]
        )
        ref_image = np.moveaxis(np.asarray(native_case[0][:]), 0, -1)
        ref_label = np.asarray(native_case[1][0])
        axes = props["transpose_forward"]
        # MedicAI stores the crop in reader order, while upstream stores it in plan order.
        geometry = dict(
            shape=list(image.shape[:-1]),
            bbox=[props["bbox"][axis] for axis in axes],
            source_shape=[props["original_shape"][axis] for axis in axes],
            axes=axes,
            spacing=props["target_spacing"],
        )
        ref_geometry = dict(
            shape=list(ref_image.shape[:-1]),
            bbox=np.asarray(native_props["bbox_used_for_cropping"]).tolist(),
            source_shape=list(native_props["shape_before_cropping"]),
            axes=plan["transpose_forward"],
            spacing=network["spacing"],
        )
        report["cases"][case_id] = {
            "split": "train" if case_id in expected else "validation",
            **compare_case((image, label, geometry), (ref_image, ref_label, ref_geometry)),
        }
    matched = [case for case in report["cases"].values() if case["same_grid"]]
    report["matched_grids"] = len(matched)
    report["median_image_mae"] = (
        float(np.median([row["image_mae"] for row in matched])) if matched else None
    )
    report["mean_label_dice"] = {}
    for name, value in LABELS.items():
        if value:
            scores = [
                row["label_dice"][name] for row in matched if row["label_dice"][name] is not None
            ]
            report["mean_label_dice"][name] = float(np.mean(scores)) if scores else None
    return report


def main() -> None:
    """Score caches prepared by the two native capture subprocesses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.fixture, args.work))


if __name__ == "__main__":
    main()
