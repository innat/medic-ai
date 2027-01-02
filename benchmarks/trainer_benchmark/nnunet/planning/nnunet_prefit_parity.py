"""Compare native upstream and MedicAI fingerprints, plans, and sampled caches."""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.trainer_benchmark.nnunet.common.nnunet_parity_inputs import (
    ACDC_FRAME_INCREMENT,
    COHORTS,
    stage_cohort,
)
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_prefit_replay import (
    LabelReplayConfiguration,
    label_disagreements,
    replay_ct_images,
    replay_labels,
)


def write_report(path: Path, report: dict) -> None:
    """Save a checkpoint after each completed stage, including partial runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def project_native_axes(values: list, native_2d: bool) -> list:
    """Remove upstream's artificial singleton depth in a native 2D comparison."""
    return [int(axis) - 1 for axis in values if axis != 0] if native_2d else list(values)


def fingerprint_rows(
    med, up: dict, case_ids: list[str], upstream_ids: list[str], native_2d: bool
) -> dict:
    """Align per-case fingerprint rows by case ID before comparing geometry."""
    indices = {key: index for index, key in enumerate(upstream_ids)}
    if len(case_ids) != len(upstream_ids) or set(case_ids) != indices.keys():
        raise ValueError("The two fingerprint cohorts differ.")
    compare = {}
    for i, key in enumerate(case_ids):
        j = indices[key]
        size = up["shapes_after_crop"][j][int(native_2d) :]
        spacing = up["spacings"][j][int(native_2d) :]
        compare[key] = {
            "medicai_spacing": med.spacings[i],
            "upstream_spacing": spacing,
            "medicai_crop_shape": med.sizes[i],
            "upstream_crop_shape": size,
            "spacing_match": bool(np.allclose(med.spacings[i], spacing, rtol=0, atol=1e-6)),
            "crop_shape_match": list(med.sizes[i]) == list(size),
        }
    return compare


def plan_comparison(med, up: dict, native_2d: bool, norm_masks: dict) -> dict:
    """Compare comparable topology fields without requiring identical file schemas."""
    md_axes = list(med.transpose_forward or range(2 if native_2d else 3))
    up_axes = project_native_axes(up["transpose_forward"], native_2d)
    rows = {}
    for name in sorted(med.configurations.keys() | up["configurations"].keys()):
        other = up["configurations"].get(name)
        if name not in med.configurations or not other:
            rows[name] = {
                "available": {"medicai": name in med.configurations, "upstream": bool(other)}
            }
            continue
        if "patch_size" not in other:
            rows[name] = {
                "upstream_inherits": other.get("inherits_from"),
                "upstream_previous_stage": other.get("previous_stage"),
            }
            continue
        cfg = med.configurations[name]
        arch = other["architecture"]["arch_kwargs"]
        fields = {
            "spacing": (list(cfg.target_spacing), other["spacing"]),
            "patch": (list(cfg.patch_size), other["patch_size"]),
            "batch": (cfg.batch_size, other["batch_size"]),
            "strides": (
                [[1] * len(cfg.patch_size), *map(list, cfg.pool_op_kernel_sizes)],
                arch["strides"],
            ),
            "kernels": (list(map(list, cfg.conv_kernel_sizes)), arch["kernel_sizes"]),
            "norm_mask": (list(norm_masks.values()), other["use_mask_for_norm"]),
        }
        rows[name] = {
            key: {
                "medicai": left,
                "upstream": right,
                "match": (
                    bool(np.allclose(left, right, rtol=0, atol=1e-6))
                    if key == "spacing"
                    else bool(np.array_equal(left, right))
                ),
            }
            for key, (left, right) in fields.items()
        }
        aliases = {
            "CTNormalization": "ct",
            "ZScoreNormalization": "z_score",
            "NoNormalization": "none",
        }
        upstream_norm = other["normalization_schemes"]
        rows[name]["normalization"] = {
            "medicai": med.normalization_schemes,
            "upstream": upstream_norm,
            "match": list(med.normalization_schemes) == [aliases.get(s, s) for s in upstream_norm],
        }
    return {
        "axes": {"medicai": md_axes, "upstream": up_axes, "match": md_axes == up_axes},
        "configurations": rows,
    }


def first_difference(report: dict) -> str | None:
    """Find the earliest observed difference, excluding independently sampled statistics."""
    if report.get("fingerprint", {}).get("geometry_match") is False:
        return "fingerprint.geometry"
    plan = report.get("plan")
    if plan:
        if not plan["axes"]["match"]:
            return "plan.axes"
        for name, config in plan["configurations"].items():
            if "available" in config:
                return f"plan.{name}.availability"
            for field, values in config.items():
                if isinstance(values, dict) and values.get("match") is False:
                    return f"plan.{name}.{field}"
    for name, cases in report.get("cache", {}).items():
        for key, row in cases.items():
            for field in ("same_grid", "labels_exact_after_padding_cleanup", "image_match_at_1e-5"):
                if row.get(field) is False:
                    return f"cache.{name}.{key}.{field}"
    return None


def compare_arrays(
    image: np.ndarray, labels: np.ndarray, ref: np.ndarray, ref_labels: np.ndarray
) -> dict:
    """Compare cache tensors without equating source ignore IDs to padding."""
    if image.shape != ref.shape or labels.shape != ref_labels.shape:
        raise ValueError("Cannot compare different cache shapes.")
    image_delta = np.abs(image.astype(np.float32, copy=False) - ref)
    if not np.isfinite(image_delta).all():
        raise ValueError("Cache image values are nonfinite.")
    # Upstream retains synthetic -1 after cropping; the two paths can store it differently.
    return {
        "image_mae": float(np.mean(image_delta, dtype=np.float64)),
        "image_max_abs": float(image_delta.max()),
        "image_match_at_1e-5": bool(np.all(image_delta <= 1e-5)),
        "labels_exact": bool(np.array_equal(labels, ref_labels)),
        "labels_exact_after_padding_cleanup": bool(
            np.array_equal(
                np.where(labels == -1, 0, labels), np.where(ref_labels == -1, 0, ref_labels)
            )
        ),
    }


def cache_counts(label: np.ndarray) -> dict[str, int]:
    """Count actual label IDs, including background, padding and ignore IDs."""
    values, counts = np.unique(label, return_counts=True)
    return dict(zip(map(str, values), map(int, counts)))


def cache_cases(
    pipeline,
    fprint,
    plan,
    up_plan: dict,
    dataset: dict,
    count: int,
    native_2d: bool,
    *,
    isolate_preprocessing: bool = False,
):
    """Yield cache comparisons one at a time so a later case cannot hide earlier results."""
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    from medicai.trainers.nnunet.preprocessing import preprocess_dataset

    manager = PlansManager(up_plan)
    preproc = DefaultPreprocessor(verbose=False)
    up_axes = project_native_axes(up_plan["transpose_forward"], native_2d)
    names = ("2d",) if native_2d else ("3d_fullres", "2d", "3d_lowres")
    for name in names:
        if name not in plan.configurations or name not in up_plan["configurations"]:
            continue
        med_cache = preprocess_dataset(
            fprint,
            plan,
            pipeline.preprocessed_dir,
            configuration=name,
            max_cases=count,
            manifest_file=pipeline.manifest_file,
            num_workers=1,
        )
        base = Path(med_cache["output_dir"])
        config = manager.get_configuration(name)
        for key, case in list(dataset["dataset"].items())[:count]:
            props = json.loads(
                (base / plan.preprocessed_properties_dirname / f"{key}.json").read_text()
            )
            with np.load(base / f"{key}.npz", allow_pickle=False) as archive:
                image, label = archive["image"], archive["label"]
            capture = LabelReplayConfiguration(config) if isolate_preprocessing else None
            ref_image, ref_label, ref_props = preproc.run_case(
                case["images"], case["label"], manager, capture or config, dataset
            )
            ref_image, ref_label = np.moveaxis(ref_image, 0, -1), ref_label[0]
            box = ref_props["bbox_used_for_cropping"]
            spacing = list(config.spacing)
            if native_2d:
                ref_image, ref_label, box = ref_image[0], ref_label[0], box[1:]
            elif len(spacing) == 2:
                spacing = [ref_props["spacing"][up_axes[0]], *spacing]
            med_axes = props["transpose_forward"]
            checks = {
                "axes": med_axes == up_axes,
                "bbox": [props["bbox"][axis] for axis in med_axes] == [list(row) for row in box],
                "shape": image.shape == ref_image.shape and label.shape == ref_label.shape,
                "spacing": bool(np.allclose(props["target_spacing"], spacing, rtol=0, atol=1e-6)),
            }
            report = {
                "grid_checks": checks,
                "same_grid": all(checks.values()),
                "cache_shapes": {"medicai": list(image.shape), "upstream": list(ref_image.shape)},
                "cache_label_counts": {
                    "medicai": cache_counts(label),
                    "upstream": cache_counts(ref_label),
                },
            }
            if report["same_grid"]:
                report.update(compare_arrays(image, label, ref_image, ref_label))
                if not report["labels_exact_after_padding_cleanup"] and capture is None:
                    report["label_disagreements"] = label_disagreements(label, ref_label)
                if capture is not None:
                    class_ids = tuple(
                        sorted(
                            {
                                i
                                for value in dataset["labels"].values()
                                for i in (value if isinstance(value, (list, tuple)) else [value])
                            }
                        )
                    )
                    report["label_replay"] = replay_labels(
                        capture, label, ref_label, plan, name, class_ids
                    )
                    if fprint.modalities == ["CT"]:
                        report["shared_ct_statistics"] = replay_ct_images(
                            manager.image_reader_writer_class(),
                            case,
                            box,
                            up_axes,
                            ref_image,
                            plan,
                            name,
                            capture.inputs[-2:],
                            manager.foreground_intensity_properties_per_channel["0"],
                        )
                    # A full crop may otherwise stay alive while the next case is resampled.
                    del capture
            yield name, key, report


def audit(
    name: str,
    root: Path,
    work: Path,
    output: Path,
    cases: int,
    cached_cases: int,
    *,
    isolate_preprocessing: bool = False,
) -> None:
    """Run both libraries on one cohort and save the first error, if any."""
    import keras

    from medicai.trainers.nnunet import nnUNetPipeline

    started = perf_counter()
    report = {
        "dataset": name,
        "versions": {
            pkg: version(pkg)
            for pkg in (
                "nnunetv2",
                "keras",
                "batchgenerators",
                "batchgeneratorsv2",
                "scikit-image",
                "dynamic-network-architectures",
            )
        },
        "keras_backend": keras.config.backend(),
        "complete": False,
        "stage": "staging",
    }
    try:
        manifest, dataset, report["provenance"] = stage_cohort(name, root, work / "inputs", cases)
        pipeline = nnUNetPipeline(work / "medicai")
        manifest.to_json(pipeline.manifest_file)
        native_2d = manifest.spatial_dims == 2
        ids = [key.id for key in manifest.cases]
        report.update(case_ids=ids, cache_case_ids=ids[:cached_cases], stage="fingerprint")
        write_report(output, report)

        # Create each audit in a fresh subprocess; upstream binds these paths on import.
        upstream = work / "upstream"
        os.environ.update(
            nnUNet_raw=str(upstream / "raw"),
            nnUNet_preprocessed=str(upstream / "preprocessed"),
            nnUNet_results=str(upstream / "results"),
        )
        from nnunetv2.experiment_planning.dataset_fingerprint.fingerprint_extractor import (
            DatasetFingerprintExtractor,
        )
        from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import (
            ExperimentPlanner,
        )

        dataset_name = "Dataset901_PrefitParity"
        raw = upstream / "raw" / dataset_name
        raw.mkdir(parents=True)
        write_report(raw / "dataset.json", dataset)
        analysis = pipeline.analyze()
        analysis.raise_if_errors()
        med = analysis.fingerprint
        extractor = DatasetFingerprintExtractor(dataset_name, num_processes=1)
        extractor.num_foreground_voxels_for_intensitystats = 10_000 * len(ids)
        up = extractor.run(overwrite_existing=True)
        geometry = fingerprint_rows(med, up, ids, list(extractor.dataset), native_2d)
        report["fingerprint"] = {
            "geometry": geometry,
            "geometry_match": all(
                row["spacing_match"] and row["crop_shape_match"] for row in geometry.values()
            ),
            "medicai_intensities": med.intensity_stats,
            "upstream_intensities": dict(
                zip(
                    manifest.channel_names,
                    up["foreground_intensity_properties_per_channel"].values(),
                    strict=True,
                )
            ),
        }
        report["stage"] = "plan"
        write_report(output, report)
        med_plan = pipeline.plan()
        up_plan = ExperimentPlanner(dataset_name, gpu_memory_target_in_gb=8).plan_experiment()
        report["plan"] = plan_comparison(med_plan, up_plan, native_2d, med.use_mask_for_norm)
        report["stage"] = "preprocess"
        report["cache"] = {}
        write_report(output, report)
        if cached_cases:
            for config, key, row in cache_cases(
                pipeline,
                med,
                med_plan,
                up_plan,
                dataset,
                cached_cases,
                native_2d,
                isolate_preprocessing=isolate_preprocessing,
            ):
                report["cache"].setdefault(config, {})[key] = row
                write_report(output, report)
            if not report["cache"]:
                raise ValueError("No common configurations were available to compare cached cases.")
        report.update(complete=True, stage="complete")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["seconds"] = perf_counter() - started
        report["first_difference"] = first_difference(report)
        write_report(output, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=COHORTS)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, required=True)
    parser.add_argument("--cached-cases", type=int, default=2)
    parser.add_argument(
        "--isolate-preprocessing",
        action="store_true",
        help="Replay shared cropped labels and CT statistics for volume datasets.",
    )
    args = parser.parse_args()
    if args.cases < 2 or not 0 <= args.cached_cases <= args.cases:
        parser.error("Use at least two cases and a cache count between zero and the case count.")
    if args.isolate_preprocessing and args.dataset not in ("acdc", "spleen", "btcv", "vesuvius"):
        parser.error("Use --isolate-preprocessing on ACDC, Spleen, BTCV, or Vesuvius.")
    if args.dataset == "acdc" and (
        args.cases < 2 * ACDC_FRAME_INCREMENT or args.cases % ACDC_FRAME_INCREMENT
    ):
        parser.error(
            f"ACDC requires at least {2 * ACDC_FRAME_INCREMENT} frames in multiples of "
            f"{ACDC_FRAME_INCREMENT} to keep ED/ES together and diagnostic groups balanced."
        )
    audit(
        args.dataset,
        args.root.resolve(),
        args.work.resolve(),
        args.output.resolve(),
        args.cases,
        args.cached_cases,
        isolate_preprocessing=args.isolate_preprocessing,
    )


if __name__ == "__main__":
    main()
