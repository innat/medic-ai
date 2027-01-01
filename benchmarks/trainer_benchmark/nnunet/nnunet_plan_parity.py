"""Compare planner decisions and optional preprocessing on a shared NIfTI manifest."""

import argparse
import math
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np

from benchmarks.trainer_benchmark.nnunet.nnunet_paired_brats import (
    _MODALITIES,
    _REGIONS,
    _find_cases,
    _read_json,
    _write_json,
)


def _write_brats_manifest(root: Path, count: int, path: Path) -> None:
    cases = _find_cases(root, count)
    _write_json(
        path,
        {
            "name": "BraTSPlannerParity",
            "task": {
                "task_type": "region_based",
                "channel_names": _MODALITIES,
                "class_names": {"background": 0, "core": 1, "edema": 2, "enhancing": 4},
                "regions": _REGIONS,
                "regions_class_order": [2, 1, 4],
            },
            "cases": [{"id": case_id, **case} for case_id, case in cases.items()],
        },
    )


def _upstream_dataset(manifest: dict, raw_dir: Path) -> dict:
    task = manifest["task"]
    labels = task["class_names"]
    remap = None
    if task["task_type"] == "region_based":
        # Preserve the manifest's region definitions while following the upstream
        # BraTS converter's raw-to-contiguous label convention.
        remap = {0: 0, 1: 2, 2: 1, 4: 3}
        if set(labels.values()) != set(remap):
            raise ValueError("This audit supports BraTS regions or categorical datasets.")
        labels = {"background": 0}
        labels.update(
            {name: [remap[label] for label in ids] for name, ids in task["regions"].items()}
        )

    source_paths = {}
    for case in manifest["cases"]:
        images = case["image"] if isinstance(case["image"], list) else [case["image"]]
        label_path = Path(case["label"]).resolve()
        if remap is not None:
            from nnunetv2.dataset_conversion.Dataset137_BraTS21 import (
                copy_BraTS_segmentation_and_convert_labels_to_nnUNet,
            )

            converted = raw_dir / f"{case['id']}_seg.nii.gz"
            copy_BraTS_segmentation_and_convert_labels_to_nnUNet(str(label_path), str(converted))
            label_path = converted
        source_paths[case["id"]] = {
            "images": [str(Path(path).resolve()) for path in images],
            "label": str(label_path),
        }
    file_ending = (
        ".nii.gz" if next(iter(source_paths.values()))["images"][0].endswith(".nii.gz") else ".nii"
    )
    dataset = {
        "dataset": source_paths,
        "channel_names": dict(enumerate(task["channel_names"])),
        "labels": labels,
        "numTraining": len(source_paths),
        "file_ending": file_ending,
    }
    if remap is not None:
        dataset["regions_class_order"] = [remap[label] for label in task["regions_class_order"]]
    return dataset


def _upstream_augmentation(patch: list[int], masks: list[bool], dataset: dict) -> dict:
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    context = SimpleNamespace(
        configuration_manager=SimpleNamespace(patch_size=patch),
        print_to_log_file=lambda *args: None,
    )
    rotation, dummy_2d, initial, mirrors = (
        nnUNetTrainer.configure_rotation_dummyDA_mirroring_and_inital_patch_size(context)
    )
    regions = [list(ids) for ids in dataset["labels"].values() if isinstance(ids, (list, tuple))]
    chain = nnUNetTrainer.get_training_transforms(
        patch, rotation, None, mirrors, dummy_2d, use_mask_for_norm=masks, regions=regions or None
    )
    stages = []
    for transform in chain.transforms:
        operation = getattr(transform, "transform", transform)
        stage = {"name": type(operation).__name__}
        for key in (
            "p_rotation",
            "p_scaling",
            "p_elastic_deform",
            "scaling",
            "p_per_channel",
            "synchronize_channels",
            "synchronize_axes",
            "ignore_axes",
            "p_invert_image",
            "p_retain_stats",
            "preserve_range",
        ):
            if hasattr(operation, key):
                stage[key] = getattr(operation, key)
        if hasattr(transform, "apply_probability"):
            stage["probability"] = transform.apply_probability
        stages.append(stage)
    return {
        "patch_size": patch,
        "initial_patch_size": initial.tolist(),
        "dummy_2d": bool(dummy_2d),
        "rotation_degrees": [math.degrees(value) for value in rotation],
        "mirror_axes": mirrors,
        "stages": stages,
    }


def _upstream_preprocess(plan: dict, dataset: dict, work_dir: Path, max_cases: int | None) -> dict:
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.preprocessing.resampling.default_resampling import determine_do_sep_z_and_axis
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    plans = PlansManager(plan)
    preprocessor = DefaultPreprocessor(verbose=False)
    report = {}
    for name, config in plan["configurations"].items():
        if "patch_size" not in config:  # Cascades reuse their full-resolution input cache.
            continue
        output_dir = work_dir / "comparison_arrays" / name
        output_dir.mkdir(parents=True, exist_ok=True)
        configuration = plans.get_configuration(name)
        cases = report[name] = {}
        for case_id, case in list(dataset["dataset"].items())[:max_cases]:
            image, label, props = preprocessor.run_case(
                case["images"], case["label"], plans, configuration, dataset
            )
            spacing = list(configuration.spacing)
            original = [props["spacing"][axis] for axis in plans.transpose_forward]
            if len(spacing) == 2:
                spacing = [original[0], *spacing]
            _, coarse_axis = determine_do_sep_z_and_axis(
                config["resampling_fn_data_kwargs"]["force_separate_z"], original, spacing
            )
            np.savez(output_dir / f"{case_id}.npz", image=np.moveaxis(image, 0, -1), label=label[0])
            cases[case_id] = {
                "original_spacing": props["spacing"],
                "target_spacing": spacing,
                "bbox": props["bbox_used_for_cropping"],
                "output_shape": list(image.shape[1:]),
                "coarse_axis": None if coarse_axis is None else int(coarse_axis),
            }
    return report


def _upstream(
    manifest: Path,
    work_dir: Path,
    matched_patch: list[int] | None,
    *,
    preprocess: bool,
    preprocess_cases: int | None,
) -> dict:
    paths = {
        "nnUNet_raw": work_dir / "raw",
        "nnUNet_preprocessed": work_dir / "preprocessed",
        "nnUNet_results": work_dir / "results",
    }
    os.environ.update({key: str(path) for key, path in paths.items()})
    from nnunetv2.experiment_planning.dataset_fingerprint.fingerprint_extractor import (
        DatasetFingerprintExtractor,
    )
    from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import (
        ExperimentPlanner,
    )

    name = "Dataset901_PlannerParity"
    raw_dir = paths["nnUNet_raw"] / name
    raw_dir.mkdir(parents=True, exist_ok=True)
    dataset = _upstream_dataset(_read_json(manifest), raw_dir)
    _write_json(raw_dir / "dataset.json", dataset)
    extractor = DatasetFingerprintExtractor(name, num_processes=1)
    # Use the same per-case ceiling as MedicAI, without changing the upstream draw policy.
    samples_per_case = 10_000
    extractor.num_foreground_voxels_for_intensitystats = samples_per_case * len(dataset["dataset"])
    fingerprint = extractor.run(overwrite_existing=True)
    plan = ExperimentPlanner(name).plan_experiment()
    configurations = {}
    for name, cfg in plan["configurations"].items():
        if "patch_size" not in cfg:
            configurations[name] = {
                "inherits_from": cfg["inherits_from"],
                "previous_stage": cfg["previous_stage"],
            }
            continue
        masks = cfg["use_mask_for_norm"]
        architecture = cfg["architecture"]["arch_kwargs"]
        configurations[name] = {
            **{
                key: cfg[key]
                for key in (
                    "spacing",
                    "patch_size",
                    "batch_size",
                    "use_mask_for_norm",
                    "normalization_schemes",
                )
            },
            "strides": architecture["strides"],
            "kernels": architecture["kernel_sizes"],
            "augmentation": _upstream_augmentation(cfg["patch_size"], masks, dataset),
        }
        if name == "3d_fullres" and matched_patch:
            configurations[name]["matched_augmentation"] = _upstream_augmentation(
                matched_patch, masks, dataset
            )
    return {
        "version": version("nnunetv2"),
        "cases": list(dataset["dataset"]),
        "raw_median_spacing_dhw": np.median(fingerprint["spacings"], axis=0).tolist(),
        "cropped_median_shape_dhw": np.median(fingerprint["shapes_after_crop"], axis=0).tolist(),
        "median_retained_fraction": fingerprint["median_relative_size_after_cropping"],
        "intensity_stats": {
            modality: fingerprint["foreground_intensity_properties_per_channel"][index]
            for index, modality in enumerate(dataset["channel_names"].values())
        },
        "intensity_samples_per_case": samples_per_case,
        "transpose_forward": plan["transpose_forward"],
        "configurations": configurations,
        "preprocessed_cases": (
            _upstream_preprocess(plan, dataset, work_dir, preprocess_cases) if preprocess else {}
        ),
    }


def _medicai(
    manifest_path: Path,
    work_dir: Path,
    matched_patch: list[int] | None,
    *,
    preprocess: bool,
    preprocess_cases: int | None,
    image_resampling: str | None,
) -> dict:
    from medicai.trainers.nnunet import DatasetManifest, nnUNetPipeline
    from medicai.trainers.nnunet.preprocessing import preprocess_dataset
    from medicai.trainers.nnunet.transforms.augmentation import (
        AugmentationConfig,
        AugmentationPipeline,
    )
    from medicai.trainers.nnunet.transforms.spatial.resampling import select_coarse_axis

    def augment(patch: list[int], spacing: list[float], mask_channels: tuple[int, ...]) -> dict:
        config = AugmentationConfig(intensity_augmentation=True)
        sampled = AugmentationPipeline(
            config,
            patch_size=patch,
            spacing=spacing,
            seed=1,
            jit_compile=False,
            normalization_mask_channels=mask_channels,
        )
        return {
            "patch_size": patch,
            "initial_patch_size": sampled.initial_patch_size,
            "dummy_2d": bool(sampled._low_resolution_ignored_axes()),
            "rotation_degrees": {
                axis: [math.degrees(value) for value in bounds]
                for axis, bounds in sampled.rotation_factor.items()
            },
            "mirror_axes": sampled.mirror_axes,
            "default_intensity_augmentation": AugmentationConfig().intensity_augmentation,
            "intensity_recipe": sampled.intensity_recipe["stages"],
            "probability_gates": {
                key: value for key, value in asdict(config).items() if key.startswith("prob_")
            },
            "scale_range": config.scale_range,
        }

    manifest = DatasetManifest.from_json(manifest_path)
    pipeline = nnUNetPipeline(work_dir, manifest_file=manifest_path)
    report = pipeline.analyze()
    report.raise_if_errors()
    fingerprint = report.fingerprint
    plan_kwargs = {} if image_resampling is None else {"image_resampling": image_resampling}
    plan = pipeline.plan(**plan_kwargs)
    masks = [fingerprint.use_mask_for_norm[modality] for modality in manifest.channel_names]
    mask_channels = tuple(index for index, enabled in enumerate(masks) if enabled)
    configurations = {}
    for name, cfg in plan.configurations.items():
        configurations[name] = {
            "spacing": cfg.target_spacing,
            "patch_size": cfg.patch_size,
            "batch_size": cfg.batch_size,
            "strides": cfg.pool_op_kernel_sizes,
            "kernels": cfg.conv_kernel_sizes,
            "use_mask_for_norm": masks,
            "normalization_schemes": plan.normalization_schemes,
            "augmentation": augment(cfg.patch_size, cfg.target_spacing, mask_channels),
        }
        if name == "3d_fullres" and matched_patch:
            configurations[name]["matched_augmentation"] = augment(
                matched_patch, cfg.target_spacing, mask_channels
            )
    fractions = [
        np.prod(size) / np.prod(nib.load(item.images[0]).shape[:3])
        for item, size in zip(manifest.items, fingerprint.sizes, strict=True)
    ]
    preprocessed_cases = {}
    if preprocess:
        if preprocess_cases is None:
            configs = pipeline.preprocess(num_workers=1)["configurations"]
        else:
            # Keep the full planning fingerprint while bounding the audit's cached volumes.
            configs = {
                name: preprocess_dataset(
                    manifest_file=manifest_path,
                    fingerprint=fingerprint,
                    plan=plan,
                    output_dir=pipeline.preprocessed_dir,
                    configuration=name,
                    max_cases=preprocess_cases,
                    num_workers=1,
                )
                for name in plan.configurations
                if name != "3d_cascade_fullres"
            }
        for name, cfg_report in configs.items():
            cases = preprocessed_cases[name] = {}
            properties_dir = Path(cfg_report["output_dir"]) / plan.preprocessed_properties_dirname
            for item in manifest.items[:preprocess_cases]:
                props = _read_json(properties_dir / f"{item.case_id}.json")
                original = [props["original_spacing"][axis] for axis in plan.transpose_forward]
                target = props["target_spacing"]
                coarse_axis = None
                if plan.uses_separate_coarse_axis(name):
                    coarse_axis = select_coarse_axis(original, target)
                elif (
                    name == "2d" and len(original) == 3 and plan.image_resampling == "cubic_spline"
                ):
                    coarse_axis = 0
                cases[item.case_id] = {
                    "original_spacing": props["original_spacing"],
                    "target_spacing": target,
                    "bbox": props["bbox"],
                    "output_shape": props["shape_after_resampling"],
                    "coarse_axis": coarse_axis,
                }
    return {
        "cases": [item.case_id for item in manifest.items],
        "raw_median_spacing_dhw": fingerprint.median_spacing,
        "cropped_median_shape_dhw": np.median(fingerprint.sizes, axis=0).tolist(),
        "median_retained_fraction": float(np.median(fractions)),
        "intensity_stats": fingerprint.intensity_stats,
        "intensity_samples_per_case": 10_000,
        "transpose_forward": plan.transpose_forward,
        "configurations": configurations,
        "image_resampling": plan.image_resampling,
        "normalization_version": plan.normalization_version,
        "preprocessed_cases": preprocessed_cases,
    }


def main() -> None:
    """Write one framework's report in its own dependency environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=("upstream", "medicai"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--brats-root", type=Path, help="Build a manifest for a BraTS2020 subset.")
    parser.add_argument(
        "--cases", type=int, default=10, help="BraTS cases to plan, starting at 001."
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--matched-patch", nargs=3, type=int)
    parser.add_argument("--preprocess", action="store_true", help="Save case arrays and geometry.")
    parser.add_argument(
        "--preprocess-cases", type=int, help="Preprocess only the first N cases in the manifest."
    )
    parser.add_argument("--image-resampling", choices=("linear", "cubic_spline"))
    args = parser.parse_args()
    work_dir = args.work_dir.resolve() / args.framework
    if args.matched_patch and min(args.matched_patch) < 1:
        parser.error("--matched-patch must contain positive sizes.")
    if args.cases < 1:
        parser.error("--cases must be positive.")
    if args.preprocess_cases is not None and (args.preprocess_cases < 1 or not args.preprocess):
        parser.error("--preprocess-cases requires --preprocess and a positive case count.")
    if args.framework == "upstream" and args.image_resampling:
        parser.error("--image-resampling is only available in MedicAI mode.")
    if work_dir.exists() and any(work_dir.iterdir()):
        parser.error(f"Use an empty audit directory for this framework: {work_dir}.")
    manifest = args.manifest
    if args.brats_root is not None:
        manifest = work_dir / "manifest.json"
        _write_brats_manifest(args.brats_root.resolve(), args.cases, manifest)
    if args.framework == "upstream":
        report = _upstream(
            manifest.resolve(),
            work_dir,
            args.matched_patch,
            preprocess=args.preprocess,
            preprocess_cases=args.preprocess_cases,
        )
    else:
        report = _medicai(
            manifest.resolve(),
            work_dir,
            args.matched_patch,
            preprocess=args.preprocess,
            preprocess_cases=args.preprocess_cases,
            image_resampling=args.image_resampling,
        )
    output = work_dir / "parity_report.json"
    _write_json(output, report)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
