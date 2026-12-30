"""Compare planner decisions at synthetic activation-budget and cascade boundaries."""

import argparse
import io
import json
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

DATASET = "Dataset995_PlannerBoundary"
LABELS = {"background": 0, "organ": 1, "lesion": 2}
N_CASES = 40
BUDGET_TICKS_PER_GIB = 8


@dataclass(frozen=True)
class Scenario:
    """Homogeneous 3D MRI cohort in DHW order; no images are required."""

    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    budget_gib: float = 8


PROFILES = {
    "isotropic": (Scenario((192, 256, 256), (1.0, 1.0, 1.0)), (48, 96, 128, 160, 192, 256, 384)),
    "thick_slice": (
        Scenario((56, 320, 320), (5.0, 0.8, 0.8)),
        (12, 20, 28, 40, 56, 80, 112, 160),
    ),
}


def save_json(path: Path, data: dict) -> None:
    """Write portable reports containing ordinary JSON values."""

    def encode(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Cannot encode {type(value).__name__} in the planner report.")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=encode) + "\n", encoding="utf-8"
    )


def fullres_grid(scenario: Scenario, spacing: list[float], transpose: list[int]) -> list[int]:
    """Reconstruct the integer resampled median grid of this homogeneous cohort."""
    return [
        round(scenario.shape[axis] * scenario.spacing[axis] / step)
        for axis, step in zip(transpose, spacing, strict=True)
    ]


def lowres_evidence(configs: dict, grid: list[int], candidates: list[dict], keep: bool) -> dict:
    """Separate the full-resolution coverage gate from candidate retention."""
    full = configs["3d_fullres"]
    volume = prod(grid)
    last = candidates[-1] if candidates else None
    if keep and last is None:
        raise ValueError("A retained low-resolution configuration needs an observed candidate.")
    evidence = {
        "fullres_median_grid_dhw": grid,
        "fullres_patch_coverage": prod(full["patch"]) / volume,
        "lowres_attempts": len(candidates),
        "lowres_decision": "retained" if keep else "discarded" if last else "not_attempted",
    }
    if last:
        reduction = prod(b / a for a, b in zip(full["spacing"], last["spacing"], strict=True))
        evidence["last_lowres_candidate"] = {
            **last,
            "full_to_lowres_grid_volume_ratio": reduction,
            "patch_coverage": prod(last["patch"]) * reduction / volume,
        }
    return evidence


def auxiliary_projection_elements(
    patch_size: Sequence[int], strides: Sequence[Sequence[int]], output_channels: int
) -> int:
    """Count auxiliary segmentation projections, excluding the final head and bottleneck."""
    shape = tuple(patch_size)
    elements = 0
    for stride in strides[:-1]:
        shape = tuple(size // step for size, step in zip(shape, stride, strict=True))
        elements += prod(shape) * output_channels
    return elements


def plan_medicai(scenario: Scenario, preset: str, *, final_head_only: bool = True) -> dict:
    """Run the real MedicAI planner on the synthetic fingerprint."""
    from medicai.trainers.nnunet.planning import planners
    from medicai.trainers.nnunet.utils.config import DatasetFingerprint

    fingerprint = DatasetFingerprint(
        dataset_name=DATASET,
        n_cases=N_CASES,
        sizes=[list(scenario.shape)] * N_CASES,
        spacings=[list(scenario.spacing)] * N_CASES,
        median_size=list(scenario.shape),
        median_spacing=list(scenario.spacing),
        n_classes=len(LABELS),
        class_names=list(LABELS),
        modalities=["MRI"],
        image_type="MRI",
        output_channels=len(LABELS),
    )
    planner_class = {"plain": planners.nnUNetPlanner, "resenc_m": planners.nnUNetPlannerResEncM}
    planner = planner_class[preset](fingerprint, gpu_memory_gb=scenario.budget_gib)
    plan_unet = planners.plan_unet
    patch_activation_count = planners.patch_activation_count
    volume_candidates = []

    def observe(*args, **kwargs):
        config = plan_unet(*args, **kwargs)
        if config.spatial_dims == 3:
            volume_candidates.append(
                {"patch": list(config.patch_size), "spacing": list(config.target_spacing)}
            )
        return config

    def estimate(patch_size, strides, output_channels, preset):
        # Reproduce the historical estimate without changing the training heads.
        return patch_activation_count(
            patch_size, strides, output_channels, preset
        ) + auxiliary_projection_elements(patch_size, strides, output_channels)

    with patch.multiple(
        planners,
        plan_unet=observe,
        patch_activation_count=patch_activation_count if final_head_only else estimate,
    ):
        plan = planner.plan()
    configs = {
        name: {
            "patch": list(config.patch_size),
            "spacing": list(config.target_spacing),
            "batch": config.batch_size,
            "kernels": [list(kernel) for kernel in config.conv_kernel_sizes],
            "strides": [[1] * config.spatial_dims, *map(list, config.pool_op_kernel_sizes)],
            "features": [
                min(config.base_filters * 2**i, config.max_filters)
                for i in range(config.n_pooling + 1)
            ],
        }
        for name, config in plan.configurations.items()
    }
    return {
        "configurations": configs,
        "transpose_forward": plan.transpose_forward,
        **lowres_evidence(
            configs,
            fullres_grid(scenario, plan.target_spacing, plan.transpose_forward),
            volume_candidates[1:],
            keep=plan.use_cascade,
        ),
    }


class UpstreamPlanner:
    """Use upstream's native planners with metadata-only input files."""

    def __init__(self, work: Path, preset: str) -> None:
        self.raw = work / "raw" / DATASET
        self.preprocessed = work / "preprocessed" / DATASET
        self.preset = preset
        self.activation_cache: dict = {}
        self.run_id = 0
        save_json(
            self.raw / "dataset.json",
            {
                "channel_names": {"0": "MRI"},
                "labels": LABELS,
                "numTraining": N_CASES,
                "file_ending": ".nii.gz",
                "overwrite_image_reader_writer": "SimpleITKIO",
                # Reader selection is explicit; planning must not open these paths.
                "dataset": {
                    f"case_{i:03}": {
                        "images": [f"imagesTr/case_{i:03}_0000.nii.gz"],
                        "label": f"labelsTr/case_{i:03}.nii.gz",
                    }
                    for i in range(N_CASES)
                },
            },
        )

    def __call__(self, scenario: Scenario) -> dict:
        """Plan one cohort and observe native low-resolution attempts."""
        from nnunetv2.experiment_planning.experiment_planners import default_experiment_planner
        from nnunetv2.experiment_planning.experiment_planners.residual_unets.residual_encoder_unet_planners import (
            nnUNetPlannerResEncM,
        )

        save_json(
            self.preprocessed / "dataset_fingerprint.json",
            {
                "spacings": [scenario.spacing] * N_CASES,
                "shapes_after_crop": [scenario.shape] * N_CASES,
                "median_relative_size_after_cropping": 1,
                "foreground_intensity_properties_per_channel": {},
            },
        )
        planner_class = {
            "plain": default_experiment_planner.ExperimentPlanner,
            "resenc_m": nnUNetPlannerResEncM,
        }
        lowres_candidates = []
        with (
            patch.multiple(
                default_experiment_planner,
                nnUNet_raw=str(self.raw.parent),
                nnUNet_preprocessed=str(self.preprocessed.parent),
            ),
            redirect_stdout(io.StringIO()),
        ):
            # Upstream merges configs absent from a rerun. Use a fresh plan name
            # so a preceding scenario's cascade cannot leak into this one.
            self.run_id += 1
            planner = planner_class[self.preset](
                DATASET,
                gpu_memory_target_in_gb=scenario.budget_gib,
                plans_name=f"Boundary{self.run_id}",
            )
            plan_config = planner.get_plans_for_configuration

            def observe(spacing, shape, identifier, approximate_n_voxels_dataset, _cache):
                # Native estimates depend on patch/topology and the fixed preset and channel counts.
                config = plan_config(
                    spacing, shape, identifier, approximate_n_voxels_dataset, self.activation_cache
                )
                if identifier.endswith("_3d_lowres"):
                    lowres_candidates.append(
                        {"patch": list(config["patch_size"]), "spacing": list(config["spacing"])}
                    )
                return config

            with patch.object(planner, "get_plans_for_configuration", observe):
                plan = planner.plan_experiment()

        configs = {}
        for name, config in plan["configurations"].items():
            if "patch_size" not in config:  # Cascade inherits the full-resolution plan.
                continue
            arch = config["architecture"]["arch_kwargs"]
            configs[name] = {
                "patch": config["patch_size"],
                "spacing": config["spacing"],
                "batch": config["batch_size"],
                "kernels": arch["kernel_sizes"],
                "strides": arch["strides"],
                "features": arch["features_per_stage"],
            }
        grid = [int(n) for n in plan["configurations"]["3d_fullres"]["median_image_size_in_voxels"]]
        return {
            "configurations": configs,
            "transpose_forward": plan["transpose_forward"],
            **lowres_evidence(configs, grid, lowres_candidates, keep="3d_lowres" in configs),
        }


def differences(medicai: dict, upstream: dict) -> list[str]:
    """Name comparable plan fields that differ; ignore engine-specific metadata."""
    fields = []
    for key in ("transpose_forward", "fullres_median_grid_dhw", "lowres_decision"):
        if medicai[key] != upstream[key]:
            fields.append(key)
    left, right = medicai["configurations"], upstream["configurations"]
    for name in sorted(left.keys() | right.keys()):
        if name not in left or name not in right:
            fields.append(name)
            continue
        for key in left[name]:
            a, b = left[name][key], right[name][key]
            if key == "spacing":
                same = np.allclose(a, b, rtol=0, atol=1e-7)
            else:
                same = np.array_equal(a, b)
            if not same:
                fields.append(f"{name}.{key}")
    return fields


def sweep(
    coarse: tuple[int, ...],
    make_scenario: Callable[[int], Scenario],
    evaluate: Callable[[Scenario], dict],
    signature: Callable[[dict], tuple],
    *,
    engines: tuple[str, ...] = ("medicai", "upstream"),
) -> dict:
    """Refine one transition per changed coarse bracket for each engine."""
    rows = {}

    def row(value):
        if value not in rows:
            scenario = make_scenario(value)
            rows[value] = {"scenario": asdict(scenario), **evaluate(scenario)}
        return rows[value]

    for value in coarse:
        row(value)
    for engine in engines:
        for lo, hi in zip(coarse[:-1], coarse[1:], strict=True):
            left, right = signature(row(lo)[engine]), signature(row(hi)[engine])
            if left == right:
                continue
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if signature(row(mid)[engine]) == left:
                    lo = mid
                else:
                    hi = mid

    values = sorted(rows)
    boundaries = []
    for lo, hi in zip(values[:-1], values[1:], strict=True):
        if hi - lo != 1:
            continue
        changed = [
            engine for engine in engines if signature(row(lo)[engine]) != signature(row(hi)[engine])
        ]
        if changed:
            boundaries.append({"lower": lo, "upper": hi, "engines": changed})
    return {"samples": {value: rows[value] for value in values}, "boundaries": boundaries}


def run(
    work: Path, preset: str, profiles: list[str], *, compare_final_head_estimate: bool = False
) -> dict:
    """Build the planner-only audit from one isotropic and one thick-slice profile."""
    upstream = UpstreamPlanner(work, preset)
    cache = {}
    engines = ("medicai", "upstream")
    if compare_final_head_estimate:
        engines += ("medicai_final_head",)

    def evaluate(scenario):
        if scenario not in cache:
            target = plan_medicai(scenario, preset, final_head_only=not compare_final_head_estimate)
            official = upstream(scenario)
            cache[scenario] = {
                "medicai": target,
                "upstream": official,
                "differences": differences(target, official),
            }
            if compare_final_head_estimate:
                final_head = plan_medicai(scenario, preset, final_head_only=True)
                cache[scenario]["medicai_final_head"] = final_head
                cache[scenario]["final_head_differences"] = differences(final_head, official)
        return cache[scenario]

    def budget_signature(report):
        config = report["configurations"]["3d_fullres"]
        return (tuple(config["patch"]), config["batch"])

    results = {}
    for name in profiles:
        print(f"Planning {preset} {name} budget and cascade sweeps", flush=True)
        scenario, depths = PROFILES[name]
        results[name] = {
            "budget": sweep(
                (48, 64, 80, 96),
                lambda value: replace(scenario, budget_gib=value / BUDGET_TICKS_PER_GIB),
                evaluate,
                budget_signature,
                engines=engines,
            ),
            "cascade": sweep(
                depths,
                lambda depth: replace(scenario, shape=(depth, *scenario.shape[1:])),
                evaluate,
                lambda report: (report["lowres_decision"],),
                engines=engines,
            ),
        }
    return {
        "preset": preset,
        "compare_final_head_estimate": compare_final_head_estimate,
        "upstream_version": version("nnunetv2"),
        "budget_ticks_per_gib": BUDGET_TICKS_PER_GIB,
        "n_cases": N_CASES,
        "labels": LABELS,
        "profiles": results,
    }


def main() -> None:
    """Run the planner-only sweep and write a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("plain", "resenc_m"), default="plain")
    parser.add_argument("--profiles", nargs="+", choices=tuple(PROFILES), default=list(PROFILES))
    parser.add_argument(
        "--compare-final-head-estimate",
        action="store_true",
        help="Compare the historical all-head estimate against the current final-head estimate.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with (
        TemporaryDirectory(prefix="nnunet-plan-boundary-") as temporary,
        patch.dict("os.environ", {"nnUNet_n_proc_DA": "1"}),
    ):
        save_json(
            args.output,
            run(
                Path(temporary),
                args.preset,
                args.profiles,
                compare_final_head_estimate=args.compare_final_head_estimate,
            ),
        )


if __name__ == "__main__":
    main()
