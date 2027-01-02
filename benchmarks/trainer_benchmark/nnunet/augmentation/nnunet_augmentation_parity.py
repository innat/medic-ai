"""Compare upstream and MedicAI augmentation with no random choices."""

import argparse
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import keras
import numpy as np

from medicai.trainers.nnunet.sampling.dataset import nnUNetDataset
from medicai.trainers.nnunet.transforms.augmentation import AugmentationConfig, AugmentationPipeline

ANGLE = 0.21  # Radians, rotation in the H/W plane.
SCALE = 1.25  # Output-to-input grid factor in both libraries.
CASES = {
    "native_2d": ((34, 38), (24, 28), (1.0, 1.0)),
    "native_3d": ((28, 34, 38), (20, 24, 28), (1.0, 1.0, 1.0)),
    "dummy_2d": ((6, 34, 38), (6, 24, 28), (5.0, 1.0, 1.0)),
    "mixed_parity_2d": ((34, 39), (25, 28), (1.0, 1.0)),
    "mixed_parity_3d": ((28, 34, 39), (21, 25, 28), (1.0, 1.0, 1.0)),
    "mixed_parity_dummy_2d": ((6, 34, 39), (6, 25, 28), (5.0, 1.0, 1.0)),
}
MODES = ("disabled", "flip", "zoom", "rotate")
INTENSITY_FACTORS = {"brightness": 1.15, "contrast": 0.8, "gamma": 1.3}


@dataclass(frozen=True)
class LabelContract:
    """Describe categorical inputs and the expected sampled target encoding."""

    ids: tuple[int, ...] = (-1, 0, 1, 2, 3)
    task: str = "multi_class"
    regions: tuple[tuple[int, ...], ...] = ()
    ignore: int | None = None


def fixture(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Create a directional two-channel image, three classes, and padded voxels."""
    grid = np.indices(shape, dtype=np.float32)
    ramp = sum((axis + 1) * grid[axis] / size for axis, size in enumerate(shape))
    image = np.stack((ramp, np.sin(3 * ramp)), axis=-1)
    y, x = grid[-2:]
    labels = np.zeros(shape, dtype=np.int32)
    labels[y > shape[-2] / 2] = 1
    labels[(x > shape[-1] / 2) & (y <= shape[-2] / 2)] = 2
    labels[(x > shape[-1] / 2) & (y > shape[-2] / 2)] = 3
    # Place padding both at the source boundary and inside the central field of view.
    labels[(x < 2) | ((x > shape[-1] / 3) & (y < shape[-2] / 3))] = -1
    image[labels == -1] = 0
    return image, labels


def target_contract(
    shape: tuple[int, ...], dummy: bool
) -> tuple[list[tuple[int, ...]], list[list[float]]]:
    """Provide equivalent pooling strides and upstream DS scales."""
    stride = (1, 2, 2) if dummy else (2,) * len(shape)
    kernels = [stride, stride]
    scales = [[1] * len(shape), *([1 / s**p for s in stride] for p in (1, 2))]
    return kernels, scales


def medicai_outputs(
    image: np.ndarray,
    label: np.ndarray,
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    mode: str,
    kernels: list[tuple[int, ...]],
    *,
    jit_compile: bool,
    contract: LabelContract = LabelContract(),
    production_order: bool = False,
) -> dict[str, np.ndarray]:
    """Run the native transform and the sampler's deterministic target code."""
    config = AugmentationConfig(
        prob_rotation=float(mode == "rotate"),
        prob_scale=float(mode == "zoom"),
        scale_range=(SCALE, SCALE),
        prob_mirror=float(mode == "flip"),
        mirror_axes=(len(shape) - 1,),
        intensity_augmentation=production_order or mode in INTENSITY_FACTORS,
        prob_noise=0,
        prob_blur=0,
        prob_low_resolution=0,
        prob_inverted_gamma=0,
        prob_brightness=float(mode == "brightness"),
        prob_contrast=float(mode == "contrast"),
        prob_gamma=float(mode == "gamma"),
        gamma_range=(INTENSITY_FACTORS["gamma"],) * 2,
        label_fill_value=-1,
    )
    # MedicAI expresses a forward rotation; upstream samples an inverse grid.
    with patch.object(AugmentationPipeline, "_rotation_ranges", return_value={"z": (ANGLE, ANGLE)}):
        transform = AugmentationPipeline(
            config,
            patch_size=shape,
            spacing=spacing,
            label_ids=contract.ids,
            jit_compile=jit_compile,
            seed=19,
        )
    if mode in ("brightness", "contrast"):
        (intensity,) = transform.patch_transform.transforms
        intensity.factor_range = (INTENSITY_FACTORS[mode],) * 2
    sampler = nnUNetDataset(
        case_files=["in_memory_fixture.npz"],
        batch_size=1,
        patch_size=shape,
        augmentor=None,
        train_cfg=SimpleNamespace(deep_supervision=True),
        net_cfg=SimpleNamespace(n_pooling=3, pool_op_kernel_sizes=kernels, deep_supervision=True),
        task_type=contract.task,
        regions=contract.regions,
        ignore_class_ids=() if contract.ignore is None else (contract.ignore,),
    )
    with keras.device("cpu"):
        warped_image, warped_label = transform(image.copy(), label.copy())
        raw = keras.ops.convert_to_numpy(warped_label)
        target = sampler._finish_labels(raw)[None]
        if contract.task != "region_based":
            target = target[..., None]
        targets = sampler._make_deep_supervision_targets(target)
        return {
            "image": keras.ops.convert_to_numpy(warped_image),
            "raw_label": raw,
            **{key: value[0] for key, value in targets.items()},
        }


def upstream_outputs(
    image: np.ndarray,
    label: np.ndarray,
    shape: tuple[int, ...],
    mode: str,
    scales: list[list[float]],
    *,
    dummy: bool,
    contract: LabelContract = LabelContract(),
) -> dict[str, np.ndarray]:
    """Apply the stock upstream spatial and target transforms with fixed parameters."""
    import torch
    from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
    from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform
    from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
    from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
    from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    axes = (len(shape) - 1,)
    recipe = nnUNetTrainer.get_training_transforms(shape, 0, None, axes, dummy)
    data = dict(
        image=torch.from_numpy(np.array(np.moveaxis(image, -1, 0), order="C", copy=True)),
        segmentation=torch.from_numpy(label[None].astype(np.int16)),
    )
    for stage in recipe.transforms:
        if isinstance(stage, SpatialTransform):
            stage.p_rotation = float(mode == "rotate")
            stage.p_scaling = float(mode == "zoom")
            stage.scaling = SCALE
            # Upstream's first 3D rotation parameter acts in H/W; the 2D
            # transform instead uses only the last sampled rotation parameter.
            first = 0 if len(shape) == 3 and not dummy else 1
            stage.rotation = lambda *, dim, **_: -ANGLE if dim == first else 0.0
            data = stage(**data)
        elif type(stage).__name__ in ("Convert3DTo2DTransform", "Convert2DTo3DTransform"):
            data = stage(**data)
        elif isinstance(stage, MirrorTransform) and mode == "flip":
            data = stage.apply(data, axes=axes)
        elif mode in INTENSITY_FACTORS:
            inner = getattr(stage, "transform", None)
            factor = INTENSITY_FACTORS[mode]
            if mode == "brightness" and isinstance(inner, MultiplicativeBrightnessTransform):
                inner.multiplier_range = factor
            elif mode == "contrast" and isinstance(inner, ContrastTransform):
                inner.contrast_range = factor
            elif mode == "gamma" and isinstance(inner, GammaTransform) and not inner.p_invert_image:
                inner.gamma = factor
            else:
                continue
            data = inner(**data)
    raw = data["segmentation"].numpy()[0].copy()
    output = nnUNetTrainer.get_validation_transforms(
        scales, regions=list(contract.regions) or None, ignore_label=contract.ignore
    )(**data)
    keys = ("final", "aux_0", "aux_1")
    targets = [np.moveaxis(value.numpy(), 0, -1) for value in output["segmentation"]]
    if contract.regions and contract.ignore is not None:
        targets = [
            np.concatenate((value[..., :-1], np.logical_not(value[..., -1:])), axis=-1)
            for value in targets
        ]
    return {
        "image": np.moveaxis(output["image"].numpy(), 0, -1),
        "raw_label": raw,
        **dict(zip(keys, targets, strict=True)),
    }


def compare_tensor(medicai: np.ndarray, upstream: np.ndarray, *, tolerance: float = 0) -> dict:
    """Count output voxels outside the absolute tolerance; report shape mismatches."""
    if medicai.shape != upstream.shape:
        return {"match": False, "shapes": [list(medicai.shape), list(upstream.shape)]}
    errors = np.abs(medicai.astype(np.float64) - upstream)
    changed = ~np.isclose(medicai, upstream, rtol=0.0, atol=tolerance)
    return {
        "match": not bool(changed.any()),
        "different_elements": int(changed.sum()),
        "elements": int(errors.size),
        "max_abs_error": float(errors.max()),
    }


def run(jit_compile: bool) -> dict:
    """Run fixed transforms across 2D, 3D and dummy-2D fixtures."""
    import torch

    torch.set_num_threads(2)
    report = {
        "nnunetv2": version("nnunetv2"),
        "batchgeneratorsv2": version("batchgeneratorsv2"),
        "keras": keras.__version__,
        "medicai_backend": keras.config.backend(),
        "jit_compile": jit_compile,
        "angle_radians": ANGLE,
        "grid_scale": SCALE,
        "cases": {},
    }
    for name, (source, target, spacing) in CASES.items():
        dummy = name.endswith("dummy_2d")
        image, label = fixture(source)
        kernels, scales = target_contract(target, dummy)
        row = {"source": source, "target": target, "modes": {}}
        baseline = None
        for mode in ("disabled",) if name.startswith("mixed_parity_") else MODES:
            med = medicai_outputs(
                image, label, target, spacing, mode, kernels, jit_compile=jit_compile
            )
            upstream = upstream_outputs(image, label, target, mode, scales, dummy=dummy)
            if mode == "disabled":
                baseline = med["image"], upstream["image"]
            elif any(
                np.array_equal(output["image"], reference)
                for output, reference in zip((med, upstream), baseline, strict=True)
            ):
                raise RuntimeError(f"The fixed {mode} did not change both images for {name}.")
            row["modes"][mode] = {
                key: compare_tensor(value, upstream[key], tolerance=1e-5 if key == "image" else 0)
                for key, value in med.items()
            }
        report["cases"][name] = row
    return report


def main() -> None:
    """Write deterministic tensor comparisons without invoking training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--jit-compile", action="store_true", help="Compile the MedicAI transforms."
    )
    args = parser.parse_args()
    report = run(args.jit_compile)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
