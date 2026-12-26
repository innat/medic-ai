import math
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from medicai.trainers.nnunet.data.preprocessing.normalization import _is_ct_modality
from medicai.trainers.nnunet.data.preprocessing.resampling import compute_zoom_factors
from medicai.trainers.nnunet.planning.activation_budget import (
    _conv_activation_budget,
    _count_conv_activations,
)
from medicai.trainers.nnunet.utils.config import (
    _DEFAULT_IMAGE_RESAMPLING,
    _NORMALIZATION_VERSION,
    DatasetFingerprint,
    NetworkConfig,
    _validate_image_resampling,
    nnUNetPlan,
)

# nnU-Net heuristic constants

# Upstream-sized search bounds; the activation estimate limits the final patch.
MAX_VOXELS_3D = 256**3
MAX_VOXELS_2D = 2048**2

LOWRES_MIN_PATCH_COVERAGE = 0.25
LOWRES_SPACING_GROWTH = 1.03

# Pooling / architecture
DEFAULT_BASE_FILTERS = 32
DEFAULT_MAX_FILTERS = 320
MIN_FEATURE_MAP_SIZE = 4

# Reference budget in GiB; the high-level pipeline does not probe hardware.
DEFAULT_GPU_GB = 8.0


@dataclass(frozen=True)
class _PlanningPreset:
    name: str | None = None
    reference_gib: float = DEFAULT_GPU_GB
    residual_reference: tuple[int, int] | None = None  # 2D, then 3D per-patch activations.
    max_voxels: tuple[int, int] | None = None
    dataset_coverage: float = 0.05

    def block_counts(self, stages: int) -> list[int] | None:
        if self.residual_reference is None:
            return None
        return ([1, 3, 4] + [6] * max(stages - 3, 0))[:stages]

    def max_filters(self, rank: int) -> int:
        return 512 if rank == 2 else DEFAULT_MAX_FILTERS


_PLAIN = _PlanningPreset()
_RESENC_M = _PlanningPreset(
    "nnUNetPlannerResEncM", 8.0, (135_000_000, 680_000_000), dataset_coverage=1.0
)
_RESENC_L = _PlanningPreset(
    "nnUNetPlannerResEncL", 24.0, (380_000_000, 2_100_000_000), (768**2, 192**3), 1.0
)
_RESENC_XL = _PlanningPreset(
    "nnUNetPlannerResEncXL", 40.0, (560_000_000, 3_600_000_000), (1024**2, 256**3), 1.0
)


def _patch_topology(
    shape: Sequence[int], spacing: Sequence[float]
) -> tuple[list[list[int]], list[list[int]]]:
    rank = len(shape)
    sizes = list(shape)
    steps = list(spacing)
    kernel = [1] * rank
    strides, kernels = [], []
    while True:
        eligible = [i for i in range(rank) if sizes[i] >= 2 * MIN_FEATURE_MAP_SIZE]
        if not eligible:
            break
        finest = min(steps[i] for i in eligible)
        pooled = [i for i in eligible if steps[i] < 2 * finest]
        if len(pooled) == 1 and sizes[pooled[0]] < 3 * MIN_FEATURE_MAP_SIZE:
            break
        kernel = [3 if step < 2 * min(steps) else k for step, k in zip(steps, kernel, strict=True)]
        kernels.append(kernel)
        strides.append([2 if i in pooled else 1 for i in range(rank)])
        for i in pooled:
            steps[i] *= 2
            sizes[i] = (sizes[i] + 1) // 2
    if not strides:
        # Keep a decoder and final head even for images too small to downsample.
        strides.append([1] * rank)
        kernels.append([3 if step < 2 * min(spacing) else 1 for step in spacing])
    return strides, [*kernels, [3] * rank]


def _plan_patch_topology(
    median_shape: Sequence[int],
    spacing: Sequence[float],
    max_voxels: int,
    *,
    activation_limit: float = math.inf,
    output_channels: int = 1,
    preset: _PlanningPreset = _PLAIN,
) -> tuple[list[int], list[list[int]], list[list[int]]]:
    """Fit a physical patch, then shrink it until two patches fit the budget."""
    # Start with a patch that spans equal physical distances until clipped by the data.
    rank = len(spacing)
    seed_voxels = MAX_VOXELS_2D if rank == 2 else MAX_VOXELS_3D
    extent = (seed_voxels * math.prod(spacing)) ** (1 / rank)
    patch = [
        min(size, max(1, round(extent / step)))
        for size, step in zip(median_shape, spacing, strict=True)
    ]
    if math.prod(patch) > max_voxels:
        low, high = 0.0, max(size * step for size, step in zip(patch, spacing, strict=True))
        patch = [1] * len(median_shape)
        for _ in range(40):
            extent = (low + high) / 2
            candidate = [
                min(size, max(1, int(extent / step)))
                for size, step in zip(median_shape, spacing, strict=True)
            ]
            if math.prod(candidate) <= max_voxels:
                patch, low = candidate, extent
            else:
                high = extent
    minimum = [min(size, MIN_FEATURE_MAP_SIZE) for size in patch]
    while True:
        strides, kernels = _patch_topology(patch, spacing)
        factors = [math.prod(axis) for axis in zip(*strides, strict=True)]
        aligned = [size + (-size % factor) for size, factor in zip(patch, factors, strict=True)]
        if (
            math.prod(aligned) <= max_voxels
            and _patch_activation_count(aligned, strides, output_channels, preset)
            <= activation_limit
        ):
            return aligned, strides, kernels

        patch = aligned
        reducible = [axis for axis, size in enumerate(patch) if size > minimum[axis]]
        if not reducible:
            raise ValueError("The planning budget cannot fit two minimum-sized patches.")
        axis = max(reducible, key=lambda i: (patch[i] / median_shape[i], i))
        # Probe below the pooling boundary so a smaller stride product can permit an intermediate size.
        probe = patch.copy()
        probe[axis] = max(minimum[axis], patch[axis] - factors[axis])
        probe_strides, _ = _patch_topology(probe, spacing)
        step = math.prod(stage[axis] for stage in probe_strides)
        patch[axis] = max(minimum[axis], patch[axis] - step)


def _patch_activation_count(
    patch: Sequence[int],
    strides: Sequence[Sequence[int]],
    output_channels: int,
    preset: _PlanningPreset = _PLAIN,
) -> int:
    return _count_conv_activations(
        patch,
        strides,
        base_filters=DEFAULT_BASE_FILTERS,
        max_filters=preset.max_filters(len(patch)),
        output_channels=output_channels,
        encoder_blocks_per_stage=preset.block_counts(len(strides) + 1),
    )


def _resolve_output_activation(task_type: str) -> str:
    if task_type in {"binary", "multi-label", "region_based"}:
        return "sigmoid"
    return "softmax"


# Target spacing heuristics


def _compute_target_spacing(fingerprint: DatasetFingerprint) -> list[float]:
    """Use median spacing, refining a coarse axis only if it has few voxels."""
    spacings = np.asarray(fingerprint.spacings, dtype=float)
    target = np.median(spacings, axis=0)
    thick_axis = int(np.argmax(target))
    other_axes = [i for i in range(fingerprint.spatial_dims) if i != thick_axis]
    size = fingerprint.median_size
    finest_allowed = max(target[other_axes])
    if target[thick_axis] > 3 * finest_allowed and (
        3 * size[thick_axis] < min(size[i] for i in other_axes)
    ):
        p10 = float(np.percentile(spacings[:, thick_axis], 10))
        target[thick_axis] = p10 if p10 >= finest_allowed else finest_allowed + 1e-5
    return target.tolist()


def _plan_unet(
    fingerprint: DatasetFingerprint,
    median_shape: Sequence[int],
    target_spacing: list[float],
    *,
    spatial_dims: int,
    max_voxels: int,
    gpu_gb: float,
    mixed_precision: bool,
    preset: _PlanningPreset = _PLAIN,
) -> NetworkConfig:
    """Choose the patch, topology and batch from a common activation estimate."""

    median_shape = median_shape[-spatial_dims:]
    patch_spacing = target_spacing[-spatial_dims:]
    if preset.residual_reference is None:
        batch_budget = _conv_activation_budget(spatial_dims, gpu_gb, mixed_precision)
        patch_limit = batch_budget / 2
    else:
        patch_limit = preset.residual_reference[spatial_dims - 2] * (gpu_gb / preset.reference_gib)
        if not mixed_precision:
            patch_limit *= 0.5
        batch_budget = patch_limit * (12 if spatial_dims == 2 else 2)
    # Upstream sizes the network with a background head even for sigmoid targets.
    reference_channels = fingerprint.output_channels + int(
        fingerprint.task_type in {"binary", "region_based"}
    )
    patch_size, pool_kernels, conv_kernels = _plan_patch_topology(
        median_shape,
        patch_spacing,
        max_voxels,
        activation_limit=patch_limit,
        output_channels=reference_channels,
        preset=preset,
    )
    patch_activations = _patch_activation_count(
        patch_size, pool_kernels, reference_channels, preset
    )
    batch_size = max(
        2, min(256 if spatial_dims == 2 else 64, round(batch_budget / patch_activations))
    )

    return NetworkConfig(
        spatial_dims=spatial_dims,
        patch_size=patch_size,
        batch_size=batch_size,
        n_pooling=len(pool_kernels),
        base_filters=DEFAULT_BASE_FILTERS,
        max_filters=preset.max_filters(spatial_dims),
        kernel_size=conv_kernels[0],
        pool_op_kernel_sizes=pool_kernels,
        conv_kernel_sizes=conv_kernels,
        conv_per_stage=1 if preset.residual_reference is not None else 2,
        encoder_blocks_per_stage=preset.block_counts(len(pool_kernels) + 1),
        deep_supervision=True,
        n_classes=fingerprint.output_channels,
        n_modalities=len(fingerprint.modalities),
        output_activation=_resolve_output_activation(fingerprint.task_type),
        target_spacing=patch_spacing,
    )


def _plan_lowres(
    fingerprint: DatasetFingerprint,
    fullres: NetworkConfig,
    fullres_shape: Sequence[int],
    *,
    gpu_gb: float,
    mixed_precision: bool,
    preset: _PlanningPreset = _PLAIN,
) -> NetworkConfig | None:
    """Coarsen spacing until a patch covers enough of the resampled volume."""
    fullres_voxels = math.prod(fullres_shape)
    if math.prod(fullres.patch_size) / fullres_voxels >= LOWRES_MIN_PATCH_COVERAGE:
        return None

    spacing = list(fullres.target_spacing)
    while True:
        # Coarsen fine axes first so thick slices are not enlarged prematurely.
        coarsest = max(spacing)
        axes = [i for i, step in enumerate(spacing) if coarsest / step > 2.0]
        for axis in axes or range(len(spacing)):
            spacing[axis] *= LOWRES_SPACING_GROWTH

        estimated_shape = [
            max(1.0, size * (original / target))
            for size, original, target in zip(
                fullres_shape, fullres.target_spacing, spacing, strict=True
            )
        ]
        lowres_voxels = math.prod(estimated_shape)
        candidate = _plan_unet(
            fingerprint,
            [round(size) for size in estimated_shape],
            spacing,
            spatial_dims=3,
            max_voxels=preset.max_voxels[1] if preset.max_voxels is not None else MAX_VOXELS_3D,
            gpu_gb=gpu_gb,
            mixed_precision=mixed_precision,
            preset=preset,
        )
        if math.prod(candidate.patch_size) / lowres_voxels >= LOWRES_MIN_PATCH_COVERAGE:
            return candidate if fullres_voxels / lowres_voxels >= 2.0 else None


# Normalization scheme selection


def _select_normalization_schemes(fingerprint: DatasetFingerprint) -> list[str]:
    """
    Choose the normalization scheme per modality.
      - CT modalities → 'ct' (global clip + z-score)
      - Everything else → 'z_score' (masked or whole-crop per-case z-score)
    """
    schemes = []
    for mod in fingerprint.modalities:
        if _is_ct_modality(mod):
            schemes.append("ct")
        else:
            schemes.append("z_score")
    return schemes


# Main planner


class nnUNetPlanner:
    """Plan a plain U-Net from the dataset fingerprint without building a model.

    Args:
        fingerprint: Cropped spatial shapes and spacing in 2D or 3D.
        gpu_memory_gb: Reference capacity in GiB for the activation proxy.
            Defaults to the selected planner preset's reference capacity.
            This is not measured from the device or a runtime memory guarantee.
        mixed_precision: Whether to use the mixed-precision proxy calibration.
            This does not set the Keras training precision policy.
        image_resampling: Interpolation recipe stored in the resulting plan.
            Defaults to ``"cubic_spline"``; pass ``"linear"`` to override.
    """

    _preset = _PLAIN

    def __init__(
        self,
        fingerprint: DatasetFingerprint,
        gpu_memory_gb: float | None = None,
        mixed_precision: bool = True,
        *,
        image_resampling: str = _DEFAULT_IMAGE_RESAMPLING,
    ) -> None:
        if gpu_memory_gb is None:
            gpu_memory_gb = self._preset.reference_gib
        try:
            gpu_memory_gb = float(gpu_memory_gb)
        except (TypeError, ValueError) as exc:
            raise ValueError("gpu_memory_gb must be a positive finite number.") from exc
        if not math.isfinite(gpu_memory_gb) or gpu_memory_gb <= 0:
            raise ValueError("gpu_memory_gb must be a positive finite number.")
        if fingerprint.spatial_dims not in (2, 3):
            raise ValueError("Fingerprint spatial_dims must be either 2 or 3.")
        if not fingerprint.spacings:
            raise ValueError("Fingerprint must contain per-case spacings before planning.")
        for case_idx, spacing in enumerate(fingerprint.spacings):
            if len(spacing) != fingerprint.spatial_dims or any(
                not math.isfinite(float(value)) or float(value) <= 0 for value in spacing
            ):
                raise ValueError(
                    f"Fingerprint spacing for case index {case_idx} must contain "
                    f"{fingerprint.spatial_dims} positive finite values."
                )
        if len(fingerprint.median_size) != fingerprint.spatial_dims or any(
            int(value) <= 0 for value in fingerprint.median_size
        ):
            raise ValueError(
                "Fingerprint median_size must contain positive dimensions matching spatial_dims."
            )
        if not fingerprint.modalities:
            raise ValueError("Fingerprint must declare at least one image modality.")
        if fingerprint.output_channels is None or fingerprint.output_channels < 1:
            raise ValueError("Fingerprint output_channels must be a positive integer.")
        self.fp = fingerprint
        self.gpu_gb = gpu_memory_gb
        self.mixed_precision = mixed_precision
        self.image_resampling = _validate_image_resampling(image_resampling)

    def plan(self, output_path: str | Path | None = None) -> nnUNetPlan:
        """Return the planned configurations and optionally save them as JSON.

        Args:
            output_path: Optional destination for the plan JSON.
        """
        target_spacing = _compute_target_spacing(self.fp)
        order = list(range(self.fp.spatial_dims))
        if self.fp.spatial_dims == 3:
            thick_axis = max(order, key=target_spacing.__getitem__)
            order.remove(thick_axis)
            order.insert(0, thick_axis)

        def reorder(values):
            return [values[i] for i in order]

        fp = copy(self.fp)
        fp.sizes = [reorder(shape) for shape in fp.sizes]
        fp.spacings = [reorder(spacing) for spacing in fp.spacings]
        fp.median_size = reorder(fp.median_size)
        fp.median_spacing = reorder(fp.median_spacing)
        target_spacing = reorder(target_spacing)
        median_shape = _resampled_median_shape(fp, target_spacing)
        cap_2d, cap_3d = self._preset.max_voxels or (MAX_VOXELS_2D, MAX_VOXELS_3D)

        plan_3d_fullres = None
        plan_3d_lowres = None

        # Keep the 3D source geometry even if only slice-wise training is useful.
        if fp.spatial_dims == 3 and median_shape[0] > 1:
            plan_3d_fullres = _plan_unet(
                fp,
                median_shape,
                target_spacing,
                spatial_dims=3,
                max_voxels=cap_3d,
                gpu_gb=self.gpu_gb,
                mixed_precision=self.mixed_precision,
                preset=self._preset,
            )
            plan_3d_lowres = _plan_lowres(
                fp,
                plan_3d_fullres,
                median_shape,
                gpu_gb=self.gpu_gb,
                mixed_precision=self.mixed_precision,
                preset=self._preset,
            )

        plan_2d = _plan_unet(
            fp,
            median_shape,
            target_spacing,
            spatial_dims=2,
            max_voxels=cap_2d,
            gpu_gb=self.gpu_gb,
            mixed_precision=self.mixed_precision,
            preset=self._preset,
        )

        # For slice training, still count all voxels in the source volumes.
        for config, spacing in (
            (plan_2d, target_spacing),
            (plan_3d_fullres, target_spacing),
            (plan_3d_lowres, plan_3d_lowres.target_spacing if plan_3d_lowres else target_spacing),
        ):
            if config is not None:
                _cap_batch_coverage(config, fp, spacing, fraction=self._preset.dataset_coverage)

        # Normalization schemes
        norm_schemes = _select_normalization_schemes(fp)

        # Determine default network type
        use_cascade = plan_3d_lowres is not None
        if plan_3d_fullres is None:
            network_type = "2d"
        elif use_cascade:
            network_type = "3d_cascade"
        else:
            network_type = "3d_fullres"

        plan = nnUNetPlan(
            dataset_name=fp.dataset_name,
            network_type=network_type,
            target_spacing=target_spacing,
            transpose_forward=order,
            separate_coarse_axis=len(order) == 3,
            label_aware_resampling=True,
            image_resampling=self.image_resampling,
            normalization_version=_NORMALIZATION_VERSION,
            plan_3d_fullres=plan_3d_fullres,
            plan_3d_lowres=plan_3d_lowres,
            plan_2d=plan_2d,
            use_cascade=use_cascade,
            normalization_schemes=norm_schemes,
            task_type=fp.task_type,
            ignore_class_ids=fp.ignore_class_ids,
            target_class_ids=fp.target_class_ids,
            output_channels=fp.output_channels,
            planner=self._preset.name,
        )

        if output_path is not None:
            plan.to_json(output_path)

        return plan


class nnUNetPlannerResEncM(nnUNetPlanner):
    """Plan the residual encoder using the 8 GiB reference capacity."""

    _preset = _RESENC_M


class nnUNetPlannerResEncL(nnUNetPlanner):
    """Plan the residual encoder using the 24 GiB reference capacity."""

    _preset = _RESENC_L


class nnUNetPlannerResEncXL(nnUNetPlanner):
    """Plan the residual encoder using the 40 GiB reference capacity."""

    _preset = _RESENC_XL


# Internal utility


def _resampled_median_shape(
    fingerprint: DatasetFingerprint,
    target_spacing: list[float],
) -> list[int]:
    """Compute the median image shape after resampling to *target_spacing*."""
    if fingerprint.sizes and len(fingerprint.sizes) == len(fingerprint.spacings):
        shapes = [
            compute_new_shape_after_resample(shape, spacing, target_spacing)
            for shape, spacing in zip(fingerprint.sizes, fingerprint.spacings, strict=True)
        ]
        return [max(1, round(float(size))) for size in np.median(shapes, axis=0)]
    return compute_new_shape_after_resample(
        fingerprint.median_size, fingerprint.median_spacing, target_spacing
    )


def _cap_batch_coverage(
    config: NetworkConfig,
    fingerprint: DatasetFingerprint,
    target_spacing: list[float],
    *,
    fraction: float,
) -> None:
    """Cap how much of the resampled dataset a batch can cover."""
    if fingerprint.n_cases < 1:
        return
    median_shape = _resampled_median_shape(fingerprint, target_spacing)
    dataset_voxels = fingerprint.n_cases * math.prod(median_shape)
    coverage_limit = round(fraction * dataset_voxels / math.prod(config.patch_size))
    config.batch_size = max(2, min(config.batch_size, coverage_limit))


# Expose helper for patch_size_planner (avoid circular import)
def compute_new_shape_after_resample(
    original_shape: Sequence[int],
    original_spacing: Sequence[float],
    target_spacing: Sequence[float],
) -> list[int]:
    factors = compute_zoom_factors(original_spacing, target_spacing)
    return [max(1, int(round(s * f))) for s, f in zip(original_shape, factors, strict=True)]
