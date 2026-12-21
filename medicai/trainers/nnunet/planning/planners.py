import math
from collections.abc import Sequence
from copy import copy
from pathlib import Path

import numpy as np

from medicai.trainers.nnunet.data.preprocessing.resampling import compute_zoom_factors
from medicai.trainers.nnunet.utils.config import (
    DatasetFingerprint,
    NetworkConfig,
    _validate_image_resampling,
    nnUNetPlan,
)

# Constants (tunable)

# Bytes per float32 element
BYTES_PER_FP32 = 4
BYTES_PER_FP16 = 2

# Empirical factor: ratio of peak memory to raw voxel count × feature maps
# Accounts for gradients, optimizer states, activations stored for backward
_MEMORY_FACTOR = 8.0

# Conservative average feature maps across all U-Net levels
# For base_filters=32, depth=5: 32,64,128,256,320 → avg ~156 but encoder+decoder
# doubles it at bottleneck; use 100 as sensible default
_AVG_FEATURE_MAPS = 100


# Public API


def estimate_batch_size(
    patch_size: Sequence[int],
    n_modalities: int = 1,
    base_filters: int = 32,
    n_pooling: int = 5,
    target_gpu_memory_gb: float = 8.0,
    mixed_precision: bool = True,
    min_batch_size: int = 2,
    max_batch_size: int = 64,
) -> int:
    """
    Estimate the largest batch size that fits in the target GPU memory.

    Parameters
    ----------
    patch_size            : [D, H, W] or [H, W]
    n_modalities          : number of input channels
    base_filters          : starting feature map count in the U-Net
    n_pooling             : number of pooling stages
    target_gpu_memory_gb  : VRAM budget (GB)
    mixed_precision       : use FP16 for activations if True
    min_batch_size        : never go below this
    max_batch_size        : hard ceiling

    Returns
    -------
    int batch size
    """
    target_bytes = target_gpu_memory_gb * (1024**3)

    bytes_per_act = BYTES_PER_FP16 if mixed_precision else BYTES_PER_FP32

    # Voxels per patch (input)
    n_voxels = 1
    for d in patch_size:
        n_voxels *= d

    # Rough peak feature maps averaged across encoder+decoder
    avg_maps = _average_feature_maps(base_filters, n_pooling)

    # Memory per sample (forward + backward activations)
    mem_per_sample = (
        n_voxels * avg_maps * bytes_per_act * _MEMORY_FACTOR
        + n_voxels * n_modalities * BYTES_PER_FP32  # input data
    )

    batch = int(target_bytes // mem_per_sample)
    batch = max(min_batch_size, min(batch, max_batch_size))

    # nnU-Net typically uses batch=2 for 3D and larger for 2D
    return batch


def _average_feature_maps(base_filters: int, n_pooling: int, max_filters: int = 320) -> float:
    """Rough average feature map count across all U-Net levels (encoder + decoder)."""
    maps = []
    f = base_filters
    for _ in range(n_pooling + 1):
        maps.append(f)
        f = min(f * 2, max_filters)
    # Decoder mirrors encoder
    maps.extend(reversed(maps[:-1]))
    return sum(maps) / len(maps)


def estimate_2d_batch_size(
    patch_size: Sequence[int],
    n_modalities: int = 1,
    base_filters: int = 32,
    n_pooling: int = 5,
    target_gpu_memory_gb: float = 8.0,
    mixed_precision: bool = True,
) -> int:
    """
    Batch size for 2D U-Net — similar logic but 2D patches are much smaller
    so we can afford bigger batches.

    2D patches are [H, W]; add a minimum of 12 for 2D training.
    """
    bs = estimate_batch_size(
        patch_size=patch_size,
        n_modalities=n_modalities,
        base_filters=base_filters,
        n_pooling=n_pooling,
        target_gpu_memory_gb=target_gpu_memory_gb,
        mixed_precision=mixed_precision,
        min_batch_size=12,
        max_batch_size=256,
    )
    return bs


# nnU-Net heuristic constants

# Maximum number of voxels per 3D patch (≈ GPU memory governor)
MAX_VOXELS_3D = 128 * 128 * 128  # 2 097 152
MAX_VOXELS_3D_LOWRES = 64 * 64 * 64  # 262 144

# Cascade threshold: if resampled median volume exceeds this we run cascade
CASCADE_VOLUME_THRESHOLD = 2 * MAX_VOXELS_3D

# 2D patch size target
MAX_VOXELS_2D = 512 * 512

# Pooling / architecture
DEFAULT_BASE_FILTERS = 32
DEFAULT_MAX_FILTERS = 320
MIN_FEATURE_MAP_SIZE = 4

# GPU budget (GB) — conservative default; override via plan if known
DEFAULT_GPU_GB = 8.0


def _patch_topology(
    shape: Sequence[int], spacing: Sequence[float]
) -> tuple[list[list[int]], list[list[int]]]:
    rank = len(shape)
    sizes = list(shape)
    steps = list(spacing)
    pool_counts = [0] * rank
    kernel = [1] * rank
    strides, kernels = [], []
    while True:
        eligible = [
            i for i in range(rank) if sizes[i] >= 2 * MIN_FEATURE_MAP_SIZE and pool_counts[i] < 6
        ]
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
            pool_counts[i] += 1
    if not strides:
        # Keep a decoder and final head even for images too small to downsample.
        strides.append([1] * rank)
        kernels.append([3 if step < 2 * min(spacing) else 1 for step in spacing])
    return strides, [*kernels, [3] * rank]


def _plan_patch_topology(
    median_shape: Sequence[int], spacing: Sequence[float], max_voxels: int
) -> tuple[list[int], list[list[int]], list[list[int]]]:
    """Fit a roughly equal physical extent per axis, then make it stride-divisible."""
    patch = list(median_shape)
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
    while True:
        strides, kernels = _patch_topology(patch, spacing)
        factors = [math.prod(axis) for axis in zip(*strides, strict=True)]
        aligned = [size - size % factor for size, factor in zip(patch, factors, strict=True)]
        if aligned == patch:
            return patch, strides, kernels
        patch = aligned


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


# 3D network planning


def _plan_3d(
    fingerprint: DatasetFingerprint,
    target_spacing: list[float],
    max_voxels: int = MAX_VOXELS_3D,
    gpu_gb: float = DEFAULT_GPU_GB,
    mixed_precision: bool = True,
    configuration: str = "3d_fullres",
) -> NetworkConfig:
    """Build a NetworkConfig for a 3D U-Net."""

    median_shape = _resampled_median_shape(fingerprint, target_spacing)
    patch_size, pool_kernels, conv_kernels = _plan_patch_topology(
        median_shape, target_spacing, max_voxels
    )
    n_pooling = len(pool_kernels)

    # Batch size
    batch_size = estimate_batch_size(
        patch_size=patch_size,
        n_modalities=len(fingerprint.modalities),
        base_filters=DEFAULT_BASE_FILTERS,
        n_pooling=n_pooling,
        target_gpu_memory_gb=gpu_gb,
        mixed_precision=mixed_precision,
    )

    return NetworkConfig(
        spatial_dims=3,
        patch_size=patch_size,
        batch_size=batch_size,
        n_pooling=n_pooling,
        base_filters=DEFAULT_BASE_FILTERS,
        max_filters=DEFAULT_MAX_FILTERS,
        kernel_size=conv_kernels[0],
        pool_op_kernel_sizes=pool_kernels,
        conv_kernel_sizes=conv_kernels,
        conv_per_stage=2,
        deep_supervision=True,
        n_classes=fingerprint.output_channels,
        n_modalities=len(fingerprint.modalities),
        output_activation=_resolve_output_activation(fingerprint.task_type),
        target_spacing=list(target_spacing),
    )


# 2D network planning


def _plan_2d(
    fingerprint: DatasetFingerprint,
    target_spacing: list[float],
    gpu_gb: float = DEFAULT_GPU_GB,
    mixed_precision: bool = True,
) -> NetworkConfig:
    """Build a NetworkConfig for a 2D U-Net (slices)."""

    median_shape_2d = _resampled_median_shape(fingerprint, target_spacing)[-2:]
    target_spacing_2d = target_spacing[-2:]
    patch_2d, pool_kernels, conv_kernels = _plan_patch_topology(
        median_shape_2d, target_spacing_2d, MAX_VOXELS_2D
    )
    n_pooling = len(pool_kernels)

    batch_size = estimate_2d_batch_size(
        patch_size=patch_2d,
        n_modalities=len(fingerprint.modalities),
        base_filters=DEFAULT_BASE_FILTERS,
        n_pooling=n_pooling,
        target_gpu_memory_gb=gpu_gb,
        mixed_precision=mixed_precision,
    )

    return NetworkConfig(
        spatial_dims=2,
        patch_size=patch_2d,
        batch_size=batch_size,
        n_pooling=n_pooling,
        base_filters=DEFAULT_BASE_FILTERS,
        max_filters=DEFAULT_MAX_FILTERS,
        kernel_size=conv_kernels[0],
        pool_op_kernel_sizes=pool_kernels,
        conv_kernel_sizes=conv_kernels,
        conv_per_stage=2,
        deep_supervision=True,
        n_classes=fingerprint.output_channels,
        n_modalities=len(fingerprint.modalities),
        output_activation=_resolve_output_activation(fingerprint.task_type),
        target_spacing=list(target_spacing_2d),
    )


# Normalization scheme selection


def _select_normalization_schemes(fingerprint: DatasetFingerprint) -> list[str]:
    """
    Choose the normalization scheme per modality.
      - CT modalities → 'ct' (global clip + z-score)
      - Everything else → 'z_score' (per-case foreground z-score)
    """
    schemes = []
    for mod in fingerprint.modalities:
        if "ct" in mod.lower():
            schemes.append("ct")
        else:
            schemes.append("z_score")
    return schemes


# Main planner


class nnUNetPlanner:
    """
    Produces a :class:`~nnunet_keras.utils.config.nnUNetPlan` from a
    :class:`~nnunet_keras.utils.config.DatasetFingerprint`.

    Usage
    -----
    ::

        planner = nnUNetPlanner(fingerprint)
        plan = planner.plan()
        plan.to_json("nnunet_plans.json")
    """

    def __init__(
        self,
        fingerprint: DatasetFingerprint,
        gpu_memory_gb: float = DEFAULT_GPU_GB,
        mixed_precision: bool = True,
        *,
        image_resampling: str = "linear",
    ) -> None:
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
        """Run the full planning pipeline."""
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

        plan_3d_fullres = None
        plan_3d_lowres = None
        plan_2d = None
        use_cascade = False

        # Cascade decision
        if fp.spatial_dims == 2:
            plan_2d = _plan_2d(
                fp,
                target_spacing,
                gpu_gb=self.gpu_gb,
                mixed_precision=self.mixed_precision,
            )
            network_type = "2d"
        else:
            plan_3d_fullres = _plan_3d(
                fp,
                target_spacing,
                max_voxels=MAX_VOXELS_3D,
                gpu_gb=self.gpu_gb,
                mixed_precision=self.mixed_precision,
                configuration="3d_fullres",
            )
            median_shape_3d = _resampled_median_shape(fp, target_spacing)
            resampled_volume = int(np.prod(median_shape_3d))
            use_cascade = resampled_volume > CASCADE_VOLUME_THRESHOLD

        # 3D low-res plan  (only if cascade)
        plan_3d_lowres = None
        if fp.spatial_dims != 2 and use_cascade:
            lowres_spacing = [s * 2.0 for s in target_spacing]  # 2× coarser
            plan_3d_lowres = _plan_3d(
                fp,
                lowres_spacing,
                max_voxels=MAX_VOXELS_3D_LOWRES,
                gpu_gb=self.gpu_gb,
                mixed_precision=self.mixed_precision,
                configuration="3d_lowres",
            )

        # 2D plan
        if fp.spatial_dims != 2:
            plan_2d = _plan_2d(
                fp,
                target_spacing,
                gpu_gb=self.gpu_gb,
                mixed_precision=self.mixed_precision,
            )

        # For slice training, still count all voxels in the source volumes.
        for config, spacing in (
            (plan_2d, target_spacing),
            (plan_3d_fullres, target_spacing),
            (plan_3d_lowres, plan_3d_lowres.target_spacing if plan_3d_lowres else target_spacing),
        ):
            if config is not None:
                _cap_batch_coverage(config, fp, spacing)

        # Normalization schemes
        norm_schemes = _select_normalization_schemes(fp)

        # Determine default network type
        if fp.spatial_dims == 2:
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
            plan_3d_fullres=plan_3d_fullres,
            plan_3d_lowres=plan_3d_lowres,
            plan_2d=plan_2d,
            use_cascade=use_cascade,
            normalization_schemes=norm_schemes,
            task_type=fp.task_type,
            ignore_class_ids=fp.ignore_class_ids,
            target_class_ids=fp.target_class_ids,
            output_channels=fp.output_channels,
        )

        if output_path is not None:
            plan.to_json(output_path)

        return plan


class nnUNetPlannerResEncM(nnUNetPlanner):
    """
    Planner configured for Medium-scale Residual Encoders.
    Follows nnU-Net official naming convention for scaling up standard configurations.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # TODO: Implement ResEncM-specific architecture modifications
        # (e.g., increased base_filters, different max_filters)


class nnUNetPlannerResEncL(nnUNetPlanner):
    """
    Planner configured for Large-scale Residual Encoders.
    Follows nnU-Net official naming convention for scaling up standard configurations.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # TODO: Implement ResEncL-specific architecture modifications
        # (e.g., larger base_filters, more decoder heads)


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
    config: NetworkConfig, fingerprint: DatasetFingerprint, target_spacing: list[float]
) -> None:
    """Limit a batch to about 5% of the resampled dataset, with a minimum of two."""
    if fingerprint.n_cases < 1:
        return
    median_shape = _resampled_median_shape(fingerprint, target_spacing)
    dataset_voxels = fingerprint.n_cases * math.prod(median_shape)
    coverage_limit = round(0.05 * dataset_voxels / math.prod(config.patch_size))
    config.batch_size = max(2, min(config.batch_size, coverage_limit))


# Expose helper for patch_size_planner (avoid circular import)
def compute_new_shape_after_resample(
    original_shape: Sequence[int],
    original_spacing: Sequence[float],
    target_spacing: Sequence[float],
) -> list[int]:
    factors = compute_zoom_factors(original_spacing, target_spacing)
    return [max(1, int(round(s * f))) for s, f in zip(original_shape, factors, strict=True)]
