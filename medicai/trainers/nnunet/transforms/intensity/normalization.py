"""Modality-specific intensity normalization for nnU-Net cases."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.ndimage import binary_fill_holes

from medicai.trainers.nnunet.utils.config import (
    _LEGACY_NORMALIZATION_VERSION,
    validate_normalization_version,
)


def is_ct_modality(name: str) -> bool:
    """Match the upstream CT channel name without classifying OCT as CT."""
    return name.casefold() == "ct"


def compute_normalization_mask(image: np.ndarray, version: int) -> np.ndarray:
    """Build the shared spatial mask from a cropped HWC or DHWC image."""
    mask = np.any(image != 0, axis=-1)
    return mask if version == _LEGACY_NORMALIZATION_VERSION else binary_fill_holes(mask)


class BaseNormalizer(ABC):
    """Abstract base for all intensity normalizers."""

    @abstractmethod
    def normalize(self, image, **kwargs):  # pragma: no cover
        """Normalize a single-modality image array [D, H, W] or [H, W]."""

    def __call__(self, image, **kwargs):
        return self.normalize(image, **kwargs)

    @property
    @abstractmethod
    def name(self):  # pragma: no cover
        ...


class CTNormalizer(BaseNormalizer):
    """
    CT-specific normalization following nnU-Net:
      1. Clip intensities to [global_p00_5, global_p99_5] computed from the
         entire training dataset (provided via *stats*).
      2. Z-score using the global mean and std of the unclipped foreground samples.

    Parameters
    ----------
    stats : dict with keys 'mean', 'std', 'percentile_00_5', 'percentile_99_5'
    """

    def __init__(self, stats):
        self.clip_min = float(stats["percentile_00_5"])
        self.clip_max = float(stats["percentile_99_5"])
        self.mean = float(stats["mean"])
        self.std = max(float(stats["std"]), 1e-8)

    @property
    def name(self):
        return "ct"

    def normalize(self, image, **kwargs):
        image = image.astype(np.float32)
        image = np.clip(image, self.clip_min, self.clip_max)
        image = (image - self.mean) / self.std
        return image


class MRINormalizer(BaseNormalizer):
    """Per-case Z-score normalization over the whole crop or a shared mask.

    The original recipe used nonzero-only statistics when unmasked and
    transformed exterior voxels when masked. Old plans retain that behavior.
    """

    def __init__(
        self,
        nonzero_only: bool = True,
        use_mask_for_norm: bool = False,
        normalization_version: int = _LEGACY_NORMALIZATION_VERSION,
    ) -> None:
        self.nonzero_only = nonzero_only
        self.use_mask_for_norm = use_mask_for_norm
        self.normalization_version = validate_normalization_version(normalization_version)

    @property
    def name(self) -> str:
        return "z_score"

    def normalize(
        self, image: np.ndarray, mask: np.ndarray | None = None, **kwargs: Any
    ) -> np.ndarray:
        """Normalize one channel on the cropped grid.

        Args:
            image: Cropped intensity array of shape ``(H, W)`` or ``(D, H, W)``.
            mask: Optional boolean mask shared by all channels, with the same shape as ``image``.

        Returns:
            A float32 array with the original shape. An empty mask leaves it unchanged.
        """
        image = image.astype(np.float32)

        if self.normalization_version != _LEGACY_NORMALIZATION_VERSION:
            if not self.use_mask_for_norm:
                return (image - image.mean()) / max(float(image.std()), 1e-8)
            if mask is None:
                raise ValueError("Masked MRI normalization requires a shared image mask.")
            foreground = image[mask]
            if foreground.size:
                image[mask] = (foreground - foreground.mean()) / max(float(foreground.std()), 1e-8)
            return image

        if self.nonzero_only:
            if mask is not None:
                fg = image[mask > 0]
            else:
                fg = image[image != 0]

            if fg.size == 0:
                return image  # all-zero image: leave as-is

            mean = float(fg.mean())
            std = max(float(fg.std()), 1e-8)
        else:
            mean = float(image.mean())
            std = max(float(image.std()), 1e-8)

        image = (image - mean) / std
        return image


class NoNormalizer(BaseNormalizer):
    """Pass-through normalizer for data that is already normalised."""

    @property
    def name(self):
        return "none"

    def normalize(self, image, **kwargs):
        return image.astype(np.float32)


NORMALIZER_REGISTRY = {
    "ct": CTNormalizer,
    "z_score": MRINormalizer,
    "none": NoNormalizer,
}


def get_normalizer(
    scheme: str,
    stats: Mapping[str, float] | None = None,
    use_mask_for_norm: bool = False,
    normalization_version: int = _LEGACY_NORMALIZATION_VERSION,
) -> BaseNormalizer:
    """Instantiate the planned normalizer for one modality.

    Args:
        scheme: ``"ct"``, ``"z_score"``, or ``"none"``.
        stats: Global dataset statistics, required for ``"ct"``.
        use_mask_for_norm: Whether Z-score uses the shared image mask.
        normalization_version: Intensity recipe recorded by the nnU-Net plan.

    Returns:
        A callable normalizer for an ``(H, W)`` or ``(D, H, W)`` channel.
    """
    scheme = scheme.lower()
    if scheme not in NORMALIZER_REGISTRY:
        raise ValueError(
            f"Unknown normalization scheme '{scheme}'. " f"Choose from: {list(NORMALIZER_REGISTRY)}"
        )
    cls = NORMALIZER_REGISTRY[scheme]
    if scheme == "ct":
        if stats is None:
            raise ValueError("CT normalizer requires 'stats' dict.")
        return cls(stats)
    if scheme == "z_score":
        return cls(use_mask_for_norm=use_mask_for_norm, normalization_version=normalization_version)
    return cls()


def compute_intensity_stats(
    images,
    percentile_lo=0.5,
    percentile_hi=99.5,
    nonzero_only=False,
):
    """
    Compute pooled intensity statistics from a list of images.

    Returns keys: mean, std, min, max, percentile_00_5, percentile_99_5
    """
    voxels_list = []
    for img in images:
        flat = img.astype(np.float32).ravel()
        if nonzero_only:
            flat = flat[flat != 0]
        voxels_list.append(flat)

    if not voxels_list:
        return {}

    all_voxels = np.concatenate(voxels_list, axis=0)

    if all_voxels.size == 0:
        return {}

    return {
        "mean": float(all_voxels.mean()),
        "std": float(all_voxels.std()),
        "min": float(all_voxels.min()),
        "max": float(all_voxels.max()),
        "percentile_00_5": float(np.percentile(all_voxels, percentile_lo)),
        "percentile_99_5": float(np.percentile(all_voxels, percentile_hi)),
    }
