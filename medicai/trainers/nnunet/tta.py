"""Resolve named test-time augmentations into invertible tile views."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import isclose, isfinite
from typing import Any

from keras import ops

from medicai.trainers.nnunet.transforms.spatial.axes import validate_mirror_axes
from medicai.trainers.nnunet.utils.config import NetworkConfig

DEFAULT_TTA = ("mirror",)
SUPPORTED_TTA = ("mirror", "rot90")


def normalize_tta(names: Sequence[str]) -> tuple[str, ...]:
    """Validate a sequence of TTA names and return their canonical order."""
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise ValueError('tta must be a sequence, such as ["mirror"] or [].')
    if any(not isinstance(name, str) or name not in SUPPORTED_TTA for name in names):
        raise ValueError(f"Unknown tta option in {names!r}; expected 'mirror' or 'rot90'.")
    return tuple(name for name in SUPPORTED_TTA if name in names)


@dataclass(frozen=True)
class TTAView:
    """Represent a batch-channel-preserving spatial permutation and flips."""

    swap_hw: bool = False
    flip_axes: tuple[int, ...] = ()

    def _transpose(self, x: Any) -> Any:
        if not self.swap_hw:
            return x
        axes = list(range(len(x.shape)))
        axes[-3], axes[-2] = axes[-2], axes[-3]
        return ops.transpose(x, axes)

    def apply(self, x: Any) -> Any:
        """Transform a channel-last tile batch of shape BHWC or BDHWC."""
        x = self._transpose(x)
        return ops.flip(x, axis=self.flip_axes) if self.flip_axes else x

    def inverse(self, x: Any) -> Any:
        """Map a spatial score batch back to the original tile orientation."""
        x = ops.flip(x, axis=self.flip_axes) if self.flip_axes else x
        return self._transpose(x)


@dataclass(frozen=True)
class TTAConfig:
    """Resolved test-time policy for one checkpoint and planned patch geometry."""

    names: tuple[str, ...]
    mirror_axes: tuple[int, ...]
    views: tuple[TTAView, ...]

    @classmethod
    def resolve(cls, names: Sequence[str], network: NetworkConfig, provenance: dict) -> "TTAConfig":
        """Build unique views, using checkpoint axes and planned H/W spacing."""
        names = normalize_tta(names)
        rank = network.spatial_dims
        mirror_axes = ()
        if "mirror" in names:
            axes = provenance.get("run_metadata", {}).get("inference_mirror_axes")
            if axes is not None:
                mirror_axes = validate_mirror_axes(axes, rank)

        tensor_axes = tuple(axis + 1 for axis in mirror_axes)
        flips = tuple(
            group
            for size in range(len(tensor_axes) + 1)
            for group in combinations(tensor_axes, size)
        )
        rotations = (TTAView(),)
        if "rot90" in names:
            if network.patch_size[-2] != network.patch_size[-1]:
                raise ValueError("rot90 TTA requires a square planned H/W patch.")
            spacing = network.target_spacing
            if (
                spacing is None
                or len(spacing) != rank
                or not all(isfinite(value) and value > 0 for value in spacing[-2:])
                or not isclose(*spacing[-2:], rel_tol=0.05)
            ):
                raise ValueError("rot90 TTA requires planned H/W voxel spacing within 5%.")

            h, w = rank - 1, rank
            rotations += (TTAView(True, (h,)), TTAView(False, (h, w)), TTAView(True, (w,)))

        # A 180-degree turn is also a flip of both in-plane axes. A signed
        # permutation lets us collapse duplicates before running any model calls.
        views = dict.fromkeys(
            TTAView(rotation.swap_hw, tuple(sorted(set(rotation.flip_axes) ^ set(group))))
            for rotation in rotations
            for group in flips
        )
        return cls(names, mirror_axes, tuple(views))


NO_TTA = TTAConfig((), (), (TTAView(),))
