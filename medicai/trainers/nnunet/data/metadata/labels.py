"""Categorical label conventions shared by nnU-Net data stages."""

from collections.abc import Collection, Sequence

import numpy as np


def _padding_label_id(ignore_class_ids: Collection[int]) -> int:
    """Reserve a negative ID for spatial padding, not a user-defined ignore ID."""
    padding = -1  # Source classes are non-negative, but ignore IDs can be signed.
    while padding in ignore_class_ids:
        padding -= 1
    return padding


def _encode_regions(
    labels: np.ndarray,
    regions: Sequence[Sequence[int]],
    ignore_class_ids: Collection[int],
) -> np.ndarray:
    """Create channel-last memberships and append validity when IDs are ignored."""
    targets = [np.isin(labels, region) for region in regions]
    if ignore_class_ids:
        valid = ~np.isin(labels, tuple(ignore_class_ids))
        for target in targets:
            target &= valid
        targets.append(valid)
    return np.stack(targets, axis=-1)


def _collect_annotated_locations(
    labels: np.ndarray, ignore_class_ids: Collection[int]
) -> np.ndarray:
    """Sample flat indices of non-ignored voxels, including valid background."""
    locations = np.flatnonzero(~np.isin(labels, tuple(ignore_class_ids)))
    # Keep all of small maps, otherwise at least 10,000 voxels or 1%, whichever is larger.
    count = min(locations.size, max(10_000, (locations.size + 99) // 100))
    if count < locations.size:
        locations = np.random.default_rng(1234).choice(locations, size=count, replace=False)
    dtype = np.int32 if labels.size - 1 <= np.iinfo(np.int32).max else np.int64
    return locations.astype(dtype, copy=False)
