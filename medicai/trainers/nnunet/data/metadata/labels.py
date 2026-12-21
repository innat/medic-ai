"""Conversion from categorical segmentation IDs to overlapping regions."""

from collections.abc import Collection, Sequence

import numpy as np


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
