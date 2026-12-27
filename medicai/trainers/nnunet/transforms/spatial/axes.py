"""Axis policies shared by training patches and prediction."""

from collections.abc import Sequence
from numbers import Integral


def dummy_2d_axes(patch_size: Sequence[int], spacing: Sequence[float] | None) -> tuple[int, ...]:
    if len(patch_size) != 3:
        return ()
    # The planner puts the coarse axis first unless a custom plan reorders it.
    coarse = 0 if spacing is None else max(range(3), key=spacing.__getitem__)
    return (coarse,) if max(patch_size) / patch_size[coarse] > 3.0 else ()


def validate_mirror_axes(axes, spatial_rank: int) -> tuple[int, ...]:
    if (
        not isinstance(axes, (tuple, list))
        or any(
            isinstance(axis, bool) or not isinstance(axis, Integral) or not 0 <= axis < spatial_rank
            for axis in axes
        )
        or len(set(axes)) != len(axes)
    ):
        raise ValueError(f"Expected distinct mirror axes in [0, {spatial_rank - 1}], got {axes!r}.")
    return tuple(int(axis) for axis in axes)
