"""Source-space geometry carried by nnU-Net probability archives and reports."""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class _ArrayGeometry:
    spatial_layout: str
    spacing: tuple[float, ...]

    @property
    def canonical_order(self) -> tuple[int, ...]:
        """Indices for converting canonical spatial arrays back to source layout."""
        axes = "HW" if len(self.spacing) == 2 else "DHW"
        return tuple(axes.index(axis) for axis in self.spatial_layout)

    @classmethod
    def from_metadata(cls, layout: Any, spacing: Any) -> "_ArrayGeometry":
        """Validate a declared 2D or 3D layout and its source-ordered spacing."""
        layout_value = np.asarray(layout)
        values = np.asarray(spacing)
        layout = layout_value.item() if layout_value.ndim == 0 else None
        if (
            not isinstance(layout, str)
            or len(layout) not in (2, 3)
            or sorted(layout) != (list("HW") if len(layout) == 2 else list("DHW"))
            or values.shape != (len(layout),)
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
            or np.any(values <= 0)
        ):
            raise ValueError("Array geometry requires a valid spatial layout and positive spacing.")
        return cls(layout, tuple(float(value) for value in values))

    def to_dict(self) -> dict[str, Any]:
        """Store source-ordered geometry in a JSON report or NPZ archive."""
        return {"spatial_layout": self.spatial_layout, "spacing": list(self.spacing)}


_Geometry = np.ndarray | _ArrayGeometry


def _same_geometry(shape, geometry: _Geometry, expected_shape, expected: _Geometry) -> bool:
    if shape != expected_shape:
        return False
    if isinstance(geometry, _ArrayGeometry) and isinstance(expected, _ArrayGeometry):
        return geometry.spatial_layout == expected.spatial_layout and bool(
            np.allclose(geometry.spacing, expected.spacing, rtol=1e-5, atol=1e-5)
        )
    if isinstance(geometry, np.ndarray) and isinstance(expected, np.ndarray):
        return geometry.shape == expected.shape == (4, 4) and bool(
            np.allclose(geometry, expected, rtol=1e-5, atol=1e-5)
        )
    return False
