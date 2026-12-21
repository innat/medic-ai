"""nnU-Net-specific spatial sampling policies."""

from typing import Any, Sequence

from keras import ops

from medicai.transforms import RandomAffine
from medicai.transforms.random.affine import centered_affine_matrix, invert_affine_matrix
from medicai.transforms.random.random_affine import _rotation_2d, _rotation_3d


class _SynchronizedScaleAffine(RandomAffine):
    """Sample one output-to-input scale and reuse the standard affine warp."""

    def __init__(
        self,
        *,
        scale_range: tuple[float, float],
        scale_axes: tuple[str, ...],
        **kwargs: Any,
    ) -> None:
        self._grid_scale_range = scale_range
        self._scale_axes = scale_axes
        low, high = scale_range
        # RandomAffine uses these forward offsets to select its in-plane fast path.
        super().__init__(
            scale_factor={axis: (1.0 / high - 1.0, 1.0 / low - 1.0) for axis in scale_axes},
            prob=1.0,
            **kwargs,
        )

    def _draw(self, bounds: tuple[float, float], batch_size: int) -> Any:
        low, high = bounds
        if low == high:
            return ops.full((batch_size,), low, dtype="float32")
        return self.random_uniform(shape=(batch_size,), minval=low, maxval=high)

    def _matrices(self, spatial_shape: Sequence[int], batch_size: int) -> tuple[Any, Any, bool]:
        angles = [self._draw(bounds, batch_size) for bounds in self.rotation_ranges.values()]
        rotation = (
            _rotation_2d(angles[0])
            if self.layout_info.spatial_rank == 2
            else _rotation_3d(ops.stack(angles, axis=-1))
        )
        # Keep MedicAI's rotation convention; the scale acts on the sampling grid.
        scale = self._draw(self._grid_scale_range, batch_size)
        factors = ops.stack(
            [
                scale if axis in self._scale_axes else ops.ones_like(scale)
                for axis in self.scale_ranges
            ],
            axis=-1,
        )
        linear = ops.transpose(rotation, (0, 2, 1)) * factors[:, None, :]
        sampling = centered_affine_matrix(linear, spatial_shape)
        return invert_affine_matrix(sampling), sampling, True
