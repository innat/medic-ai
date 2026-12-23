"""nnU-Net-specific spatial sampling policies."""

from typing import Any, Mapping, Sequence

from keras import ops

from medicai.transforms import RandomAffine
from medicai.transforms.random.affine import centered_affine_matrix, invert_affine_matrix
from medicai.transforms.random.random_affine import _rotation_2d, _rotation_3d


def _warp_categorical_patch(
    labels: Any,
    matrix: Any,
    class_ids: tuple[int, ...],
    fill_id: int,
    *,
    output_window: tuple[slice, ...] | None = None,
) -> Any:
    """Warp label memberships on the full grid or a window in that grid."""
    rank = len(labels.shape)
    axes = (
        [ops.arange(size, dtype="float32") for size in labels.shape]
        if output_window is None
        else [ops.arange(window.start, window.stop, dtype="float32") for window in output_window]
    )
    grid = ops.stack(ops.meshgrid(*axes, indexing="ij"), axis=-1)
    coordinates = ops.einsum("...j,ij->...i", grid, matrix[:rank, :rank]) + matrix[:rank, rank]
    coordinates = ops.moveaxis(coordinates, -1, 0)
    values = ops.convert_to_tensor(class_ids, dtype=ops.dtype(labels))
    nearest = ops.image.map_coordinates(
        labels, ops.round(coordinates), order=0, fill_mode="constant", fill_value=fill_id
    )

    def score_for(label_id: Any) -> Any:
        membership = ops.cast(labels == label_id, "float32")
        outside = ops.cast(label_id == fill_id, "float32")
        # Shift the padding membership so the sampler can use a constant zero fill.
        score = (
            ops.image.map_coordinates(
                membership - outside, coordinates, order=1, fill_mode="constant", fill_value=0.0
            )
            + outside
        )
        # Match the upstream score precision used for near-ties.
        return ops.cast(ops.cast(score * 1000.0, "float16"), "float32")

    if len(class_ids) == 2:
        # The two memberships are complementary, including outside the patch.
        score = score_for(values[1])
        return ops.where(score == 500.0, nearest, ops.where(score > 500.0, values[1], values[0]))

    def vote(index: int, state: tuple[Any, Any]) -> tuple[Any, Any]:
        best, winner = state
        label_id = values[index]
        score = score_for(label_id)
        preferred = (label_id == nearest) | ((winner != nearest) & (label_id < winner))
        take = (score > best) | ((score == best) & preferred)
        return ops.maximum(score, best), ops.where(take, label_id, winner)

    best = ops.zeros_like(nearest, dtype="float32")
    _, winner = ops.fori_loop(0, len(class_ids), vote, (best, nearest))
    return winner


class _LabelAwareAffine(RandomAffine):
    """Use membership voting for configured categorical keys only."""

    def __init__(self, *, categorical_ids: Mapping[str, tuple[int, ...]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._categorical_ids = {
            key: tuple(sorted(set(ids) | {int(self.fill_value[key])}))
            for key, ids in categorical_ids.items()
        }

    def _apply_tensor(self, tensor: Any, key: str, matrix: Any) -> Any:
        if key not in self._categorical_ids:
            return super()._apply_tensor(tensor, key, matrix)
        # The trainer's transforms receive a single channel-last patch.
        return _warp_categorical_patch(
            tensor[..., 0], matrix[0], self._categorical_ids[key], int(self.fill_value[key])
        )[..., None]


class _SynchronizedScaleAffine(_LabelAwareAffine):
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
