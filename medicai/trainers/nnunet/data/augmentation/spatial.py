"""nnU-Net-specific spatial sampling policies."""

from typing import Any, Mapping, Sequence

from keras import ops

from medicai.transforms import RandomAffine, RandomChoice
from medicai.transforms.base import _collect_seed_variables
from medicai.transforms.random.affine import (
    _sample_batched_coordinates,
    centered_affine_matrix,
    invert_affine_matrix,
)
from medicai.transforms.random.random_affine import _rotation_2d, _rotation_3d
from medicai.transforms.tensor_bundle import TensorBundle

from .jax_spatial import shared_neighbor_vote


def dummy_2d_axes(patch_size: Sequence[int], spacing: Sequence[float] | None) -> tuple[int, ...]:
    if len(patch_size) != 3:
        return ()
    # The planner puts the coarse axis first unless a custom plan reorders it.
    coarse = 0 if spacing is None else max(range(3), key=spacing.__getitem__)
    return (coarse,) if max(patch_size) / patch_size[coarse] > 3.0 else ()


def center_window(source: Sequence[int], target: Sequence[int]) -> tuple[slice, ...]:
    if len(source) != len(target) or any(not 0 < out <= size for size, out in zip(source, target)):
        raise ValueError("The output patch must fit the source grid and have the same rank.")
    starts = [(size - out) // 2 for size, out in zip(source, target)]
    return tuple(slice(start, start + size) for start, size in zip(starts, target))


def sample_volume_window(
    value: Any,
    matrix: Any,
    window: tuple[slice, ...],
    interpolation: str,
    fill_mode: str,
    fill_value: float,
) -> Any:
    """Sample using original output indices and the full 3D source."""
    axes = [ops.cast(ops.arange(axis.start, axis.stop), matrix.dtype) for axis in window]
    grid = ops.stack(ops.meshgrid(*axes, indexing="ij"), axis=-1)[None]
    homogeneous = ops.concatenate((grid, ops.ones_like(grid[..., :1])), axis=-1)
    coordinates = ops.einsum("bij,bdhwj->bdhwi", matrix, homogeneous)[..., :3]
    return ops.cast(
        _sample_batched_coordinates(
            ops.cast(value[None], "float32"), coordinates, interpolation, fill_mode, fill_value
        )[0],
        value.dtype,
    )


def warp_categorical_patch(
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


class LabelAwareAffine(RandomAffine):
    """Use membership voting for configured categorical keys only."""

    def __init__(self, *, categorical_ids: Mapping[str, tuple[int, ...]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._categorical_ids = {
            key: tuple(sorted(set(ids) | {int(self.fill_value[key])}))
            for key, ids in categorical_ids.items()
        }
        self._output_size: tuple[int, ...] | None = None
        self._shared_neighbor_vote = False

    def _apply_tensor(self, tensor: Any, key: str, matrix: Any) -> Any:
        window = (
            center_window(tensor.shape[:-1], self._output_size)
            if self._output_size is not None
            else None
        )
        if key not in self._categorical_ids:
            if window is not None:
                return sample_volume_window(
                    tensor,
                    matrix,
                    window,
                    self.interpolation[key],
                    self.fill_mode[key],
                    self.fill_value[key],
                )
            return super()._apply_tensor(tensor, key, matrix)
        # The opt-in JAX path reuses neighbor samples across label votes for the
        # center window. Otherwise use the portable Keras membership warp.
        vote = (
            shared_neighbor_vote
            if self._shared_neighbor_vote and key == "label" and window is not None
            else warp_categorical_patch
        )
        # The trainer's transforms receive a single channel-last patch.
        return vote(
            tensor[..., 0],
            matrix[0],
            self._categorical_ids[key],
            int(self.fill_value[key]),
            output_window=window,
        )[..., None]


class CenterAffineChoice(RandomChoice):
    """Select one spatial affine or crop directly when it is skipped."""

    def __init__(self, *, output_size: tuple[int, ...], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if (self.min_choices, self.max_choices) != (1, 1):
            raise ValueError("A center-output choice can apply only one affine.")
        self._output_size = output_size

    @property
    def invertible(self) -> bool:
        """Return false because the output window discards source voxels."""
        return False

    def _crop(self, tensor: Any) -> Any:
        return tensor[center_window(tensor.shape[:-1], self._output_size)]

    def apply_with_params(self, bundle: TensorBundle, params: Mapping[str, Any]) -> TensorBundle:
        result = super().apply_with_params(bundle, params)
        if not params["selected_indices"]:
            result.data = {key: self._crop(value) for key, value in result.data.items()}
        return result

    def _apply_graph_choice(self, bundle: TensorBundle, should_apply: Any = None) -> TensorBundle:
        keys = tuple(bundle.data)
        if should_apply is None:
            should_apply = self.sample_should_apply()
        permutation = self._sample_permutation_graph()
        count = self._sample_num_choices()
        variables = _collect_seed_variables(self.transforms)
        values = tuple(variable.value for variable in variables)
        inputs = tuple(bundle.data[key] for key in keys)

        def apply():
            return self._apply_graph_step(
                inputs, 0, permutation, keys, bundle.meta, variables, values
            )

        def skip():
            return tuple(self._crop(value) for value in inputs), values

        outputs, seeds = ops.cond(ops.logical_and(should_apply, count > 0), apply, skip)
        for variable, seed in zip(variables, seeds, strict=True):
            variable.assign(seed)
        bundle.data = dict(zip(keys, outputs, strict=True))
        return bundle


class SynchronizedScaleAffine(LabelAwareAffine):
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
