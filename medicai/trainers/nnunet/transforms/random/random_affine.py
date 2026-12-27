"""nnU-Net random affine variants for aligned image and label patches."""

from typing import Any, Mapping, Sequence

from keras import ops

from medicai.transforms import RandomAffine, RandomChoice, TensorBundle
from medicai.transforms.base import _collect_seed_variables
from medicai.transforms.random.affine import centered_affine_matrix, invert_affine_matrix
from medicai.transforms.random.random_affine import _rotation_2d, _rotation_3d

from ..spatial.affine import center_window, sample_volume_window, warp_categorical_patch
from ..spatial.jax_spatial import shared_neighbor_vote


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
