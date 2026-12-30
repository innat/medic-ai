"""nnU-Net-specific spatial sampling policies."""

from typing import Any, Sequence

from keras import ops

from medicai.transforms.random.affine import _sample_batched_coordinates

from .center_crop import patch_crop_start


def center_window(source: Sequence[int], target: Sequence[int]) -> tuple[slice, ...]:
    if len(source) != len(target) or any(not 0 < out <= size for size, out in zip(source, target)):
        raise ValueError("The output patch must fit the source grid and have the same rank.")
    starts = [patch_crop_start(size, out) for size, out in zip(source, target)]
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
