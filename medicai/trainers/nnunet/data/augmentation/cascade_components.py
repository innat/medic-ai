"""Backend-portable connected-component removal for cascade priors."""

import math
from typing import Any, Sequence

import keras
from keras import ops, random

from medicai.transforms import RandomTransform, TensorBundle


def _component_roots(mask: Any) -> Any:
    """Label 26-connected components by their lowest flat index; background is size."""
    shape = tuple(int(dim) for dim in mask.shape)
    size = math.prod(shape)
    if size > 2**24 and keras.config.backend() == "torch":
        # Keras' Torch segment reduction uses float32 internally for integer data.
        raise ValueError("Torch cascade component labeling supports patches up to 2**24 voxels.")
    indices = ops.arange(size + 1, dtype="int32")
    foreground = ops.reshape(mask, (-1,))
    initial = ops.where(foreground, indices[:-1], size)

    def merge(roots: Any, _: Any) -> tuple[Any, Any]:
        neighbors = ops.reshape(roots, shape)
        # Three one-axis minima give the full 3 x 3 x 3 neighborhood.
        for axis in range(3):
            pad = [(0, 0)] * 3
            pad[axis] = (1, 1)
            padded = ops.pad(neighbors, pad, constant_values=size)
            start = [0, 0, 0]
            before = ops.slice(padded, start, shape)
            start[axis] = 2
            after = ops.slice(padded, start, shape)
            neighbors = ops.minimum(neighbors, ops.minimum(before, after))

        # Hook adjacent provisional components together. Do not send every
        # background voxel to the same segment; each is its own no-op group.
        groups = ops.where(foreground, roots, indices[:-1])
        candidates = ops.where(foreground, ops.reshape(neighbors, (-1,)), size)
        nearest = ops.segment_min(candidates, groups, size + 1)
        # Some backends cast the empty-segment infinity to a negative integer.
        links = ops.minimum(ops.where(nearest < 0, size, nearest), indices)

        def jump(parents: Any, _: Any) -> tuple[Any, Any]:
            compressed = ops.take(parents, parents)
            return compressed, ops.any(compressed != parents)

        # Every nontrivial link decreases its index, so pointer jumping terminates.
        parents, _ = ops.while_loop(
            lambda _, changed: changed, jump, (links, ops.convert_to_tensor(True))
        )
        merged = ops.take(parents, roots)
        return merged, ops.any(merged != roots)

    roots, _ = ops.while_loop(
        lambda _, changed: changed, merge, (initial, ops.convert_to_tensor(True))
    )
    return ops.reshape(roots, shape)


def _sample_small_component(mask: Any, draw: Any) -> Any:
    """Select at most one component strictly below 15% of the patch volume."""
    shape = tuple(int(dim) for dim in mask.shape)
    size = math.prod(shape)
    roots = ops.reshape(_component_roots(mask), (-1,))
    foreground = ops.reshape(mask, (-1,))
    groups = ops.where(foreground, roots, ops.arange(size, dtype="int32"))
    counts = ops.segment_sum(ops.cast(foreground, "int32"), groups, size + 1)
    # The integer bound preserves the strict cutoff even when 0.15 * size is integral.
    eligible = (counts > 0) & (counts <= (3 * size - 1) // 20)
    ranks = ops.cumsum(ops.cast(eligible, "int32"))
    rank = ops.cast(draw * ops.cast(ranks[-1], "float32"), "int32") + 1
    selected = eligible & (ranks == rank)
    return ops.reshape(ops.take(selected, roots), shape)


class _RandomCascadeComponentRemoval(RandomTransform):
    """Clear one eligible component per selected prior class, without relabeling."""

    def __init__(
        self,
        foreground_ids: Sequence[int],
        *,
        prob: float = 0.2,
        channel_prob: float = 0.5,
        seed: int | None = None,
    ) -> None:
        super().__init__(prob=prob, seed=seed)
        self.foreground_ids = tuple(foreground_ids)
        self.channel_prob = channel_prob

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        prior = bundle["previous_stage"][..., 0]
        ids = ops.convert_to_tensor(self.foreground_ids, dtype=ops.dtype(prior))
        count = len(self.foreground_ids)
        order = random.shuffle(ids, seed=self.seed_generator)
        active = self.random_uniform(shape=(count,)) < self.channel_prob
        draws = self.random_uniform(shape=(count,))

        def remove(index: Any, labels: Any) -> Any:
            mask = labels == order[index]

            def clear() -> Any:
                return ops.where(_sample_small_component(mask, draws[index]), 0, labels)

            return ops.cond(active[index] & ops.any(mask), clear, lambda: labels)

        prior = ops.cond(
            self.sample_should_apply(),
            lambda: ops.fori_loop(0, count, remove, prior),
            lambda: prior,
        )
        bundle.data["previous_stage"] = prior[..., None]
        return bundle
