"""Training-only spatial perturbations of hard cascade priors."""

import math
from typing import Any, Sequence

from keras import ops, random

from medicai.transforms import RandomTransform, TensorBundle

_DILATE, _ERODE, _OPEN, _CLOSE = range(4)


def _ball_dilate(mask: Any, diameter: Any, max_radius: int) -> Any:
    """Dilate by reducing squared distance along each axis of a discrete ball."""
    width = diameter - 1
    limit = ops.cast(width * width, "int32")
    distance = ops.where(mask, 0, limit + 1)
    shape = tuple(int(size) for size in mask.shape)
    for axis in range(len(shape)):
        pad = [(0, 0)] * len(shape)
        pad[axis] = (max_radius, max_radius)
        padded = ops.pad(distance, pad, constant_values=4 * max_radius**2 + 1)

        def accumulate(index: Any, nearest: Any) -> Any:
            start = [0] * len(shape)
            start[axis] = max_radius - width // 2 + index
            offset = 2 * index - width
            return ops.minimum(nearest, ops.slice(padded, start, shape) + offset * offset)

        # Doubled coordinates also represent even-sized balls without half-voxel rounding.
        distance = ops.fori_loop(0, diameter, accumulate, ops.full_like(distance, limit + 1))
    return distance <= limit


def _ball_morphology(mask: Any, radius: Any, max_radius: int, operation: Any) -> Any:
    """Apply a ball operation with neutral outside-patch values for each step."""
    # Upstream samples a float radius and places floor(2r + 1) points across each axis.
    diameter = ops.cast(2 * radius + 1, "int32")
    erode_first = (operation == _ERODE) | (operation == _OPEN)

    def step(value: Any, erode: Any) -> Any:
        return ops.logical_xor(
            _ball_dilate(ops.logical_xor(value, erode), diameter, max_radius), erode
        )

    first = step(mask, erode_first)
    return ops.cond(operation >= _OPEN, lambda: step(first, ~erode_first), lambda: first)


class _RandomCascadeMorphology(RandomTransform):
    """Perturb each selected foreground mask in shuffled order on a 3D prior."""

    def __init__(
        self,
        foreground_ids: Sequence[int],
        *,
        prob: float = 0.4,
        channel_prob: float = 0.5,
        radius_range: tuple[float, float] = (1.0, 8.0),
        seed: int | None = None,
    ) -> None:
        super().__init__(prob=prob, seed=seed)
        self.foreground_ids = tuple(foreground_ids)
        self.channel_prob = channel_prob
        self.radius_range = radius_range
        self.max_radius = math.ceil(radius_range[1])

    def apply(self, bundle: TensorBundle) -> TensorBundle:
        prior = bundle["previous_stage"][..., 0]
        ids = ops.convert_to_tensor(self.foreground_ids, dtype=ops.dtype(prior))
        count = len(self.foreground_ids)
        order = random.shuffle(ids, seed=self.seed_generator)
        active = self.random_uniform(shape=(count,)) < self.channel_prob
        operations = self.random_integers(shape=(count,), minval=0, maxval=4)
        low, high = self.radius_range
        radii = (
            ops.full((count,), low, dtype="float32")
            if low == high
            else self.random_uniform(shape=(count,), minval=low, maxval=high)
        )

        def perturb(index: Any, labels: Any) -> Any:
            label_id = order[index]
            mask = labels == label_id

            def apply_operation() -> Any:
                changed = _ball_morphology(mask, radii[index], self.max_radius, operations[index])
                # Newly acquired voxels belong only to this class; removals become background.
                return ops.where(changed, label_id, ops.where(mask, 0, labels))

            return ops.cond(active[index] & ops.any(mask), apply_operation, lambda: labels)

        prior = ops.cond(
            self.sample_should_apply(),
            lambda: ops.fori_loop(0, count, perturb, prior),
            lambda: prior,
        )
        bundle.data["previous_stage"] = prior[..., None]
        return bundle
