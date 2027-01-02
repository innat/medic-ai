"""Benchmark-only Keras loop for stitching a single 3D volume on the model device."""

from itertools import product
from typing import Any

import keras
import numpy as np
from keras import ops

from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor
from medicai.trainers.nnunet.inference.sliding_window import gaussian_tile_weights, window_starts
from medicai.utils.inference import extract_patches, merge_patches


def prepare_windows(
    image: np.ndarray,
    patch_size: tuple[int, int, int],
    *,
    overlap: float,
    mode: str,
    padding_mode: str,
    cval: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Prepare a DHWC volume with the production nnU-Net window grid and weights."""
    if image.ndim != 4 or len(patch_size) != 3:
        raise ValueError("This benchmark needs a single DHWC volume and a 3D patch size.")
    padded, info = extract_patches(
        image[None],
        patch_size,
        overlap=0,
        mode=mode,
        padding_mode=padding_mode,
        cval=cval,
        roi_weight_map=gaussian_tile_weights(patch_size) if mode == "gaussian" else None,
    )
    axes = [window_starts(n, p, overlap) for n, p in zip(info["padded_image_size"], patch_size)]
    info["slices"] = [
        tuple(slice(start, start + patch) for start, patch in zip(starts, patch_size))
        for starts in product(*axes)
    ]
    return padded, info


class KerasVolumeStitcher(keras.Model):
    """Compile an FP32 stitch on the model device for a fixed window grid.

    The input is either a padded `(1, D, H, W, C)` volume with a tile head or,
    for replay without a head, `(1, tiles, pD, pH, pW, classes)` scores.
    Returns cropped, blended `(1, D, H, W, classes)` scores.
    """

    def __init__(
        self,
        info: dict[str, Any],
        num_classes: int,
        head: FinalOutputPredictor | None = None,
        *,
        trace_only: bool = False,
    ) -> None:
        super().__init__(autocast=False)
        self.head = head
        self.trace_only = trace_only
        self.num_classes = num_classes
        self.patch_size = info["roi_size"]
        self.padded_size = info["padded_image_size"]
        self.original_size = info["original_image_size"]
        self.crop_start = tuple(pad[0] for pad in info["pad_size"][1:-1]) + (0,)
        self.offsets = np.array(
            [[*(axis.start for axis in window), 0] for window in info["slices"]], dtype=np.int32
        )
        self.importance_map = info["importance_map"][0]
        self.compile(optimizer=None, jit_compile=True)

    def build(self, input_shape: tuple[int, ...]) -> None:
        """Use the already-built tile network; the stitcher creates no weights."""
        if self.head is not None and not self.head.model.built:
            raise ValueError("Build and load the tile network before benchmarking stitching.")
        super().build(input_shape)

    def call(self, inputs: Any) -> Any:
        """Run patch prediction and blending without returning scores per tile."""
        data = inputs[0]
        offsets = ops.convert_to_tensor(self.offsets)
        weights = ops.convert_to_tensor(self.importance_map, dtype="float32")
        score_shape = (*self.patch_size, self.num_classes)
        weight_shape = (*self.patch_size, 1)
        sums = ops.zeros((*self.padded_size, self.num_classes), dtype="float32")
        counts = ops.zeros((*self.padded_size, 1), dtype="float32")

        def accumulate(index, state):
            sums, counts = state
            start = ops.take(offsets, index, axis=0)
            if self.head is None:
                scores = ops.take(data, index, axis=0)
            else:
                tile = ops.slice(data, start, (*self.patch_size, data.shape[-1]))
                scores = self.head.predict_tensor(tile[None])[0]
            score_update = (
                ops.slice(sums, start, score_shape) + ops.cast(scores, "float32") * weights
            )
            count_update = ops.slice(counts, start, weight_shape) + weights
            return (
                ops.slice_update(sums, start, score_update),
                ops.slice_update(counts, start, count_update),
            )

        sums, counts = ops.fori_loop(0, len(self.offsets), accumulate, (sums, counts))
        # The window grid covers every voxel and the tile weights are positive.
        cropped = ops.slice(sums / counts, self.crop_start, (*self.original_size, self.num_classes))
        if self.trace_only:
            # Return a small dependent value for the resident-loop diagnostic.
            return tile_statistics(cropped[None])
        return cropped[None]


def tile_statistics(scores: Any) -> Any:
    """Keep one mean and maximum per output channel instead of reading back logits."""
    return ops.stack((ops.mean(scores, axis=(1, 2, 3)), ops.max(scores, axis=(1, 2, 3))), axis=-1)


class KerasTileTrace(keras.Model):
    """Measure fixed tiles or one device loop without accumulating a volume."""

    def __init__(self, head: FinalOutputPredictor, info: dict, n_classes: int, mode: str) -> None:
        super().__init__(autocast=False)
        if mode not in {"tile", "packed_loop", "volume_loop"}:
            raise ValueError(f"Invalid tile trace mode: {mode!r}.")
        self.head = head
        self.patch_size = info["roi_size"]
        self.offsets = np.array(
            [[*(axis.start for axis in window), 0] for window in info["slices"]], dtype=np.int32
        )
        self.n_classes = n_classes
        self.mode = mode
        self.compile(optimizer=None, jit_compile=True)

    def build(self, input_shape: tuple[int, ...]) -> None:
        """Use the checkpoint's already-built tile head."""
        super().build(input_shape)

    def call(self, inputs: Any) -> Any:
        """Return per-tile statistics so forward work cannot be discarded."""
        if self.mode == "tile":
            return tile_statistics(self.head.predict_tensor(inputs))
        data = inputs[0]
        offsets = ops.convert_to_tensor(self.offsets)

        def step(index, trace):
            if self.mode == "packed_loop":
                tile = ops.take(data, index, axis=0)
            else:
                start = ops.take(offsets, index, axis=0)
                tile = ops.slice(data, start, (*self.patch_size, data.shape[-1]))
            stats = tile_statistics(self.head.predict_tensor(tile[None]))
            start = ops.stack((index, ops.zeros_like(index), ops.zeros_like(index)))
            return ops.slice_update(trace, start, stats)

        stats = ops.zeros((len(self.offsets), self.n_classes, 2), dtype="float32")
        return ops.fori_loop(0, len(self.offsets), step, stats)[None]


class KerasMirrorPairPredictor(FinalOutputPredictor):
    """Evaluate two mirror views of one tile per forward, not two spatial tiles."""

    def __init__(self, model: keras.Model, *, n_classes: int, tta: Any, score_space: str) -> None:
        super().__init__(model, tta=tta, score_space=score_space, jit_compile=True)
        self.n_classes = n_classes
        self.view_pairs = tuple(zip(tta.views[::2], tta.views[1::2], strict=True))

    def predict_tensor(self, x: Any) -> Any:
        """Batch pairs of transformed tiles and invert the two outputs independently."""

        def forward(left, right):
            return lambda batch: ops.concatenate((left.apply(batch), right.apply(batch)), axis=0)

        def inverse(left, right):
            def undo(scores):
                a, b = ops.split(scores, 2, axis=0)
                return left.inverse(a) + right.inverse(b)

            return undo

        forward_views = tuple(forward(*pair) for pair in self.view_pairs)
        inverse_views = tuple(inverse(*pair) for pair in self.view_pairs)

        def step(index, total):
            pair = ops.switch(index, forward_views, x)
            scores = self._predict_head(pair)
            return total + ops.switch(index, inverse_views, scores)

        total = ops.zeros((*x.shape[:-1], self.n_classes), dtype="float32")
        return ops.fori_loop(0, len(self.view_pairs), step, total) / (2 * len(self.view_pairs))


def replay_cpu(tiles: np.ndarray, info: dict[str, Any]) -> np.ndarray:
    """Blend precomputed tile scores through the production NumPy stitcher."""
    patches = (
        (tile[None], [window], info["importance_map"])
        for tile, window in zip(tiles, info["slices"], strict=True)
    )
    return merge_patches(patches, info, num_classes=tiles.shape[-1])
