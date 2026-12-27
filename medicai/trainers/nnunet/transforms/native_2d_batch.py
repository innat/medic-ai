"""Experimental CPU batch dispatch for native 2D nnU-Net augmentation on JAX."""

import keras
import numpy as np
from keras import ops

from .augmentation import AugmentationPipeline


class Native2DBatchAugmentor:
    """Run the unbatched recipe over a stack of native 2D patches in one JIT call."""

    def __init__(self, augmentor: AugmentationPipeline, output_size: tuple[int, ...]) -> None:
        if keras.config.backend() != "jax" or not augmentor.transform.jit_compile:
            raise ValueError("Native 2D batch augmentation requires JAX JIT.")
        if len(output_size) != 2 or augmentor.input_layout != "HWC":
            raise ValueError("Batch augmentation requires native 2D patches.")

        import jax

        self._augmentor = augmentor

        @jax.jit
        def forward(batch):
            def augment(patch):
                state = [
                    (variable, patch["seeds"][i])
                    for i, variable in enumerate(augmentor._seed_variables)
                ]
                with keras.StatelessScope(state):
                    return augmentor._apply_patch(
                        patch["image"],
                        patch["label"],
                        output_size,
                        normalization_mask=patch.get("mask"),
                        inline_jax=True,
                    )

            # Keep scalar conditionals lazy per patch; vmap runs branches for all slots.
            return jax.lax.map(augment, batch)

        self._forward = forward

    def __call__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        masks: np.ndarray | None,
        *,
        seed: int,
        index: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Augment BHWC images and aligned BHW or BHW1 labels with per-slot seeds."""
        with keras.device("cpu"):
            batch = {"image": ops.convert_to_tensor(images), "label": ops.convert_to_tensor(labels)}
            variables = self._augmentor._seed_variables
            if variables:
                seeds = [
                    self._augmentor._patch_seed_values((seed, index, slot))
                    for slot in range(len(images))
                ]
                batch["seeds"] = ops.convert_to_tensor(seeds, dtype=variables[0].dtype)
            if masks is not None:
                batch["mask"] = ops.convert_to_tensor(masks)
            images, labels = self._forward(batch)
            return np.asarray(images), np.asarray(labels)
