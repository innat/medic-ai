"""Previous-stage segmentation channels shared by sampling and prediction."""

from pathlib import Path
from typing import Sequence

import numpy as np


def _load_previous_stage(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        segmentation = archive["segmentation"]
    if segmentation.shape != shape or not np.issubdtype(segmentation.dtype, np.integer):
        raise ValueError(f"Previous-stage segmentation {path} is not a hard label map of {shape}.")
    return segmentation


def _append_previous_stage(
    image: np.ndarray, segmentation: np.ndarray, labels: Sequence[int]
) -> np.ndarray:
    if segmentation.shape != image.shape[:-1]:
        raise ValueError("Previous-stage segmentation must match the input image grid.")
    channels = segmentation[..., None] == np.asarray(labels)
    return np.concatenate((image, channels.astype(image.dtype)), axis=-1)
