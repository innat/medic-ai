"""Nonzero foreground crops for full nnU-Net cases."""

import numpy as np


def compute_nonzero_bbox(
    image: np.ndarray, *, spatial_dims: int | None = None
) -> tuple[slice, ...]:
    """Compute a bounding box around the nonzero region of an image.

    Pass ``spatial_dims=2`` for an ``HWC`` image to distinguish it from
    a channel-free ``DHW`` volume. ``DHWC`` is inferred as 3D by default.
    """
    rank = min(image.ndim, 3) if spatial_dims is None else spatial_dims
    if rank not in (2, 3) or image.ndim not in (rank, rank + 1):
        raise ValueError(f"Expected {rank} spatial axes with optional channels, got {image.shape}.")
    mask = np.any(image != 0, axis=-1) if image.ndim > rank else image != 0

    nonzero = np.nonzero(mask)
    if len(nonzero[0]) == 0:
        return tuple(slice(0, s) for s in mask.shape)

    return tuple(
        slice(int(nonzero[ax].min()), int(nonzero[ax].max()) + 1) for ax in range(mask.ndim)
    )


def crop_to_nonzero(
    image: np.ndarray,
    label: np.ndarray | None = None,
    pad: int = 0,
    *,
    spatial_dims: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[slice, ...]]:
    bbox = compute_nonzero_bbox(image, spatial_dims=spatial_dims)
    shape = image.shape[: len(bbox)]

    padded_bbox = tuple(
        slice(max(0, s.start - pad), min(sh, s.stop + pad))
        for s, sh in zip(bbox, shape, strict=True)
    )

    if image.ndim == len(shape):
        cropped_image = image[padded_bbox]
    else:
        cropped_image = image[padded_bbox + (slice(None),)]

    if label is None:
        cropped_label = None
    elif label.ndim == len(shape):
        cropped_label = label[padded_bbox]
    else:
        cropped_label = label[padded_bbox + (slice(None),)]

    return cropped_image, cropped_label, padded_bbox
