from typing import Any, Sequence

from keras import ops

from ..utils import (
    ensure_spatial_tuple,
    get_spatial_shape_for_layout,
    validate_tensor_matches_layout,
)
from .spatial_crop import SpatialCrop


class CenterCrop(SpatialCrop):
    """Crop the center of channel-last 2D images or 3D volumes.

    The crop starts at ``(source_size - effective_crop_size) // 2`` along each
    spatial axis. If one more element must be removed on one side, it is
    removed from the end. Batch and channel axes are preserved.

    Args:
        keys: Tensor keys to crop, such as ``["image", "label"]``.
        crop_size: Spatial size ``(H, W)`` or ``(D, H, W)``, or one integer for
            all spatial axes. Non-positive values keep the full extent of an
            axis. Oversized values are clipped to the input size; the transform
            never pads. Use ``PadIfNeeded`` first if you require an exact shape.
        input_layout: ``"HWC"``, ``"DHWC"``, ``"BHWC"``, or ``"BDHWC"``.
            All samples in a batch use the same crop bounds.
        allow_missing_keys: If ``True``, skip keys that are absent.

    Returns:
        TensorBundle: The cropped tensors and a trace for placement inversion.
        ``inverse()`` restores the original canvas and fills the discarded
        area with zeros; it cannot recover the original values there.

    Raises:
        ValueError: If the layout, tensor rank, or crop size rank is invalid.
        KeyError: If a requested key is missing and ``allow_missing_keys=False``.

    Examples:
        Center a 2D crop on an image and its aligned mask:

        .. code-block:: python

            import numpy as np
            from medicai.transforms import CenterCrop

            data = {
                "image": np.ones((96, 128, 1), dtype=np.float32),
                "label": np.zeros((96, 128, 1), dtype=np.int32),
            }
            crop = CenterCrop(["image", "label"], (64, 80), input_layout="HWC")
            result = crop(data)  # Both tensors have shape (64, 80, 1).

        Crop a 3D volume and restore the original canvas:

        .. code-block:: python

            import numpy as np
            from medicai.transforms import CenterCrop, TensorBundle

            bundle = TensorBundle({"image": np.ones((48, 80, 96, 1), dtype=np.float32)})
            crop = CenterCrop(["image"], (32, 48, 64), input_layout="DHWC")
            result = crop(bundle)  # Shape: (32, 48, 64, 1).
            restored = crop.inverse(result)  # Shape: (48, 80, 96, 1).
    """

    def __init__(
        self,
        keys: Sequence[str],
        crop_size: int | Sequence[int],
        *,
        input_layout: str,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(
            keys=keys,
            crop_size=crop_size,
            input_layout=input_layout,
            allow_missing_keys=allow_missing_keys,
        )

    def compute_crop_bounds(self, tensor: Any) -> tuple[Any, Any]:
        """Return the center start and clipped size for each spatial axis."""
        layout = validate_tensor_matches_layout(
            tensor, self.input_layout, transform_name=type(self).__name__
        )
        requested = ensure_spatial_tuple(self.crop_size, layout.spatial_rank, "crop_size")
        spatial_shape = tuple(tensor.shape[axis] for axis in layout.spatial_axes)
        if all(size is not None for size in spatial_shape):
            size = tuple(
                min(roi, source) if roi > 0 else source
                for source, roi in zip(spatial_shape, requested, strict=True)
            )
            starts = tuple(
                (source - out) // 2 for source, out in zip(spatial_shape, size, strict=True)
            )
            return starts, size

        shape = get_spatial_shape_for_layout(tensor, input_layout=self.input_layout)
        requested = ops.convert_to_tensor(requested, dtype="int32")
        size = ops.minimum(ops.where(requested > 0, requested, shape), shape)
        return (shape - size) // 2, size

    def crop_tensor(
        self, tensor: Any, starts: Any, crop_size: Any, *, static_size: bool = True
    ) -> Any:
        """Slice known bounds directly; use backend slicing for dynamic bounds."""
        if static_size and isinstance(starts, tuple) and isinstance(crop_size, tuple):
            # A static crop avoids dispatching shape arithmetic and dynamic slice kernels.
            window = [slice(None)] * self.layout_info.tensor_rank
            for axis, start, size in zip(
                self.layout_info.spatial_axes, starts, crop_size, strict=True
            ):
                window[axis] = slice(start, start + size)
            return tensor[tuple(window)]
        return super().crop_tensor(tensor, starts, crop_size, static_size=static_size)
