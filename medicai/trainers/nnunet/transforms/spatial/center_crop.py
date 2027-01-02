"""Integer-centered patch cropping for nnU-Net."""

from typing import Any

from medicai.transforms import CenterCrop
from medicai.transforms.utils import get_spatial_shape_for_layout


def patch_crop_start(source: Any, target: Any) -> Any:
    """Subtract half the patch width from the floored source center."""
    return source // 2 - target // 2


class PatchCenterCrop(CenterCrop):
    """Use nnU-Net's integer center convention on channel-last patches."""

    def compute_crop_bounds(self, tensor: Any) -> tuple[Any, Any]:
        """Return starts and effective sizes, clipping as in ``CenterCrop``."""
        _, sizes = super().compute_crop_bounds(tensor)
        if isinstance(sizes, tuple):
            return (
                tuple(
                    patch_crop_start(tensor.shape[axis], size)
                    for axis, size in zip(self.layout_info.spatial_axes, sizes, strict=True)
                ),
                sizes,
            )
        shape = get_spatial_shape_for_layout(tensor, input_layout=self.input_layout)
        return patch_crop_start(shape, sizes), sizes
