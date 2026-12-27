"""Non-default recipes used only for controlled nnU-Net benchmarks."""

from collections.abc import Sequence
from dataclasses import replace

from medicai.trainers.nnunet import nnUNetPipeline
from medicai.trainers.nnunet.transforms import AugmentationConfig
from medicai.trainers.nnunet.utils.config import nnUNetPlan, validate_image_resampling


class SpatialOnlyPipeline(nnUNetPipeline):
    """Keep the spatial-only reference out of the public pipeline API."""

    def _training_augmentation_config(self, ignore_class_ids: Sequence[int]) -> AugmentationConfig:
        config = super()._training_augmentation_config(ignore_class_ids)
        return replace(config, intensity_augmentation=False)


def comparison_plan(pipeline: nnUNetPipeline, image_resampling: str) -> nnUNetPlan:
    """Persist a selected interpolator for a resampling comparison only."""
    interpolator = validate_image_resampling(image_resampling)
    plan = pipeline.plan()
    if plan.image_resampling != interpolator:
        plan.image_resampling = interpolator
        plan.to_json(pipeline.plan_path)
    return plan
