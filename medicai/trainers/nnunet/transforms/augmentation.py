"""Compose the nnU-Net training augmentation recipe."""

import math
import random
from contextlib import nullcontext
from dataclasses import dataclass

import keras
from keras import ops

from medicai.transforms import CenterCrop, Compose, RandomChoice, RandomFlip, TensorBundle
from medicai.transforms.base import _collect_seed_variables
from medicai.transforms.utils import _validate_nonnegative_range

from .random.random_affine import CenterAffineChoice, LabelAwareAffine, SynchronizedScaleAffine
from .random.random_cascade_components import RandomCascadeComponentRemoval
from .random.random_cascade_morphology import RandomCascadeMorphology
from .random.random_intensity import image_transforms
from .spatial.axes import dummy_2d_axes, validate_mirror_axes


@dataclass
class AugmentationConfig:
    """Configure nnU-Net transforms using ``prob_*`` gates between 0 and 1."""

    prob_rotation: float = 0.2
    prob_scale: float = 0.2
    # RandomElasticTransform exists, but official nnU-Net v2 disables it by default.
    prob_elastic: float = 0.0
    # TODO(release-cleanup): Retire the spatial-only A/B gate from the built-in
    # recipe when the pipeline enables intensity augmentation by default.
    intensity_augmentation: bool = False
    prob_gamma: float = 0.3
    prob_inverted_gamma: float = 0.1
    prob_noise: float = 0.1
    prob_blur: float = 0.2
    prob_brightness: float = 0.15
    prob_contrast: float = 0.15
    prob_low_resolution: float = 0.25
    prob_mirror: float = 0.5
    prob_cascade_morphology: float = 0.4
    prob_cascade_component_removal: float = 0.2
    rotation_angle_range: float = math.pi / 6  # Official isotropic 3D default: +/-30 degrees.
    scale_range: tuple[float, float] = (0.7, 1.4)  # Output-to-input sampling grid factors.
    elastic_alpha: float = 300.0
    elastic_sigma: float = 14.0
    gamma_range: tuple[float, float] = (0.7, 1.5)
    noise_stddev_range: tuple[float, float] = (0.0, 0.1)
    label_fill_value: int = 0
    # None enables every patch spatial axis. An empty tuple disables flipping.
    mirror_axes: tuple[int, ...] | None = None


class AugmentationPipeline:
    """Apply a supervised augmentation chain using MedicAI's ``Compose``.

    Both image and label are required. The transform chain defaults to JIT
    compilation on JAX and eager execution on TensorFlow and Torch. An explicit
    ``jit_compile`` value overrides this nnU-Net-specific default.

    Rotation and scaling have independent probabilities per patch. When both
    are selected, one affine resampling pass applies the combined operation.
    Scaling uses one sampling-grid factor across participating axes; dummy-2D
    patches are warped in-plane only.
    The opt-in intensity recipe operates on the cropped patch, before joint
    mirroring. It only receives image keys for intensity augmentation.
    For eligible JAX JIT full-resolution recipes, center-output sampling
    limits affine work to the planned patch without cropping the source.
    For 3D cascades, morphology and component removal perturb only the cropped,
    mirrored previous-stage segmentation before its foreground channels are appended.
    """

    def __init__(
        self,
        config=None,
        patch_size=None,
        spacing=None,
        seed=None,
        jit_compile: bool | None = None,
        cascade: bool = False,
        normalization_mask_channels: tuple[int, ...] = (),
        label_ids: tuple[int, ...] | None = None,
        previous_stage_ids: tuple[int, ...] | None = None,
        *,
        center_output: bool = False,
        # TODO(release-cleanup): Fold this experimental vote gate into the JAX
        # fast-path decision or remove it if the native path wins.
        shared_neighbor_vote: bool = False,
    ):
        if config is None:
            config = AugmentationConfig()
        self.config = config
        self.patch_size = tuple(int(size) for size in patch_size) if patch_size else (128, 128, 128)
        self.spacing = tuple(float(value) for value in spacing) if spacing is not None else None

        c = self.config
        if not (0.0 <= c.prob_rotation <= 1.0 and 0.0 <= c.prob_scale <= 1.0):
            raise ValueError("prob_rotation and prob_scale must be in [0, 1].")

        keys = ["image", "label"]
        if cascade:
            keys.append("previous_stage")
        self.normalization_mask_channels = (
            normalization_mask_channels if c.intensity_augmentation else ()
        )
        if self.normalization_mask_channels:
            keys.append("normalization_mask")

        categorical_ids = {}
        if label_ids is not None:
            categorical_ids["label"] = label_ids
        if cascade and previous_stage_ids is not None:
            categorical_ids["previous_stage"] = previous_stage_ids

        backend = keras.config.backend()
        if jit_compile is None:
            # TODO(release-cleanup): Revisit the JAX-only default when the shipped
            # TensorFlow and Torch versions pass affine JIT correctness and timing.
            jit_compile = backend == "jax"
        if seed is None:
            seed = random.randrange(1 << 30)

        spatial_rank = len(self.patch_size)
        if spatial_rank not in (2, 3):
            raise ValueError("patch_size must describe either a 2D or 3D spatial patch.")
        if self.spacing is not None and len(self.spacing) != spatial_rank:
            raise ValueError("spacing must have one value per spatial patch axis.")

        self.input_layout = "HWC" if spatial_rank == 2 else "DHWC"
        self._patch_crop = self._make_patch_crop(self.patch_size)
        axes = tuple(range(spatial_rank)) if c.mirror_axes is None else c.mirror_axes
        self.mirror_axes = validate_mirror_axes(axes, spatial_rank) if c.prob_mirror > 0 else ()

        self.scale_range = _validate_nonnegative_range(c.scale_range, "scale_range", positive=True)
        axis_names = ("y", "x") if spatial_rank == 2 else ("z", "y", "x")
        self._unscaled_axes = self._low_resolution_ignored_axes()
        scale_axes = tuple(
            axis for index, axis in enumerate(axis_names) if index not in self._unscaled_axes
        )
        self.rotation_factor = self._rotation_ranges(c)
        self.initial_patch_size = self._compute_initial_patch_size(c)
        foreground_ids = tuple(label for label in (previous_stage_ids or ()) if label > 0)

        rotate, scale = c.prob_rotation, c.prob_scale
        # Select at most one affine using the joint distribution of two independent gates.
        affine_prob = rotate + (1.0 - rotate) * scale
        affine_choices = (
            (rotate * (1.0 - scale), self.rotation_factor, False),
            ((1.0 - rotate) * scale, None, True),
            (rotate * scale, self.rotation_factor, True),
        )

        interpolation = {
            "image": "bilinear" if spatial_rank == 2 else "trilinear",
            "label": "nearest",
        }
        fill_values = {"image": 0.0, "label": c.label_fill_value}
        if cascade:
            interpolation["previous_stage"] = "nearest"
            fill_values["previous_stage"] = c.label_fill_value
        if self.normalization_mask_channels:
            interpolation["normalization_mask"] = "nearest"
            fill_values["normalization_mask"] = 0.0

        # Keep generator state on the same device as the CPU patch tensors.
        self._uses_center_output = False
        with keras.device("cpu"):
            affines, weights = [], []
            for index, (weight, rotation, scaling) in enumerate(affine_choices):
                if weight == 0.0:
                    continue
                affine_kwargs = dict(
                    keys=keys,
                    categorical_ids=categorical_ids,
                    rotation_factor=rotation,
                    interpolation=interpolation,
                    fill_mode="constant",
                    fill_value=fill_values,
                    input_layout=self.input_layout,
                    seed=seed + spatial_rank + 2 + index,
                )
                affine = (
                    SynchronizedScaleAffine(
                        scale_range=self.scale_range, scale_axes=scale_axes, **affine_kwargs
                    )
                    if scaling
                    else LabelAwareAffine(prob=1.0, **affine_kwargs)
                )
                affines.append(affine)
                weights.append(weight)

            spatial = affines
            if affines and (len(affines) > 1 or affine_prob < 1.0):
                choice_kwargs = dict(
                    transforms=affines,
                    prob=affine_prob,
                    weights=weights,
                    seed=seed + spatial_rank + 1,
                )
                if (
                    center_output
                    and backend == "jax"
                    and jit_compile
                    and spatial_rank == 3
                    and not self._unscaled_axes
                    and not cascade
                    and c.intensity_augmentation
                    and label_ids is not None
                    and all(not a._is_hw_separable() for a in affines)
                ):
                    self._uses_center_output = True
                    for affine in affines:
                        affine._output_size = self.patch_size
                        affine._shared_neighbor_vote = shared_neighbor_vote
                    spatial = [CenterAffineChoice(output_size=self.patch_size, **choice_kwargs)]
                else:
                    spatial = [RandomChoice(**choice_kwargs)]

            flips = [
                RandomFlip(
                    keys=keys,
                    prob=c.prob_mirror,
                    spatial_axis=axis,
                    input_layout=self.input_layout,
                    seed=None if seed is None else seed + axis + 1,
                )
                for axis in self.mirror_axes
            ]

            intensity = []
            if c.intensity_augmentation:
                intensity, stages = image_transforms(
                    c,
                    self.input_layout,
                    self._low_resolution_ignored_axes(),
                    None if seed is None else seed + 2 * spatial_rank + 8,
                )

            cascade_ops = []
            if cascade and spatial_rank == 3 and foreground_ids and c.prob_cascade_morphology:
                cascade_ops.append(
                    RandomCascadeMorphology(
                        foreground_ids,
                        prob=c.prob_cascade_morphology,
                        seed=seed + 3 * spatial_rank + 16,
                    )
                )
            if (
                cascade
                and spatial_rank == 3
                and foreground_ids
                and c.prob_cascade_component_removal
            ):
                cascade_ops.append(
                    RandomCascadeComponentRemoval(
                        foreground_ids,
                        prob=c.prob_cascade_component_removal,
                        seed=seed + 3 * spatial_rank + 17,
                    )
                )

        self.intensity_recipe = None
        self.patch_transform = None
        if c.intensity_augmentation or cascade_ops:
            self.transform = Compose(spatial, jit_compile=jit_compile)
            self.patch_transform = Compose(
                [*intensity, *flips, *cascade_ops], jit_compile=jit_compile
            )
        else:
            self.transform = Compose([*spatial, *flips], jit_compile=jit_compile)

        if c.intensity_augmentation:
            self.intensity_recipe = {
                "version": 1,
                "jit_compile": jit_compile,
                "seed": seed,
                "stages": stages,
            }
            if self.normalization_mask_channels:
                self.intensity_recipe["normalization_mask_channels"] = (
                    self.normalization_mask_channels
                )
            if self._uses_center_output:
                self.intensity_recipe["spatial_output"] = "center_window"
                if shared_neighbor_vote:
                    self.intensity_recipe["label_vote"] = "shared_neighbors_v1"

        self._seed_variables = _collect_seed_variables((self.transform, self.patch_transform))

    def _patch_random_state(self, patch_key: tuple[int, int, int] | None):
        """Give a patch private generator state without rebuilding its transforms."""
        if patch_key is None or not self._seed_variables:
            return nullcontext()
        if self.transform.jit_compile and keras.config.backend() != "jax":
            raise ValueError("Keyed nnU-Net augmentation requires eager mode outside JAX.")

        return keras.StatelessScope(
            list(zip(self._seed_variables, self._patch_seed_values(patch_key), strict=True))
        )

    def _patch_seed_values(self, patch_key: tuple[int, int, int]) -> tuple[tuple[int, int], ...]:
        seed, batch_index, slot = patch_key
        rng = random.Random(f"nnunet-augmentation:{seed}:{batch_index}:{slot}")
        return tuple((rng.getrandbits(31), 0) for _ in self._seed_variables)

    def _low_resolution_ignored_axes(self) -> tuple[int, ...]:
        return dummy_2d_axes(self.patch_size, self.spacing)

    def _rotation_ranges(self, config):
        """Select nnU-Net-style rotation axes from rank and target spacing."""
        rank = len(self.patch_size)
        if rank == 2:
            if max(self.patch_size) / min(self.patch_size) > 1.5:
                angle = math.pi / 12
            else:
                angle = math.pi
            return {"z": (-angle, angle)}

        if self._unscaled_axes:
            (coarse_axis,) = self._unscaled_axes
            rotation_axis = ("z", "y", "x")[coarse_axis]
            return {rotation_axis: (-math.pi, math.pi)}

        angle = config.rotation_angle_range
        return {axis: (-angle, angle) for axis in ("z", "y", "x")}

    def _compute_initial_patch_size(self, config):
        """Conservatively enlarge the sampled patch for spatial resampling."""
        patch = self.patch_size
        grid_scale = max(1.0, self.scale_range[1]) if config.prob_scale > 0 else 1.0

        angles = {
            "z": max(abs(value) for value in self.rotation_factor.get("z", (0.0, 0.0))),
            "y": max(abs(value) for value in self.rotation_factor.get("y", (0.0, 0.0))),
            "x": max(abs(value) for value in self.rotation_factor.get("x", (0.0, 0.0))),
        }
        if config.prob_rotation <= 0:
            angles = {axis: 0.0 for axis in angles}
        half = [size / 2.0 for size in patch]
        if len(patch) == 2:
            angle = angles["z"]
            c, s = abs(math.cos(angle)), abs(math.sin(angle))
            extent = [c * half[0] + s * half[1], s * half[0] + c * half[1]]
        else:
            extent = half[:]
            for angle, axes in (
                (angles["z"], (1, 2)),
                (angles["y"], (0, 2)),
                (angles["x"], (0, 1)),
            ):
                first, second = axes
                c, s = abs(math.cos(angle)), abs(math.sin(angle))
                rotated = extent[:]
                rotated[first] = c * half[first] + s * half[second]
                rotated[second] = s * half[first] + c * half[second]
                extent = [max(a, b) for a, b in zip(extent, rotated)]

        initial_size = []
        for axis, (size, half_extent) in enumerate(zip(patch, extent, strict=True)):
            if axis in self._unscaled_axes:
                initial_size.append(size)
                continue
            required = max(size, math.ceil(2 * half_extent * grid_scale))
            # A centered crop must share the grid center of the enlarged patch.
            initial_size.append(required + (required - size) % 2)
        return tuple(initial_size)

    def __call__(
        self,
        image,
        label,
        patch_size=None,
        label_is_regions=False,
        previous_stage=None,
        normalization_mask=None,
        *,
        patch_key: tuple[int, int, int] | None = None,
    ):
        """Apply transforms, optionally keyed by (stream seed, batch index, slot)."""
        with keras.device("cpu"), self._patch_random_state(patch_key):
            return self._apply_patch(
                image,
                label,
                tuple(patch_size or self.patch_size),
                label_is_regions,
                previous_stage,
                normalization_mask,
            )

    @staticmethod
    def _run_compose(transform, data, inline_jax):
        if inline_jax:
            # The native 2D batch loop already owns JIT and carries its own RNG state.
            return transform._apply_with_barriers(TensorBundle(data)).data
        return transform(data).data

    def _make_patch_crop(self, output_size: tuple[int, ...]) -> CenterCrop:
        return CenterCrop(
            keys=("image", "label", "normalization_mask", "previous_stage"),
            crop_size=output_size,
            input_layout=self.input_layout,
            allow_missing_keys=True,
        )

    def _apply_patch(
        self,
        image,
        label,
        output_size,
        label_is_regions=False,
        previous_stage=None,
        normalization_mask=None,
        *,
        inline_jax=False,
    ):
        image_tensor = ops.convert_to_tensor(image, dtype="float32")
        label_tensor = ops.convert_to_tensor(label, dtype="float32")
        label_without_channel = len(label_tensor.shape) == len(image_tensor.shape) - 1
        if label_without_channel:
            label_tensor = ops.expand_dims(label_tensor, axis=-1)

        data = {"image": image_tensor, "label": label_tensor}
        if previous_stage is not None:
            data["previous_stage"] = ops.convert_to_tensor(previous_stage[..., None], "float32")
        if self.normalization_mask_channels:
            if normalization_mask is None or tuple(normalization_mask.shape) != tuple(
                image_tensor.shape[:-1]
            ):
                raise ValueError("A normalization mask matching the image patch is required.")
            data["normalization_mask"] = ops.convert_to_tensor(
                normalization_mask[..., None], "float32"
            )
        if self._uses_center_output and output_size != self.patch_size:
            raise ValueError("Center-output augmentation requires the planned output patch size.")
        patch = self._run_compose(self.transform, data, inline_jax)
        if not self._uses_center_output:
            crop = (
                self._patch_crop
                if output_size == self.patch_size
                else self._make_patch_crop(output_size)
            )
            patch = crop(patch).data
        if self.patch_transform is not None:
            patch = self._run_compose(self.patch_transform, patch, inline_jax)
        image_result = patch["image"]
        if self.normalization_mask_channels:
            indices = ops.arange(ops.shape(image_result)[-1], dtype="int32")
            masked = ops.convert_to_tensor(self.normalization_mask_channels, dtype="int32")
            use_mask = ops.any(indices[:, None] == masked, axis=-1)
            image_result = ops.where(
                (patch["normalization_mask"] <= 0.5) & use_mask, 0.0, image_result
            )
        label_dtype = "float32" if label_is_regions else "int32"
        transformed_label = ops.cast(ops.round(patch["label"]), label_dtype)
        if label_without_channel:
            transformed_label = ops.squeeze(transformed_label, axis=-1)
        if previous_stage is not None:
            prior = patch["previous_stage"]
            return image_result, transformed_label, ops.squeeze(ops.round(prior), axis=-1)
        return image_result, transformed_label
