import math
import random
from contextlib import nullcontext
from dataclasses import dataclass
from numbers import Integral

import keras
from keras import ops

from medicai.transforms import Compose, RandomAffine, RandomChoice, RandomFlip
from medicai.transforms.base import _collect_seed_variables

from .intensity import _image_transforms


def _validate_mirror_axes(axes, spatial_rank: int) -> tuple[int, ...]:
    if (
        not isinstance(axes, (tuple, list))
        or any(
            isinstance(axis, bool) or not isinstance(axis, Integral) or not 0 <= axis < spatial_rank
            for axis in axes
        )
        or len(set(axes)) != len(axes)
    ):
        raise ValueError(f"Expected distinct mirror axes in [0, {spatial_rank - 1}], got {axes!r}.")
    return tuple(int(axis) for axis in axes)


@dataclass
class AugmentationConfig:
    """Probability gates and parameters for nnU-Net-style transforms."""

    p_rotation: float = 0.2
    p_scale: float = 0.2
    # RandomElasticTransform exists, but official nnU-Net v2 disables it by default.
    p_elastic: float = 0.0
    intensity_augmentation: bool = False
    p_gamma: float = 0.3
    p_inverted_gamma: float = 0.1
    p_noise: float = 0.1
    p_blur: float = 0.2
    p_brightness: float = 0.15
    p_contrast: float = 0.15
    p_low_resolution: float = 0.25
    p_mirror: float = 0.5
    rotation_angle_range: float = math.pi / 6  # Official isotropic 3D default: +/-30 degrees.
    scale_range: tuple[float, float] = (
        0.7,
        1.4,
    )  # Actual scales; RandomAffine takes offsets from 1.0.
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
    The opt-in intensity recipe operates on the cropped patch, before joint
    mirroring. It only receives image keys for intensity augmentation.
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
    ):
        if config is None:
            config = AugmentationConfig()
        self.config = config
        self.patch_size = tuple(int(size) for size in patch_size) if patch_size else (128, 128, 128)
        self.spacing = tuple(float(value) for value in spacing) if spacing is not None else None

        c = self.config
        if not (0.0 <= c.p_rotation <= 1.0 and 0.0 <= c.p_scale <= 1.0):
            raise ValueError("p_rotation and p_scale must be in [0, 1].")
        keys = ["image", "label"]
        if cascade:
            keys.append("previous_stage")
        self.normalization_mask_channels = (
            normalization_mask_channels if c.intensity_augmentation else ()
        )
        if self.normalization_mask_channels:
            keys.append("normalization_mask")
        backend = keras.config.backend()
        if jit_compile is None:
            jit_compile = backend == "jax"
        if seed is None:
            seed = random.randrange(1 << 30)

        spatial_rank = len(self.patch_size)
        if spatial_rank not in (2, 3):
            raise ValueError("patch_size must describe either a 2D or 3D spatial patch.")
        if self.spacing is not None and len(self.spacing) != spatial_rank:
            raise ValueError("spacing must have one value per spatial patch axis.")
        self.input_layout = "HWC" if spatial_rank == 2 else "DHWC"
        axes = tuple(range(spatial_rank)) if c.mirror_axes is None else c.mirror_axes
        self.mirror_axes = _validate_mirror_axes(axes, spatial_rank) if c.p_mirror > 0 else ()

        self.rotation_factor = self._rotation_ranges(c)
        self.initial_patch_size = self._compute_initial_patch_size(c)

        # MedicAI scale factors are relative offsets from 1.0: nnU-Net's
        # actual [0.7, 1.4] range therefore maps to [-0.3, 0.4].
        scale_factor = (c.scale_range[0] - 1.0, c.scale_range[1] - 1.0)
        rotate, scale = c.p_rotation, c.p_scale
        # Select at most one affine using the joint distribution of two independent gates.
        affine_prob = rotate + (1.0 - rotate) * scale
        affine_choices = (
            (rotate * (1.0 - scale), self.rotation_factor, None),
            ((1.0 - rotate) * scale, None, scale_factor),
            (rotate * scale, self.rotation_factor, scale_factor),
        )
        interpolation = {
            "image": "bilinear" if spatial_rank == 2 else "trilinear",
            "label": "nearest",
        }
        fill_values = {"image": 0.0, "label": c.label_fill_value}
        if cascade:
            interpolation["previous_stage"] = "nearest"
            fill_values["previous_stage"] = 0.0
        if self.normalization_mask_channels:
            interpolation["normalization_mask"] = "nearest"
            fill_values["normalization_mask"] = 0.0
        # Keep generator state on the same device as the CPU patch tensors.
        with keras.device("cpu"):
            affines, weights = [], []
            for index, (weight, rotation, scaling) in enumerate(affine_choices):
                if weight == 0.0:
                    continue
                affines.append(
                    RandomAffine(
                        keys=keys,
                        rotation_factor=rotation,
                        scale_factor=scaling,
                        prob=1.0,
                        interpolation=interpolation,
                        fill_mode="constant",
                        fill_value=fill_values,
                        input_layout=self.input_layout,
                        seed=None if seed is None else seed + spatial_rank + 2 + index,
                    )
                )
                weights.append(weight)
            spatial = affines
            if affines and (len(affines) > 1 or affine_prob < 1.0):
                spatial = [
                    RandomChoice(
                        transforms=affines,
                        prob=affine_prob,
                        weights=weights,
                        seed=None if seed is None else seed + spatial_rank + 1,
                    )
                ]
            flips = [
                RandomFlip(
                    keys=keys,
                    prob=c.p_mirror,
                    spatial_axis=axis,
                    input_layout=self.input_layout,
                    seed=None if seed is None else seed + axis + 1,
                )
                for axis in self.mirror_axes
            ]
            if c.intensity_augmentation:
                intensity, stages = _image_transforms(
                    c,
                    self.input_layout,
                    self._low_resolution_ignored_axes(),
                    None if seed is None else seed + 2 * spatial_rank + 8,
                )
        self.intensity_recipe = None
        self.patch_transform = None
        if c.intensity_augmentation:
            self.transform = Compose(spatial, jit_compile=jit_compile)
            self.patch_transform = Compose([*intensity, *flips], jit_compile=jit_compile)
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
        else:
            self.transform = Compose([*spatial, *flips], jit_compile=jit_compile)
        self._seed_variables = _collect_seed_variables((self.transform, self.patch_transform))

    def _patch_random_state(self, patch_key: tuple[int, int, int] | None):
        """Give a patch private generator state without rebuilding its transforms."""
        if patch_key is None or not self._seed_variables:
            return nullcontext()
        if self.transform.jit_compile and keras.config.backend() != "jax":
            raise ValueError("Keyed nnU-Net augmentation requires eager mode outside JAX.")
        seed, batch_index, slot = patch_key
        rng = random.Random(f"nnunet-augmentation:{seed}:{batch_index}:{slot}")
        return keras.StatelessScope(
            [(variable, (rng.getrandbits(31), 0)) for variable in self._seed_variables]
        )

    def _low_resolution_ignored_axes(self) -> tuple[int, ...]:
        if len(self.patch_size) != 3:
            return ()
        # The planner puts the coarse axis first. Use spacing when a custom plan reorders it.
        coarse = 0 if self.spacing is None else max(range(3), key=self.spacing.__getitem__)
        return (coarse,) if max(self.patch_size) / self.patch_size[coarse] > 3.0 else ()

    def _rotation_ranges(self, config):
        """Select nnU-Net-style rotation axes from rank and target spacing."""
        rank = len(self.patch_size)
        if rank == 2:
            if max(self.patch_size) / min(self.patch_size) > 1.5:
                angle = math.pi / 12
            else:
                angle = math.pi
            return {"z": (-angle, angle)}

        if self.spacing is not None and max(self.spacing) / min(self.spacing) > 3.0:
            # Approximate nnU-Net dummy-2D by rotating only in the plane normal
            # to the coarsest (usually through-plane) axis.
            coarse_axis = max(range(3), key=self.spacing.__getitem__)
            rotation_axis = ("z", "y", "x")[coarse_axis]
            return {rotation_axis: (-math.pi, math.pi)}

        angle = config.rotation_angle_range
        return {axis: (-angle, angle) for axis in ("z", "y", "x")}

    def _compute_initial_patch_size(self, config):
        """Conservatively enlarge the sampled patch for spatial resampling."""
        patch = self.patch_size
        if config.p_scale <= 0:
            min_scale = 1.0
        else:
            min_scale = min(config.scale_range)

        angles = {
            "z": max(abs(value) for value in self.rotation_factor.get("z", (0.0, 0.0))),
            "y": max(abs(value) for value in self.rotation_factor.get("y", (0.0, 0.0))),
            "x": max(abs(value) for value in self.rotation_factor.get("x", (0.0, 0.0))),
        }
        if config.p_rotation <= 0:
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

        # Scale up the source patch so zoom-in still covers the final crop.
        return tuple(
            max(size, int(math.ceil(2 * value / min_scale))) for size, value in zip(patch, extent)
        )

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
            result = self.transform(data)
            output_size = tuple(patch_size or self.patch_size)
            patch = {
                key: self._center_crop(tensor, output_size) for key, tensor in result.data.items()
            }
            if self.patch_transform is not None:
                patch = self.patch_transform(patch).data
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

    @staticmethod
    def _center_crop(tensor, output_size):
        spatial_rank = len(output_size)
        input_shape = tuple(int(value) for value in tensor.shape[:spatial_rank])
        starts = [(source - target) // 2 for source, target in zip(input_shape, output_size)]
        slices = tuple(
            slice(start, start + target) for start, target in zip(starts, output_size)
        ) + (slice(None),)
        return tensor[slices]
