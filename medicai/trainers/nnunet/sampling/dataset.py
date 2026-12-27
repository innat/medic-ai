"""nnU-Net preprocessed-case patch dataset."""

import json
import random
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Mapping, Sequence

import keras
import numpy as np

from medicai.trainers.nnunet.cascade_priors import append_previous_stage, load_previous_stage
from medicai.trainers.nnunet.metadata.labels import (
    collect_annotated_locations,
    encode_regions,
    padding_label_id,
)
from medicai.trainers.nnunet.transforms.augmentation import AugmentationPipeline
from medicai.trainers.nnunet.transforms.native_2d_batch import Native2DBatchAugmentor

_CASE_CACHE_MAX_BYTES = 256 * 1024**2
_LoadedCase = tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]


class nnUNetDataset:
    """Sample channel-last patches from MedicAI nnU-Net preprocessed cases.

    A random case is selected for each batch position. Foreground oversampling
    follows nnU-Net's deterministic last-fraction rule within each batch, and
    foreground coordinates are loaded from each case's properties JSON rather
    than recomputed from its segmentation. When ignore IDs are configured,
    non-forced patches are centered on annotated voxels, including background.

    Args:
        case_files: Paths to preprocessed ``.npz`` cases containing ``image`` and
            ``label`` arrays. Images use ``HWC`` or ``DHWC`` layout; labels
            contain categorical IDs on matching spatial axes. Intensity augmentation
            may also read a spatial ``normalization_mask``.
        batch_size: Planned number of patches per batch.
        patch_size: Initial spatial size sampled before augmentation. Two-dimensional
            patches are sampled from 3D cases one depth slice at a time.
        augmentor: Optional callable that transforms an image/label patch pair.
        train_cfg: Training configuration containing ``iters_per_epoch`` and
            optionally ``use_fg_oversampling`` and ``deep_supervision``.
        net_cfg: Selected network configuration, including pooling kernels.
        task_type: ``"binary"``, ``"multi-class"``, or ``"region_based"``.
        augment: Whether to apply the supplied augmentor.
        final_patch_size: Network input patch size. Defaults to ``patch_size``.
        oversample_foreground_percent: Fraction of batch slots reserved for
            foreground-centered crops, defaulting to nnU-Net's ``0.33``.
        ignore_class_ids: Source label IDs treated as ignored by preprocessing.
        case_cache_size: Maximum number of decompressed cases retained in an
            LRU cache. Multiple cases must fit within 256 MiB per stream;
            one case may be retained regardless of its size.
        previous_stage: Optional mapping from cascade case ID to a hard label
            map on the full-resolution grid. Foreground channels are appended
            after categorical spatial augmentation, not used as targets.
        regions: For region-based tasks, ordered groups of source IDs. Region
            channels are generated after the spatial warp, with a trailing
            valid-voxel channel if ignore IDs are configured.
        properties_dirname: Planned directory containing per-case sampling metadata.
        source_spatial_dims: Rank of the source cases from the plan, not the patch rank.
            Native 2D training stacks patches before JAX JIT augmentation. If the
            source rank is unknown, keep the per-patch path.

    Returns:
        Batches are ``(image_batch, label_batch)`` pairs. With deep supervision
        enabled, targets are a mapping keyed like the model outputs.
        Binary and sparse multiclass targets have a trailing singleton channel.
    """

    def __init__(
        self,
        case_files: Sequence[str | Path],
        batch_size: int,
        patch_size: Sequence[int],
        augmentor: Any,
        train_cfg: Any,
        net_cfg: Any,
        task_type: str = "multi_class",
        augment: bool = True,
        final_patch_size: Sequence[int] | None = None,
        oversample_foreground_percent: float = 0.33,
        ignore_class_ids: Sequence[int] | None = None,
        case_cache_size: int = 2,
        previous_stage: Mapping[str, Path] | None = None,
        regions: Sequence[Sequence[int]] = (),
        properties_dirname: str = "properties",
        *,
        source_spatial_dims: int | None = None,
    ) -> None:
        self.case_files = [Path(path) for path in case_files]
        self.batch_size = int(batch_size)
        self.patch_size = tuple(int(size) for size in patch_size)
        selected_final_patch_size = (
            self.patch_size if final_patch_size is None else final_patch_size
        )
        self.final_patch_size = tuple(int(size) for size in selected_final_patch_size)
        self.augmentor = augmentor
        self.train_cfg = train_cfg
        self.net_cfg = net_cfg
        self.task_type = task_type
        self.augment = augment
        self.oversample_foreground_percent = float(oversample_foreground_percent)
        self.ignore_class_ids = {int(value) for value in (ignore_class_ids or [])}
        self._label_pad_value = padding_label_id(self.ignore_class_ids)
        self.case_cache_size = int(case_cache_size)
        self.previous_stage = previous_stage
        self.regions = tuple(tuple(region) for region in regions)
        self.cascade_labels = getattr(net_cfg, "cascade_labels", ())
        self._read_normalization_mask = augment and bool(
            getattr(augmentor, "normalization_mask_channels", ())
        )
        self._case_cache: OrderedDict[Path, _LoadedCase] = OrderedDict()
        self._case_cache_lock = Lock()

        if not self.case_files:
            raise ValueError("Cannot sample nnU-Net batches from an empty case list.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if len(self.patch_size) not in (2, 3) or len(self.patch_size) != len(self.final_patch_size):
            raise ValueError("patch_size and final_patch_size must have matching 2D or 3D ranks.")
        if any(size < 1 for size in self.patch_size + self.final_patch_size):
            raise ValueError("Patch dimensions must be positive.")
        if not 0.0 <= self.oversample_foreground_percent <= 1.0:
            raise ValueError("oversample_foreground_percent must be between 0 and 1.")
        if self.case_cache_size < 0:
            raise ValueError("case_cache_size cannot be negative.")
        if previous_stage is not None and (len(self.patch_size) != 3 or not self.cascade_labels):
            raise ValueError("Previous-stage masks require a 3D cascade network configuration.")
        if self.task_type == "region_based" and not self.regions:
            raise ValueError("Region-based patch sampling requires ordered region definitions.")

        self._batch_augmentor = None
        if (
            source_spatial_dims == len(self.patch_size) == 2
            and augment
            and isinstance(augmentor, AugmentationPipeline)
            and augmentor.transform.jit_compile
            and keras.config.backend() == "jax"
        ):
            self._batch_augmentor = Native2DBatchAugmentor(augmentor, self.final_patch_size)

        self.properties_map = {}
        for case_file in self.case_files:
            properties_path = case_file.parent / properties_dirname / f"{case_file.stem}.json"
            if properties_path.is_file():
                with properties_path.open(encoding="utf-8") as stream:
                    self.properties_map[case_file] = json.load(stream)

    def __len__(self) -> int:
        """Return the configured number of batches per epoch."""
        return int(self.train_cfg.iters_per_epoch)

    def _load_case(self, case_file: Path) -> _LoadedCase:
        with self._case_cache_lock:
            cached = self._case_cache.get(case_file)
            if cached is not None:
                self._case_cache.move_to_end(case_file)
                return cached

        with np.load(case_file, allow_pickle=False) as archive:
            if "image" not in archive:
                raise ValueError(f"Preprocessed case {case_file} has no 'image' array.")
            if "label" not in archive:
                raise ValueError(
                    f"Training case {case_file} has no 'label' array; nnU-Net training requires labels."
                )

            image = np.array(archive["image"], dtype=np.float32, copy=True)
            label = np.array(archive["label"], copy=True)
            annotated_locations = (
                archive["annotated_locations"]
                if self.ignore_class_ids and "annotated_locations" in archive
                else None
            )

            mask = None
            if self._read_normalization_mask:
                if "normalization_mask" not in archive:
                    raise ValueError(
                        f"Case {case_file} has no normalization mask. "
                        "Run pipeline.preprocess() to refresh the cache."
                    )

                mask = archive["normalization_mask"]
                if mask.dtype != np.bool_ or mask.shape != image.shape[:-1]:
                    raise ValueError(f"Case {case_file} has an invalid normalization mask.")

        if self.task_type == "region_based" and label.ndim != image.ndim - 1:
            raise ValueError(
                f"Preprocessed case {case_file} must contain categorical region labels, "
                "not pre-encoded region channels. Run pipeline.preprocess() to refresh the cache."
            )

        if self.ignore_class_ids and annotated_locations is None:
            # An existing cache already has everything needed to build this index.
            scalar_labels = label[..., 0] if label.shape == (*image.shape[:-1], 1) else label
            annotated_locations = collect_annotated_locations(scalar_labels, self.ignore_class_ids)

        if self.previous_stage is not None:
            prior = load_previous_stage(self.previous_stage[case_file.stem], image.shape[:-1])
            if label.ndim == image.ndim - 1:
                label = label[..., None]
            label = np.concatenate((label, prior[..., None]), axis=-1)

        case = (image, label, mask, annotated_locations)
        if self.case_cache_size:
            # Keep decompression outside the lock shared by Grain reader threads.
            with self._case_cache_lock:
                case = self._case_cache.setdefault(case_file, case)
                self._case_cache.move_to_end(case_file)
                while len(self._case_cache) > self.case_cache_size or (
                    len(self._case_cache) > 1
                    and sum(
                        array.nbytes
                        for case in self._case_cache.values()
                        for array in case
                        if array is not None
                    )
                    > _CASE_CACHE_MAX_BYTES
                ):
                    self._case_cache.popitem(last=False)
        return case

    @staticmethod
    def _crop_and_pad(
        array: np.ndarray,
        lower: Sequence[int],
        patch_size: Sequence[int],
        value: int,
    ) -> np.ndarray:
        spatial_rank = len(patch_size)
        spatial_shape = array.shape[:spatial_rank]
        upper = [start + size for start, size in zip(lower, patch_size, strict=True)]
        source_lower = [max(0, start) for start in lower]
        source_upper = [min(dim, end) for dim, end in zip(spatial_shape, upper, strict=True)]
        slices = tuple(slice(start, end) for start, end in zip(source_lower, source_upper))
        cropped = array[slices + (slice(None),) * (array.ndim - spatial_rank)]
        pad_width = [
            (max(0, -start), max(0, end - dim))
            for start, end, dim in zip(lower, upper, spatial_shape, strict=True)
        ]
        pad_width.extend([(0, 0)] * (array.ndim - spatial_rank))
        if any(before or after for before, after in pad_width):
            cropped = np.pad(cropped, pad_width, mode="constant", constant_values=value)
        return cropped

    def _crop_patch(
        self,
        rng: random.Random,
        case_file: Path,
        slot: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        image, label, mask, annotated_locations = self._load_case(case_file)
        spatial_rank = len(self.patch_size)
        source_rank = image.ndim - 1
        if source_rank not in (2, 3) or source_rank < spatial_rank:
            raise ValueError(
                f"Preprocessed image {image.shape} cannot provide {spatial_rank}D patches."
            )
        if label.shape[:source_rank] != image.shape[:source_rank]:
            raise ValueError(f"Image and label spatial shapes differ for case {case_file}.")

        is_2d_from_3d = spatial_rank == 2 and source_rank == 3
        if is_2d_from_3d and self._batch_augmentor is not None:
            raise ValueError("Batch augmentation requires native 2D cases, not slices from 3D.")
        requested_patch_size = self.patch_size if self.augment else self.final_patch_size
        patch_size = (1, *requested_patch_size) if is_2d_from_3d else requested_patch_size
        final_patch_size = (1, *self.final_patch_size) if is_2d_from_3d else self.final_patch_size
        source_shape = image.shape[: len(patch_size)]
        need_to_pad = [
            patch - final for patch, final in zip(patch_size, final_patch_size, strict=True)
        ]
        for axis, size in enumerate(source_shape):
            if size + need_to_pad[axis] < patch_size[axis]:
                need_to_pad[axis] = patch_size[axis] - size

        # Match nnU-Net's floor division for odd padding amounts.
        lower_bounds = [-padding // 2 for padding in need_to_pad]
        upper_bounds = [
            size + padding // 2 + padding % 2 - patch
            for size, padding, patch in zip(source_shape, need_to_pad, patch_size, strict=True)
        ]

        oversample = bool(getattr(self.train_cfg, "use_fg_oversampling", True))
        force_foreground = oversample and slot >= round(
            self.batch_size * (1.0 - self.oversample_foreground_percent)
        )
        location = None
        if force_foreground:
            class_locations = self.properties_map.get(case_file, {}).get("class_locations", {})
            locations_by_class = [locations for locations in class_locations.values() if locations]
            if locations_by_class:
                location = rng.choice(rng.choice(locations_by_class))
        if location is None and annotated_locations is not None and annotated_locations.size:
            location = np.unravel_index(rng.choice(annotated_locations), source_shape)

        if location is not None:
            if len(location) != source_rank:
                raise ValueError(
                    f"Expected {source_rank}D sampling coordinates, got {location} in {case_file}."
                )
            lower = [
                max(low, int(coord) - patch // 2)
                for low, coord, patch in zip(lower_bounds, location, patch_size, strict=True)
            ]
        else:
            lower = [
                rng.randint(low, high) for low, high in zip(lower_bounds, upper_bounds, strict=True)
            ]
        if is_2d_from_3d:
            depth = int(location[0]) if location is not None else rng.randrange(image.shape[0])
            lower = lower[1:]
            image = image[depth]
            label = label[depth]
            patch_size = requested_patch_size

        image_patch = self._crop_and_pad(image, lower, patch_size, value=0).astype(
            np.float32, copy=False
        )
        mask_patch = None
        if mask is not None:
            if is_2d_from_3d:
                mask = mask[depth]
            mask_patch = self._crop_and_pad(mask, lower, patch_size, value=0)
        prior_patch = None
        if self.previous_stage is not None:
            prior_patch = self._crop_and_pad(
                label[..., -1], lower, patch_size, value=self._label_pad_value
            )
            label = label[..., 0]
        label_patch = self._crop_and_pad(label, lower, patch_size, value=self._label_pad_value)
        return image_patch, label_patch, mask_patch, prior_patch

    def _sample_patch(
        self,
        rng: random.Random,
        case_file: Path,
        slot: int,
        *,
        patch_key: tuple[int, int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        image_patch, label_patch, mask_patch, prior_patch = self._crop_patch(rng, case_file, slot)
        if self.augment and self.augmentor is not None:
            augmentation_kwargs = {}
            if patch_key is not None and isinstance(self.augmentor, AugmentationPipeline):
                augmentation_kwargs["patch_key"] = patch_key
            if mask_patch is not None:
                augmentation_kwargs["normalization_mask"] = mask_patch
            if prior_patch is not None:
                augmentation_kwargs["previous_stage"] = prior_patch
            image_patch, label_patch, *prior = self.augmentor(
                image_patch,
                label_patch,
                patch_size=self.final_patch_size,
                label_is_regions=False,
                **augmentation_kwargs,
            )
            image_patch = np.asarray(image_patch, dtype=np.float32)
            label_patch = np.asarray(label_patch)
            if prior:
                prior_patch = prior[0]

        if prior_patch is not None:
            # Only foreground IDs produce cascade channels, so padding is all-zero here.
            image_patch = append_previous_stage(
                image_patch, np.asarray(prior_patch), self.cascade_labels
            )
        return image_patch, self._finish_labels(label_patch)

    def _finish_labels(self, labels: np.ndarray) -> np.ndarray:
        # Resolve synthetic padding after the warp but before region/validity encoding.
        labels = np.where(labels == self._label_pad_value, 0, labels)
        if self.task_type == "region_based":
            labels = encode_regions(labels, self.regions, self.ignore_class_ids)
        return labels

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray | dict[str, np.ndarray]]:
        """Sample one batch using the batch index and the default seed."""
        return self._sample_batch(index, seed=0)

    def _sample_batch(
        self, index: int, *, seed: int
    ) -> tuple[np.ndarray, np.ndarray | dict[str, np.ndarray]]:
        rng = random.Random(f"{seed}:{index}")
        batch_images = []
        batch_labels = []
        batch_masks = []
        for slot in range(self.batch_size):
            case_file = rng.choice(self.case_files)
            if self._batch_augmentor is None:
                image, label = self._sample_patch(
                    rng, case_file, slot, patch_key=(seed, index, slot)
                )
            else:
                image, label, mask, _ = self._crop_patch(rng, case_file, slot)
                if mask is not None:
                    batch_masks.append(mask)
            batch_images.append(image)
            batch_labels.append(label)

        image_batch = np.stack(batch_images, axis=0).astype(np.float32, copy=False)
        label_batch = np.stack(batch_labels, axis=0)
        if self._batch_augmentor is not None:
            image_batch, label_batch = self._batch_augmentor(
                image_batch,
                label_batch,
                np.stack(batch_masks) if batch_masks else None,
                seed=seed,
                index=index,
            )
            label_batch = self._finish_labels(label_batch)
        # Keep categorical targets in int32 for TensorFlow GPU kernels. Region
        # targets remain float32 because they represent overlapping channels.
        label_dtype = np.float32 if self.task_type == "region_based" else np.int32
        label_batch = label_batch.astype(label_dtype, copy=False)
        if label_batch.ndim == image_batch.ndim - 1:
            label_batch = label_batch[..., None]

        if self.train_cfg.deep_supervision and self.net_cfg and self.net_cfg.deep_supervision:
            return image_batch, self._make_deep_supervision_targets(label_batch)
        return image_batch, label_batch

    def _make_deep_supervision_targets(self, labels: np.ndarray) -> dict[str, np.ndarray]:
        """Gather upstream nearest-exact samples directly from the full-resolution targets."""
        targets = {"final": labels}
        pool_kernels = getattr(self.net_cfg, "pool_op_kernel_sizes", None) or []
        spatial_shape = labels.shape[1 : 1 + len(self.patch_size)]
        cumulative = np.ones(len(spatial_shape), dtype=np.int64)
        for index in range(self.net_cfg.n_pooling - 1):
            cumulative *= pool_kernels[index] if index < len(pool_kernels) else 2
            output_shape = tuple(
                round(size / int(stride))
                for size, stride in zip(spatial_shape, cumulative, strict=True)
            )
            if any(size < 1 for size in output_shape):
                raise ValueError(
                    f"Deep-supervision target aux_{index} has empty shape {output_shape}."
                )
            if output_shape == spatial_shape:
                targets[f"aux_{index}"] = labels
                continue
            # Look up the input voxel containing each output voxel center, without casting IDs.
            grid = np.ix_(
                *[
                    (2 * np.arange(out, dtype=np.int64) + 1) * size // (2 * out)
                    for size, out in zip(spatial_shape, output_shape, strict=True)
                ]
            )
            targets[f"aux_{index}"] = labels[(slice(None), *grid)]
        return targets


class PatchBatchSource:
    """Expose an nnU-Net patch dataset as a Grain random-access source."""

    def __init__(self, patch_dataset: nnUNetDataset, *, seed: int = 0) -> None:
        self.patch_dataset = patch_dataset
        self.seed = seed

    def __len__(self) -> int:
        return len(self.patch_dataset)

    def __getitem__(self, index: int) -> Any:
        return self.patch_dataset._sample_batch(index, seed=self.seed)

    def _sample_epoch_slot(self, index: int, slot: int) -> Any:
        # Keep the shuffled slot but include the epoch in its sampling key.
        epoch, _ = divmod(index, len(self))
        return self[epoch * len(self) + slot]


def build_pygrain_dataset(
    patch_dataset: nnUNetDataset,
    *,
    shuffle: bool = False,
    seed: int = 0,
    num_threads: int = 4,
    prefetch_buffer_size: int | None = None,
    num_epochs: int = 1,
    start_epoch: int = 0,
) -> Any:
    """Wrap complete nnU-Net patch batches in a PyGrain iterator.

    Args:
        patch_dataset: Random-access dataset yielding complete batches.
        shuffle: Whether to shuffle batch order.
        seed: Seed for case/crop selection and Grain shuffle order.
        num_threads: Number of Grain reader threads.
        prefetch_buffer_size: Maximum number of batches Grain can schedule
            ahead. ``None`` uses Grain's default.
        num_epochs: Total epoch horizon, including any skipped epochs. When shuffling,
            Grain reseeds the shuffle on each repeat.
        start_epoch: Zero-based first epoch to sample. Earlier epochs are not read.

    Returns:
        PyGrain iterator yielding ``(image_batch, label_batch)`` pairs.

    Raises:
        ImportError: If the optional ``grain`` package is not installed.
        ValueError: If the reader count, prefetch buffer size, or epoch range is invalid.
    """
    if num_threads < 1:
        raise ValueError("num_threads must be positive.")
    if prefetch_buffer_size is not None and (
        type(prefetch_buffer_size) is not int or prefetch_buffer_size < 1
    ):
        raise ValueError("prefetch_buffer_size must be a positive integer or None.")
    if num_epochs < 1:
        raise ValueError("num_epochs must be positive.")
    if type(start_epoch) is not int or not 0 <= start_epoch < num_epochs:
        raise ValueError("start_epoch must be an integer in [0, num_epochs).")
    try:
        import grain.python as pygrain
    except ImportError as exc:
        raise ImportError(
            "PyGrain is required for nnU-Net training inputs. Install it with "
            "`pip install 'medicai[nnunet]'` or `pip install grain`."
        ) from exc

    source = PatchBatchSource(patch_dataset, seed=seed)
    dataset = pygrain.MapDataset.range(len(source))
    if shuffle:
        dataset = dataset.shuffle(seed=seed)
    if num_epochs > 1:
        dataset = dataset.repeat(num_epochs)
    dataset = dataset.map_with_index(source._sample_epoch_slot)
    if start_epoch:
        # Slice after indexing so both shuffle and augmentation keep their absolute epoch keys.
        dataset = dataset[start_epoch * len(source) :]
    read_kwargs = {"num_threads": num_threads}
    if prefetch_buffer_size is not None:
        read_kwargs["prefetch_buffer_size"] = prefetch_buffer_size
    return dataset.to_iter_dataset(read_options=pygrain.ReadOptions(**read_kwargs))


__all__ = ["nnUNetDataset", "PatchBatchSource", "build_pygrain_dataset"]
