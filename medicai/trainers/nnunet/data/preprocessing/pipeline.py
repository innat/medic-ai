import concurrent.futures
import hashlib
import json
import multiprocessing
from collections.abc import Collection, Mapping, Sequence
from functools import partial
from pathlib import Path

import keras
import numpy as np
from keras import ops
from tqdm import tqdm

from medicai.trainers.nnunet.data.metadata.labels import (
    _collect_annotated_locations,
    _sample_voxel_locations,
)
from medicai.trainers.nnunet.data.metadata.manifest import DatasetManifest, _layout_spatial_dims
from medicai.trainers.nnunet.data.preprocessing.normalization import (
    _normalization_mask,
    get_normalizer,
)
from medicai.trainers.nnunet.data.preprocessing.resampling import (
    _coarse_axis,
    _resize_label_memberships,
    _resize_spatial,
    _resize_spline_image,
    compute_zoom_factors,
)
from medicai.trainers.nnunet.utils.config import (
    _LEGACY_NORMALIZATION_VERSION,
    PreprocessedCaseProperties,
    _spatial_permutation,
    _validate_image_resampling,
)
from medicai.trainers.nnunet.utils.io import (
    collapse_single_channel,
    ensure_spacing,
    get_spatial_shape,
    infer_spatial_dims,
    load_medical_image,
    normalize_layout,
    normalize_layout_and_spacing,
    save_npz,
)

_FOREGROUND_SAMPLING_VERSION = 1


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


def _bbox_to_list(bbox: tuple[slice, ...]) -> list[list[int]]:
    return [[int(s.start), int(s.stop)] for s in bbox]


def _collect_class_locations(
    label: np.ndarray | None,
    task_type: str = "multi-class",
    target_class_ids: Sequence[int] | None = None,
    ignore_class_ids: Collection[int] | None = None,
    *,
    regions: Mapping[str, Sequence[int]] | Sequence[Sequence[int]] | None = None,
) -> dict[str, list[list[int]]]:
    """Sample independent foreground pools per class or overlapping region."""
    if label is None:
        return {}

    ignore_class_ids = tuple(ignore_class_ids or ())
    class_locations: dict[str, list[list[int]]] = {}
    rng = np.random.default_rng(1234)

    def collect(class_id: int, foreground: np.ndarray) -> None:
        sampled = _sample_voxel_locations(foreground, rng)
        if sampled.size:
            coords = np.unravel_index(sampled, foreground.shape)
            class_locations[str(class_id)] = np.stack(coords, axis=-1).tolist()

    if task_type == "region_based":
        definitions = list(regions.values()) if isinstance(regions, Mapping) else regions
        if not definitions:
            raise ValueError("Region-based preprocessing requires at least one region definition.")
        valid = ~np.isin(label, ignore_class_ids) if ignore_class_ids else None
        for region_id, members in enumerate(definitions, start=1):
            foreground = np.isin(label, members)
            if valid is not None:
                foreground &= valid
            collect(region_id, foreground)
        return class_locations

    if task_type == "multi-label" and label.ndim >= 3:
        class_ids = target_class_ids or range(1, label.shape[-1] + 1)
        for channel, class_id in enumerate(class_ids):
            values = label[..., channel]
            collect(class_id, (values > 0) & ~np.isin(values, ignore_class_ids))
        return class_locations

    for class_id in np.unique(label):
        if class_id > 0 and class_id not in ignore_class_ids:
            collect(int(class_id), label == class_id)
    return class_locations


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


def _resampled_shape(spatial_shape, original_spacing, target_spacing, configuration):
    rank = len(spatial_shape)
    sliced_volume = configuration == "2d" and rank == 3
    target_ranks = (2, 3) if sliced_volume else (rank,)
    if (
        rank not in (2, 3)
        or len(original_spacing) != rank
        or len(target_spacing) not in target_ranks
    ):
        raise ValueError("Expected matching 2D or 3D spatial shape and spacing.")
    if sliced_volume:
        zoom = compute_zoom_factors(original_spacing[-2:], target_spacing[-2:])
        zoom = (1, *zoom)
    else:
        zoom = compute_zoom_factors(original_spacing, target_spacing)
    return tuple(
        max(1, int(round(size * factor))) for size, factor in zip(spatial_shape, zoom, strict=True)
    )


def _resample_channels(
    images,
    original_spacing,
    target_spacing,
    configuration,
    *,
    separate_coarse_axis=False,
    image_resampling: str = "linear",
):
    _validate_image_resampling(image_resampling)
    target_shape = _resampled_shape(
        images[0].shape, original_spacing, target_spacing, configuration
    )
    axis = _coarse_axis(original_spacing, target_spacing) if separate_coarse_axis else None
    if image_resampling == "cubic_spline":
        if configuration == "2d" and len(target_shape) == 3:
            axis = 0
        with keras.device("cpu"):
            return [
                ops.convert_to_numpy(
                    _resize_spline_image(
                        ops.convert_to_tensor(image[..., None]), target_shape, coarse_axis=axis
                    )
                )[..., 0]
                for image in images
            ]
    return [
        _resize_spatial(image[..., None], target_shape, coarse_axis=axis)[..., 0]
        for image in images
    ]


def _normalize_and_resample_images(
    image_stack,
    original_spacing,
    target_spacing,
    configuration,
    modalities,
    normalization_schemes,
    intensity_stats,
    use_mask_for_norm,
    *,
    separate_coarse_axis=False,
    image_resampling: str = "linear",
    normalization_mask: np.ndarray | None = None,
    normalization_version: int = _LEGACY_NORMALIZATION_VERSION,
):
    """Apply the same modality normalization and spacing in training and inference."""
    use_mask_for_norm = use_mask_for_norm or {}
    if normalization_mask is None and any(use_mask_for_norm.values()):
        normalization_mask = _normalization_mask(image_stack, normalization_version)
    normalized_channels = []
    for index, modality in enumerate(modalities):
        scheme = normalization_schemes[index] if index < len(normalization_schemes) else "z_score"
        use_mask = use_mask_for_norm.get(modality, False)
        normalizer = get_normalizer(
            scheme,
            stats=intensity_stats.get(modality),
            use_mask_for_norm=use_mask,
            normalization_version=normalization_version,
        )
        kwargs = {"mask": normalization_mask} if use_mask else {}
        normalized_channels.append(normalizer(image_stack[..., index], **kwargs))
    resampled = _resample_channels(
        normalized_channels,
        original_spacing,
        target_spacing,
        configuration,
        separate_coarse_axis=separate_coarse_axis,
        image_resampling=image_resampling,
    )
    return np.stack(resampled, axis=-1).astype(np.float32)


def _resample_label_map(
    label,
    original_spacing,
    target_spacing,
    configuration,
    *,
    separate_coarse_axis=False,
    class_ids: tuple[int, ...] | None = None,
):
    target_shape = _resampled_shape(label.shape, original_spacing, target_spacing, configuration)

    axis = _coarse_axis(original_spacing, target_spacing) if separate_coarse_axis else None
    if class_ids is not None:
        if configuration == "2d" and label.ndim == 3:
            axis = 0  # Resize within each slice, not between slices.
        # Cache preparation runs on CPU; the tensor resampler does not select a device.
        with keras.device("cpu"):
            result = _resize_label_memberships(
                ops.convert_to_tensor(label, dtype="int32"), target_shape, class_ids, coarse_axis=axis
            )
            return ops.convert_to_numpy(result).astype(np.int64)
    result = _resize_spatial(label[..., None], target_shape, nearest=True, coarse_axis=axis)
    return result[..., 0].astype(np.int64)


def _load_image_channels(
    image_paths,
    expected_spatial_dims=None,
    original_spacing_override=None,
    image_layout=None,
):
    images = []
    original_spacing = None
    original_shape = None
    source_affine = None
    source_affine_path = None
    spatial_dims = expected_spatial_dims

    for img_path in image_paths:
        img, affine, _, loaded_spacing = load_medical_image(
            img_path,
        )
        if (
            not np.issubdtype(img.dtype, np.number)
            or np.iscomplexobj(img)
            or not np.all(np.isfinite(img))
        ):
            raise ValueError(f"Image {img_path} must contain finite numeric values.")
        candidate_spacing = (
            original_spacing_override if original_spacing_override is not None else loaded_spacing
        )
        image_dims = _layout_spatial_dims(image_layout, field_name="Image layout")
        if image_dims is None:
            image_dims = infer_spatial_dims(img, spacing=candidate_spacing)
        if spatial_dims is None:
            spatial_dims = image_dims
        img, candidate_spacing = normalize_layout_and_spacing(
            img,
            spatial_dims,
            spacing=candidate_spacing,
            layout=image_layout,
        )
        img = collapse_single_channel(img, spatial_dims)
        image_shape = get_spatial_shape(img, spatial_dims)
        is_nifti = str(img_path).lower().endswith((".nii", ".nii.gz"))

        if original_shape is not None and image_shape != original_shape:
            raise ValueError(
                f"Image modality {img_path} has spatial shape {image_shape}; "
                f"expected {original_shape}; does not match the other modalities."
            )
        if is_nifti:
            affine = np.asarray(affine, dtype=np.float64)
            if source_affine is None:
                source_affine = affine
                source_affine_path = img_path
            elif not np.allclose(affine, source_affine, rtol=1e-5, atol=1e-5):
                raise ValueError(
                    f"NIfTI modality {img_path} has an affine that does not match "
                    f"{source_affine_path}. Register/resample modalities to a common geometry "
                    "first."
                )

        if original_spacing is None:
            original_spacing = ensure_spacing(candidate_spacing, spatial_dims)
            original_shape = image_shape
        else:
            modality_spacing = ensure_spacing(candidate_spacing, spatial_dims)
            if not np.allclose(
                modality_spacing,
                original_spacing,
                rtol=1e-5,
                atol=1e-5,
            ):
                raise ValueError(
                    f"Image modality {img_path} has spacing {modality_spacing}; "
                    f"expected {original_spacing} to match the other modalities."
                )

        if img.ndim > spatial_dims:
            n_channels = img.shape[-1]
            for chan_idx in range(n_channels):
                images.append(img[..., chan_idx])
        else:
            images.append(img.astype(np.float32))

    return images, original_spacing, original_shape, spatial_dims, source_affine


def _validate_label_alignment(
    label_paths,
    image_shape,
    image_affine,
    spatial_dims,
    original_spacing,
    original_spacing_override=None,
    label_layout=None,
):
    """Fail early when a label map is not aligned with its image volume."""
    if label_paths is None:
        return
    label_path = label_paths[0] if isinstance(label_paths, list) else label_paths
    label, affine, _, label_spacing = load_medical_image(label_path)
    expected_label_spacing = original_spacing
    if label_layout is not None:
        target_axes = "HW" if spatial_dims == 2 else "DHW"
        label_axes = label_layout.upper().replace("C", "")
        if len(label_axes) == spatial_dims and set(label_axes) == set(target_axes):
            expected_label_spacing = tuple(
                original_spacing[target_axes.index(axis)] for axis in label_axes
            )
    candidate_spacing = (
        expected_label_spacing
        if original_spacing_override is not None or label_spacing is None
        else label_spacing
    )
    label_dims = infer_spatial_dims(
        label, spacing=candidate_spacing, is_3d=spatial_dims == 3
    )
    label, candidate_spacing = normalize_layout_and_spacing(
        label,
        label_dims,
        spacing=candidate_spacing,
        layout=label_layout,
    )
    label = collapse_single_channel(label, label_dims)
    label_shape = get_spatial_shape(label, label_dims)
    if spatial_dims == 2 and label.ndim != 2:
        raise ValueError(f"Native 2D label {label_path} must contain one categorical ID per pixel.")
    if label_dims != spatial_dims or label_shape != image_shape:
        raise ValueError(
            f"Label {label_path} has spatial shape {label_shape} ({label_dims}D); "
            f"expected {image_shape} ({spatial_dims}D) to match its image."
        )

    is_nifti = str(label_path).lower().endswith((".nii", ".nii.gz"))
    if image_affine is not None:
        if not is_nifti or not np.allclose(
            np.asarray(affine, dtype=np.float64), image_affine, rtol=1e-5, atol=1e-5
        ):
            raise ValueError(
                f"Label {label_path} does not share the image NIfTI affine. "
                "Register/resample the label to the image geometry first."
            )
    if candidate_spacing is not None and not np.allclose(
        ensure_spacing(candidate_spacing, spatial_dims),
        original_spacing,
        rtol=1e-5,
        atol=1e-5,
    ):
        raise ValueError(
            f"Label {label_path} spacing {candidate_spacing} does not match "
            f"image spacing {original_spacing}."
        )


def _load_labels(
    label_paths,
    spatial_dims,
    task_type,
    ignore_class_ids,
    target_class_ids,
    original_spacing_override=None,
    label_layout=None,
    label_output="auto",
    *,
    encode_targets: bool = True,
):
    if label_paths is None:
        return None

    ignore_class_ids = ignore_class_ids if ignore_class_ids is not None else []

    if task_type == "multi-label" and label_output != "regions":
        label_list = label_paths if isinstance(label_paths, list) else [label_paths]
        if len(label_list) == 1:
            label_data, _, _, label_spacing = load_medical_image(
                label_list[0],
            )
            candidate_spacing = (
                original_spacing_override
                if original_spacing_override is not None
                else label_spacing
            )
            label_dims = infer_spatial_dims(label_data, spacing=candidate_spacing)
            label_dims = max(label_dims, spatial_dims)
            label_data = normalize_layout(
                label_data,
                label_dims,
                layout=label_layout,
            )
            label_data = collapse_single_channel(
                label_data,
                label_dims,
            )
            if label_data.ndim > label_dims:
                label_data = label_data[..., 0]
            class_ids = (
                target_class_ids if target_class_ids else list(range(1, int(label_data.max()) + 1))
            )
            label_channels = [(label_data == class_id).astype(np.int64) for class_id in class_ids]
            return np.stack(label_channels, axis=-1)

        label_channels = []
        for label_path in label_list:
            label_data, _, _, label_spacing = load_medical_image(
                label_path,
            )
            candidate_spacing = (
                original_spacing_override
                if original_spacing_override is not None
                else label_spacing
            )
            label_dims = infer_spatial_dims(label_data, spacing=candidate_spacing)
            label_dims = max(label_dims, spatial_dims)
            label_data = normalize_layout(
                label_data,
                label_dims,
                layout=label_layout,
            )
            label_data = collapse_single_channel(
                label_data,
                label_dims,
            )
            if label_data.ndim > label_dims:
                label_data = label_data[..., 0]
            label_channels.append((label_data > 0).astype(np.int64))
        return np.stack(label_channels, axis=-1)

    label_path = label_paths[0] if isinstance(label_paths, list) else label_paths
    label_data, _, _, label_spacing = load_medical_image(
        label_path,
    )
    candidate_spacing = (
        original_spacing_override if original_spacing_override is not None else label_spacing
    )
    label_dims = infer_spatial_dims(label_data, spacing=candidate_spacing)
    label_dims = max(label_dims, spatial_dims)
    label_data = normalize_layout(
        label_data,
        label_dims,
        layout=label_layout,
    )
    label_data = collapse_single_channel(label_data, label_dims)

    if label_data.ndim > label_dims:
        label_data = label_data[..., 0]

    label_data = label_data.astype(np.int64)
    if not encode_targets:
        return label_data
    return _encode_label_targets(label_data, task_type, ignore_class_ids, target_class_ids)


def _encode_label_targets(label_data, task_type, ignore_class_ids, target_class_ids):
    if task_type == "binary":
        positive_ids = target_class_ids if target_class_ids else [1]
        binary_mask = np.zeros_like(label_data, dtype=np.int64)
        for class_id in positive_ids:
            binary_mask[label_data == class_id] = 1
        for ignored_id in ignore_class_ids:
            binary_mask[label_data == ignored_id] = ignored_id
        return binary_mask

    return label_data


def preprocess_case(
    image_paths,
    label_paths,
    target_spacing,
    normalization_schemes,
    intensity_stats,
    modalities,
    output_path,
    configuration="3d_fullres",
    do_crop=True,
    properties_output_path=None,
    ignore_class_ids=None,
    target_class_ids=None,
    item_type="multi-class",
    original_spacing_override=None,
    image_layout=None,
    label_layout=None,
    label_output=None,
    regions=None,
    use_mask_for_norm=None,
    source_hashes=None,
    cache_signature=None,
    transpose_forward=None,
    separate_coarse_axis: bool = False,
    label_class_ids: tuple[int, ...] | None = None,
    image_resampling: str = "linear",
    normalization_version: int = _LEGACY_NORMALIZATION_VERSION,
):
    output_path = Path(output_path)
    properties_output_path = (
        Path(properties_output_path)
        if properties_output_path is not None
        else output_path.with_suffix(".json")
    )

    images, original_spacing, original_shape, spatial_dims, source_affine = _load_image_channels(
        image_paths=image_paths,
        original_spacing_override=original_spacing_override,
        image_layout=image_layout,
    )
    if not images:
        raise ValueError("No image channels found for case preprocessing.")
    order = _spatial_permutation(transpose_forward, spatial_dims)

    _validate_label_alignment(
        label_paths=label_paths,
        image_shape=original_shape,
        image_affine=source_affine,
        spatial_dims=spatial_dims,
        original_spacing=original_spacing,
        original_spacing_override=original_spacing_override,
        label_layout=label_layout,
    )

    target_spacing = ensure_spacing(target_spacing, spatial_dims)
    region_based = item_type == "region_based" or label_output == "regions"
    label = _load_labels(
        label_paths=label_paths,
        spatial_dims=spatial_dims,
        task_type=item_type,
        ignore_class_ids=ignore_class_ids,
        target_class_ids=target_class_ids,
        original_spacing_override=original_spacing_override,
        label_layout=label_layout,
        label_output=label_output,
        encode_targets=label_class_ids is None and not region_based,
    )
    # Official nnU-Net order: crop → normalize → resample
    # "normalization MUST happen before resampling or we get huge problems
    #  with resampled nonzero masks no longer fitting the images perfectly!"

    # 1. Stack channels
    image_stack = np.stack(images, axis=-1)
    shape_before_cropping = get_spatial_shape(image_stack, spatial_dims)

    # 2. Crop to nonzero region
    if do_crop:
        image_stack, label, bbox = crop_to_nonzero(
            image_stack,
            label,
            spatial_dims=spatial_dims,
        )
        bbox_list = _bbox_to_list(bbox)
    else:
        bbox_list = [[0, int(s)] for s in shape_before_cropping]

    # Keep the crop box in source array coordinates for prediction export.
    image_stack = image_stack.transpose((*order, spatial_dims))
    if label is not None:
        label = label.transpose((*order, *range(spatial_dims, label.ndim)))
    planned_source_spacing = [original_spacing[i] for i in order]
    shape_after_cropping = get_spatial_shape(image_stack, spatial_dims)

    normalization_mask = (
        _normalization_mask(image_stack, normalization_version)
        if any((use_mask_for_norm or {}).values())
        else None
    )
    image_stack = _normalize_and_resample_images(
        image_stack=image_stack,
        original_spacing=planned_source_spacing,
        target_spacing=target_spacing,
        configuration=configuration,
        modalities=modalities,
        normalization_schemes=normalization_schemes,
        intensity_stats=intensity_stats,
        use_mask_for_norm=use_mask_for_norm,
        separate_coarse_axis=separate_coarse_axis,
        image_resampling=image_resampling,
        normalization_mask=normalization_mask,
        normalization_version=normalization_version,
    )

    if label is not None:
        if label_class_ids is not None:
            label = _resample_label_map(
                label,
                planned_source_spacing,
                target_spacing,
                configuration,
                separate_coarse_axis=separate_coarse_axis,
                class_ids=label_class_ids,
            )
            if not region_based:
                label = _encode_label_targets(
                    label, item_type, ignore_class_ids or [], target_class_ids
                )
        elif item_type in {"multi-label", "region_based"} and label.ndim > spatial_dims:
            n_channels = label.shape[-1]
            label_channels = []
            for chan_idx in range(n_channels):
                label_channels.append(
                    _resample_label_map(
                        label[..., chan_idx],
                        planned_source_spacing,
                        target_spacing,
                        configuration,
                        separate_coarse_axis=separate_coarse_axis,
                    )
                )
            label = np.stack(label_channels, axis=-1)
        else:
            label = _resample_label_map(
                label,
                planned_source_spacing,
                target_spacing,
                configuration,
                separate_coarse_axis=separate_coarse_axis,
            )

    class_locations = _collect_class_locations(
        label,
        task_type="region_based" if region_based else item_type,
        target_class_ids=target_class_ids,
        ignore_class_ids=ignore_class_ids,
        regions=regions,
    )

    shape_after_resampling = get_spatial_shape(image_stack, spatial_dims)
    metadata_target_spacing = list(target_spacing)
    if configuration == "2d" and spatial_dims == 3:
        metadata_target_spacing = [planned_source_spacing[0], *target_spacing[-2:]]

    save_dict = {
        "image": image_stack,
        "spacing": np.asarray(metadata_target_spacing, dtype=np.float32),
    }
    if label is not None:
        save_dict["label"] = label.astype(np.int64)
        if ignore_class_ids and label.ndim == spatial_dims:
            save_dict["annotated_locations"] = _collect_annotated_locations(label, ignore_class_ids)
    if normalization_mask is not None:
        if configuration == "2d" and spatial_dims == 3:
            coarse_axis = 0
        else:
            coarse_axis = (
                _coarse_axis(planned_source_spacing, target_spacing) if separate_coarse_axis else None
            )
        save_dict["normalization_mask"] = _resize_spatial(
            normalization_mask[..., None].astype(np.float32),
            tuple(shape_after_resampling),
            nearest=True,
            coarse_axis=coarse_axis,
        )[..., 0].astype(bool)
    save_npz(save_dict, output_path)

    properties = PreprocessedCaseProperties(
        case_id=output_path.stem,
        original_spacing=[float(s) for s in original_spacing],
        target_spacing=[float(s) for s in metadata_target_spacing],
        original_shape=[int(s) for s in original_shape],
        shape_after_resampling=[int(s) for s in shape_after_resampling],
        shape_after_cropping=[int(s) for s in shape_after_cropping],
        bbox=bbox_list,
        modalities=list(modalities),
        normalization_schemes=list(normalization_schemes),
        image_files=[str(Path(p)) for p in image_paths],
        label_file=(
            None
            if label_paths is None
            else (
                [str(Path(p)) for p in label_paths]
                if isinstance(label_paths, list)
                else str(label_paths)
            )
        ),
        class_locations=class_locations,
        foreground_sampling_version=_FOREGROUND_SAMPLING_VERSION,
        item_type=item_type,
        spatial_dims=spatial_dims,
        source_affine=source_affine.tolist() if source_affine is not None else None,
        source_layout=image_layout,
        source_spacing=(
            [float(value) for value in original_spacing_override]
            if original_spacing_override is not None
            else None
        ),
        source_hashes=source_hashes,
        cache_signature=cache_signature,
        transpose_forward=order,
        separate_coarse_axis=separate_coarse_axis,
        label_aware_resampling=label_class_ids is not None,
        image_resampling=image_resampling,
        has_normalization_mask=normalization_mask is not None,
        normalization_version=normalization_version,
    )
    properties.to_json(properties_output_path)

    return {
        "image": image_stack,
        "label": label,
        "spacing": metadata_target_spacing,
        "properties": properties,
    }


def _hash_source_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _process_item_helper(
    item,
    output_dir,
    properties_dir,
    manifest,
    target_spacing,
    plan,
    fingerprint,
    configuration,
    incremental,
):
    output_path = output_dir / f"{item.case_id}.npz"
    properties_output_path = properties_dir / f"{item.case_id}.json"
    image_layout = item.image_layout or manifest.image_layout
    label_layout = item.label_layout or manifest.label_layout
    label_output = item.label_output or manifest.label_output
    item_type = item.task_type or manifest.task_type
    regions = item.regions or manifest.regions
    label_paths = item.labels if isinstance(item.labels, list) else [item.labels]
    source_paths = [*item.images, *(path for path in label_paths if path is not None)]
    source_hashes = {str(path): _hash_source_file(path) for path in source_paths}
    signature_data = {
        "cache_version": 3 if label_output == "regions" else 1,
        "source_hashes": source_hashes,
        "configuration": configuration,
        "target_spacing": list(target_spacing),
        "normalization_schemes": list(plan.normalization_schemes),
        "intensity_stats": fingerprint.intensity_stats,
        "use_mask_for_norm": fingerprint.use_mask_for_norm,
        "modalities": list(fingerprint.modalities),
        "task_type": item_type,
        "ignore_class_ids": manifest.ignore_class_ids,
        "target_class_ids": manifest.target_class_ids,
        "label_output": label_output,
        "regions": regions,
        "spacing": item.spacing,
        "image_layout": image_layout,
        "label_layout": label_layout,
    }
    if plan.transpose_forward != list(range(len(plan.transpose_forward))):
        signature_data["transpose_forward"] = plan.transpose_forward
    separate_coarse_axis = plan.uses_separate_coarse_axis(configuration)
    if separate_coarse_axis:
        signature_data["separate_coarse_axis"] = True
    if plan.image_resampling != "linear":
        signature_data["image_resampling"] = plan.image_resampling
    if plan.normalization_version != _LEGACY_NORMALIZATION_VERSION:
        signature_data["normalization_version"] = plan.normalization_version
    needs_mask = any(fingerprint.use_mask_for_norm.values())
    if needs_mask:
        signature_data["normalization_mask_version"] = 1
    label_class_ids = None
    if plan.label_aware_resampling:
        label_class_ids = tuple(
            sorted(set(manifest.task.labels.values()) | set(manifest.ignore_class_ids))
        )
        bounds = np.iinfo(np.int32)
        if label_class_ids[0] < bounds.min or label_class_ids[-1] > bounds.max:
            raise ValueError("Label-aware resampling requires label IDs representable as int32.")
        signature_data["label_aware_resampling"] = True
        signature_data["label_class_ids"] = label_class_ids
        signature_data["label_weight_version"] = 2  # Exact half-pixel membership threshold.
    cache_signature = hashlib.sha256(
        json.dumps(signature_data, sort_keys=True, default=str, separators=(",", ":")).encode()
    ).hexdigest()
    if incremental and output_path.exists() and properties_output_path.exists():
        try:
            cached = PreprocessedCaseProperties.from_json(properties_output_path)
            with np.load(output_path, allow_pickle=False) as cache:
                valid_cache = "image" in cache and "spacing" in cache
                if needs_mask:
                    valid_cache &= cached.has_normalization_mask and "normalization_mask" in cache
                if (
                    cached.cache_signature == cache_signature
                    and cached.image_resampling == plan.image_resampling
                    and cached.normalization_version == plan.normalization_version
                    and valid_cache
                ):
                    refresh = cached.foreground_sampling_version < _FOREGROUND_SAMPLING_VERSION
                    if refresh:
                        cached.class_locations = _collect_class_locations(
                            cache["label"] if "label" in cache else None,
                            task_type="region_based" if label_output == "regions" else item_type,
                            target_class_ids=manifest.target_class_ids,
                            ignore_class_ids=manifest.ignore_class_ids,
                            regions=regions,
                        )
                        cached.foreground_sampling_version = _FOREGROUND_SAMPLING_VERSION
                        cached.to_json(properties_output_path)
                    return {
                        "case_id": item.case_id,
                        "status": "skipped",
                        "refreshed_sampling": refresh,
                    }
        except Exception:
            pass
    preprocess_case(
        image_paths=[Path(p) for p in item.images],
        label_paths=item.labels,
        target_spacing=target_spacing,
        normalization_schemes=plan.normalization_schemes,
        intensity_stats=fingerprint.intensity_stats,
        modalities=fingerprint.modalities,
        output_path=output_path,
        configuration=configuration,
        do_crop=True,
        properties_output_path=properties_output_path,
        ignore_class_ids=manifest.ignore_class_ids,
        target_class_ids=manifest.target_class_ids,
        item_type=item_type,
        original_spacing_override=item.spacing,
        image_layout=image_layout,
        label_layout=label_layout,
        label_output=label_output,
        regions=regions,
        use_mask_for_norm=fingerprint.use_mask_for_norm,
        source_hashes=source_hashes,
        cache_signature=cache_signature,
        transpose_forward=plan.transpose_forward,
        separate_coarse_axis=separate_coarse_axis,
        label_class_ids=label_class_ids,
        image_resampling=plan.image_resampling,
        normalization_version=plan.normalization_version,
    )
    return {"case_id": item.case_id, "status": "processed"}


def preprocess_dataset(
    fingerprint,
    plan,
    output_dir,
    configuration="3d_fullres",
    max_cases=None,
    manifest_file=None,
    num_workers=None,
    incremental=True,
):

    output_dir = Path(output_dir) / configuration
    properties_dir = output_dir / plan.preprocessed_properties_dirname
    output_dir.mkdir(parents=True, exist_ok=True)
    properties_dir.mkdir(parents=True, exist_ok=True)

    net_cfg_map = {
        "3d_fullres": plan.plan_3d_fullres,
        "3d_lowres": plan.plan_3d_lowres,
        "2d": plan.plan_2d,
    }
    net_cfg = net_cfg_map.get(configuration)
    if net_cfg is None:
        raise ValueError(
            f"Plan does not contain configuration '{configuration}'. "
            f"Available: {[k for k, v in net_cfg_map.items() if v is not None]}"
        )

    target_spacing = net_cfg.target_spacing or plan.target_spacing

    if manifest_file is None or not Path(manifest_file).exists():
        raise ValueError(
            "manifest_file must be provided for preprocessing. "
            "Legacy MSD layout is no longer supported."
        )

    manifest = DatasetManifest.from_json(manifest_file)
    if max_cases is not None and max_cases < 0:
        raise ValueError("max_cases must be non-negative or None.")
    if num_workers is not None and num_workers < 1:
        raise ValueError("num_workers must be a positive integer or None.")
    items = manifest.items if max_cases is None else manifest.items[:max_cases]

    worker_fn = partial(
        _process_item_helper,
        output_dir=output_dir,
        properties_dir=properties_dir,
        manifest=manifest,
        target_spacing=target_spacing,
        plan=plan,
        fingerprint=fingerprint,
        configuration=configuration,
        incremental=incremental,
    )

    workers = num_workers if num_workers is not None else max(1, multiprocessing.cpu_count() - 1)
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(
                tqdm(
                    executor.map(worker_fn, items),
                    total=len(items),
                    desc=f"Preprocessing ({configuration})",
                )
            )
    else:
        results = [
            worker_fn(item) for item in tqdm(items, desc=f"Preprocessing ({configuration})")
        ]

    return {
        "configuration": configuration,
        "output_dir": str(output_dir),
        "processed_cases": [
            result["case_id"] for result in results if result["status"] == "processed"
        ],
        "skipped_cases": [
            result["case_id"] for result in results if result["status"] == "skipped"
        ],
        "refreshed_sampling_cases": [
            result["case_id"] for result in results if result.get("refreshed_sampling")
        ],
    }
