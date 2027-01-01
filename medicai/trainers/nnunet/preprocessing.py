"""Read and preprocess whole cases and maintain reusable nnU-Net caches."""

import concurrent.futures
import hashlib
import json
import multiprocessing
from collections.abc import Collection, Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np
from tqdm import tqdm

from medicai.trainers.nnunet.metadata.labels import (
    collect_annotated_locations,
    sample_voxel_locations,
)
from medicai.trainers.nnunet.metadata.manifest import DatasetManifest, layout_spatial_dims
from medicai.trainers.nnunet.transforms.intensity.normalization import (
    compute_normalization_mask,
    get_normalizer,
)
from medicai.trainers.nnunet.transforms.spatial.crop_foreground import crop_to_nonzero
from medicai.trainers.nnunet.transforms.spatial.resampling import (
    resample_channels,
    resample_label_map,
    resize_spatial,
    select_coarse_axis,
)
from medicai.trainers.nnunet.utils.config import (
    _LABEL_RESAMPLING_VERSION,
    _LEGACY_NORMALIZATION_VERSION,
    _NORMALIZATION_VERSION,
    PreprocessedCaseProperties,
    spatial_permutation,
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
_PREPROCESSING_CACHE_VERSION = 4


def bbox_to_list(bbox: tuple[slice, ...]) -> list[list[int]]:
    return [[int(s.start), int(s.stop)] for s in bbox]


def collect_class_locations(
    label: np.ndarray | None,
    task_type: str = "multi_class",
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
        sampled = sample_voxel_locations(foreground, rng)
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

    for class_id in np.unique(label):
        if class_id > 0 and class_id not in ignore_class_ids:
            collect(int(class_id), label == class_id)
    return class_locations


def normalize_and_resample_images(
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
        normalization_mask = compute_normalization_mask(image_stack, normalization_version)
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
    resampled = resample_channels(
        normalized_channels,
        original_spacing,
        target_spacing,
        configuration,
        separate_coarse_axis=separate_coarse_axis,
        image_resampling=image_resampling,
    )
    return np.stack(resampled, axis=-1).astype(np.float32)


def load_image_channels(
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
        image_dims = layout_spatial_dims(image_layout, field_name="Image layout")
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


def validate_label_alignment(
    label_path,
    image_shape,
    image_affine,
    spatial_dims,
    original_spacing,
    original_spacing_override=None,
    label_layout=None,
):
    """Fail early when a label map is not aligned with its image volume."""
    if label_path is None:
        return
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
    label, candidate_spacing = normalize_layout_and_spacing(
        label,
        spatial_dims,
        spacing=candidate_spacing,
        layout=label_layout,
    )
    label = require_categorical_label(label, spatial_dims, label_path)
    label_shape = get_spatial_shape(label, spatial_dims)
    if tuple(label_shape) != tuple(image_shape):
        raise ValueError(
            f"Label {label_path} has spatial shape {label_shape} ({spatial_dims}D); "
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


def require_categorical_label(
    label: np.ndarray, spatial_dims: int, label_path: str | Path
) -> np.ndarray:
    """Allow a singleton channel, but reject independent mask channels."""
    label = collapse_single_channel(label, spatial_dims)
    if label.ndim != spatial_dims:
        location = "pixel" if spatial_dims == 2 else "voxel"
        raise ValueError(f"Label {label_path} must contain one categorical ID per {location}.")
    return label


def load_labels(
    label_path,
    spatial_dims,
    task_type,
    ignore_class_ids,
    target_class_ids,
    label_layout=None,
    *,
    encode_targets: bool = True,
):
    if label_path is None:
        return None

    label_data, _, _, _ = load_medical_image(label_path)
    label_data = normalize_layout(label_data, spatial_dims, layout=label_layout)
    label_data = require_categorical_label(label_data, spatial_dims, label_path).astype(np.int64)
    if not encode_targets:
        return label_data
    return encode_label_targets(label_data, task_type, ignore_class_ids or [], target_class_ids)


def encode_label_targets(label_data, task_type, ignore_class_ids, target_class_ids):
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
    label_path,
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
    task_type="multi_class",
    original_spacing_override=None,
    image_layout=None,
    label_layout=None,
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

    images, original_spacing, original_shape, spatial_dims, source_affine = load_image_channels(
        image_paths=image_paths,
        original_spacing_override=original_spacing_override,
        image_layout=image_layout,
    )
    if not images:
        raise ValueError("No image channels found for case preprocessing.")
    order = spatial_permutation(transpose_forward, spatial_dims)

    validate_label_alignment(
        label_path=label_path,
        image_shape=original_shape,
        image_affine=source_affine,
        spatial_dims=spatial_dims,
        original_spacing=original_spacing,
        original_spacing_override=original_spacing_override,
        label_layout=label_layout,
    )

    target_spacing = ensure_spacing(target_spacing, spatial_dims)
    label = load_labels(
        label_path=label_path,
        spatial_dims=spatial_dims,
        task_type=task_type,
        ignore_class_ids=ignore_class_ids,
        target_class_ids=target_class_ids,
        label_layout=label_layout,
        encode_targets=label_class_ids is None,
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
        bbox_list = bbox_to_list(bbox)
    else:
        bbox_list = [[0, int(s)] for s in shape_before_cropping]

    # Keep the crop box in source array coordinates for prediction export.
    image_stack = image_stack.transpose((*order, spatial_dims))
    if label is not None:
        label = label.transpose((*order, *range(spatial_dims, label.ndim)))
    planned_source_spacing = [original_spacing[i] for i in order]
    shape_after_cropping = get_spatial_shape(image_stack, spatial_dims)

    normalization_mask = (
        compute_normalization_mask(image_stack, normalization_version)
        if any((use_mask_for_norm or {}).values())
        else None
    )
    memberships = label_class_ids
    has_padding = False
    if do_crop and label is not None and memberships is not None:
        nonzero_mask = (
            normalization_mask if normalization_version == _NORMALIZATION_VERSION else None
        )
        if nonzero_mask is None:
            nonzero_mask = compute_normalization_mask(image_stack, _NORMALIZATION_VERSION)
        padding = (label == 0) & ~nonzero_mask
        has_padding = bool(np.any(padding))
        if has_padding:
            label = np.where(padding, -1, label)
            memberships = (*memberships, -1)
    image_stack = normalize_and_resample_images(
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
        label = resample_label_map(
            label,
            planned_source_spacing,
            target_spacing,
            configuration,
            separate_coarse_axis=separate_coarse_axis,
            class_ids=memberships,
        )
        if label_class_ids is not None:
            if has_padding:
                label[label == -1] = 0
            label = encode_label_targets(label, task_type, ignore_class_ids or [], target_class_ids)

    class_locations = collect_class_locations(
        label,
        task_type=task_type,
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
        if ignore_class_ids:
            save_dict["annotated_locations"] = collect_annotated_locations(label, ignore_class_ids)
    if normalization_mask is not None:
        if configuration == "2d" and spatial_dims == 3:
            coarse_axis = 0
        else:
            coarse_axis = (
                select_coarse_axis(planned_source_spacing, target_spacing)
                if separate_coarse_axis
                else None
            )
        save_dict["normalization_mask"] = resize_spatial(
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
        label_file=str(label_path) if label_path is not None else None,
        class_locations=class_locations,
        foreground_sampling_version=_FOREGROUND_SAMPLING_VERSION,
        item_type=task_type,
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
        label_resampling_version=_LABEL_RESAMPLING_VERSION if label_class_ids is not None else 0,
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


def hash_source_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_item_helper(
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
    task_type = manifest.task_type
    regions = manifest.regions
    source_paths = [*item.images, item.label]
    source_hashes = {str(path): hash_source_file(path) for path in source_paths}
    signature_data = {
        "cache_version": _PREPROCESSING_CACHE_VERSION,
        "source_hashes": source_hashes,
        "configuration": configuration,
        "target_spacing": list(target_spacing),
        "normalization_schemes": list(plan.normalization_schemes),
        "intensity_stats": fingerprint.intensity_stats,
        "use_mask_for_norm": fingerprint.use_mask_for_norm,
        "modalities": list(fingerprint.modalities),
        "task_type": task_type,
        "ignore_class_ids": manifest.ignore_class_ids,
        "target_class_ids": manifest.target_class_ids,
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
            sorted(set(manifest.task.class_names.values()) | set(manifest.ignore_class_ids))
        )
        bounds = np.iinfo(np.int32)
        if label_class_ids[0] < bounds.min or label_class_ids[-1] > bounds.max:
            raise ValueError("Label-aware resampling requires label IDs representable as int32.")
        signature_data["label_aware_resampling"] = True
        signature_data["label_class_ids"] = label_class_ids
        signature_data["label_weight_version"] = _LABEL_RESAMPLING_VERSION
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
                    and cached.label_resampling_version
                    == (_LABEL_RESAMPLING_VERSION if label_class_ids is not None else 0)
                    and valid_cache
                ):
                    refresh = cached.foreground_sampling_version < _FOREGROUND_SAMPLING_VERSION
                    if refresh:
                        cached.class_locations = collect_class_locations(
                            cache["label"] if "label" in cache else None,
                            task_type=task_type,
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
        label_path=item.label,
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
        task_type=task_type,
        original_spacing_override=item.spacing,
        image_layout=image_layout,
        label_layout=label_layout,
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
        process_item_helper,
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
        results = [worker_fn(item) for item in tqdm(items, desc=f"Preprocessing ({configuration})")]

    return {
        "configuration": configuration,
        "output_dir": str(output_dir),
        "processed_cases": [
            result["case_id"] for result in results if result["status"] == "processed"
        ],
        "skipped_cases": [result["case_id"] for result in results if result["status"] == "skipped"],
        "refreshed_sampling_cases": [
            result["case_id"] for result in results if result.get("refreshed_sampling")
        ],
    }
