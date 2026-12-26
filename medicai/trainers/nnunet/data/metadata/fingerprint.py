import hashlib
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from medicai.trainers.nnunet.data.metadata.manifest import DatasetManifest
from medicai.trainers.nnunet.data.preprocessing.normalization import compute_intensity_stats
from medicai.trainers.nnunet.data.preprocessing.pipeline import (
    _hash_source_file,
    _load_image_channels,
    compute_nonzero_bbox,
)
from medicai.trainers.nnunet.utils.config import DatasetFingerprint
from medicai.trainers.nnunet.utils.io import (
    collapse_single_channel,
    ensure_spacing,
    get_spatial_shape,
    infer_spatial_dims,
    load_medical_image,
    normalize_layout_and_spacing,
    normalize_layout,
)


def _fingerprint_source_signature(manifest: DatasetManifest) -> str | None:
    """Bind validated statistics to the resolved manifest and source file contents."""
    paths = set()
    for item in manifest.items:
        paths.update(item.images)
        labels = item.labels if isinstance(item.labels, list) else [item.labels]
        paths.update(path for path in labels if path is not None)
    try:
        hashes = {path: _hash_source_file(path) for path in sorted(paths)}
    except OSError:
        # Let analysis report missing or unreadable files with case context.
        return None
    # Preserve declaration order, including region order and modality-to-image mapping.
    payload = json.dumps(
        {"version": 1, "manifest": manifest.to_dict(), "sources": hashes}, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_ct_modality(modality_name):
    return "ct" in modality_name.lower()


def _resolve_output_channels(task_type, class_names, target_class_ids):
    if task_type == "binary":
        return 1
    if task_type == "multi-label":
        if target_class_ids:
            return len(target_class_ids)
        return max(1, len(class_names) - 1)
    return len(class_names)


def _resolve_regions(item, manifest):
    return item.regions or manifest.regions


def _resolve_multilabel_output_channels(item, manifest):
    if (item.label_output or manifest.label_output) == "regions":
        return len(_resolve_regions(item, manifest))
    target_class_ids = manifest.target_class_ids
    if target_class_ids:
        return len(target_class_ids)
    return max(1, len(manifest.class_names) - 1)


def _collect_multilabel_class_stats(item, manifest, spatial_dims, target_class_ids):
    if item.labels is None:
        return {}, 0

    item_label_output = item.label_output or manifest.label_output
    label_layout = item.label_layout or manifest.label_layout
    counts = {}
    total_voxels = 0

    label_paths = item.labels if isinstance(item.labels, list) else [item.labels]
    if item_label_output == "regions":
        label_data, _, _, label_spacing = load_medical_image(
            label_paths[0],
        )
        label_dims = infer_spatial_dims(
            label_data, spacing=item.spacing or label_spacing, is_3d=(manifest.spatial_dims == 3)
        )
        label_data = normalize_layout(
            label_data,
            label_dims,
            layout=label_layout,
        )
        label_data = collapse_single_channel(label_data, label_dims)
        regions = _resolve_regions(item, manifest)
        for region_idx, class_ids in enumerate(regions, start=1):
            region_mask = np.isin(label_data.astype(np.int64), class_ids)
            counts[region_idx] = int(region_mask.sum())
        total_voxels = int(np.prod(get_spatial_shape(label_data, label_dims)))
        return counts, total_voxels

    if len(label_paths) == 1:
        label_data, _, _, label_spacing = load_medical_image(
            label_paths[0],
        )
        label_dims = infer_spatial_dims(
            label_data, spacing=item.spacing or label_spacing, is_3d=(manifest.spatial_dims == 3)
        )
        label_dims = max(label_dims, spatial_dims)
        label_data = normalize_layout(
            label_data,
            label_dims,
            layout=label_layout,
        )
        label_data = collapse_single_channel(label_data, label_dims)
        class_ids = (
            list(target_class_ids)
            if target_class_ids
            else list(range(1, int(label_data.max()) + 1))
        )
        for class_id in class_ids:
            counts[class_id] = int((label_data == class_id).sum())
        total_voxels = int(np.prod(get_spatial_shape(label_data, label_dims)))
        return counts, total_voxels

    class_ids = list(target_class_ids) if target_class_ids else list(range(1, len(label_paths) + 1))
    for class_id, label_path in zip(class_ids, label_paths, strict=True):
        label_data, _, _, label_spacing = load_medical_image(
            label_path,
        )
        label_dims = infer_spatial_dims(
            label_data, spacing=label_spacing, is_3d=(manifest.spatial_dims == 3)
        )
        label_dims = max(label_dims, spatial_dims)
        label_data = normalize_layout(
            label_data,
            label_dims,
            layout=label_layout,
        )
        label_data = collapse_single_channel(label_data, label_dims)
        counts[class_id] = counts.get(class_id, 0) + int((label_data > 0).sum())
        if total_voxels == 0:
            total_voxels = int(np.prod(get_spatial_shape(label_data, label_dims)))

    return counts, total_voxels


def fingerprint_dataset(
    manifest,
    output_file=None,
    dataset_name=None,
    max_cases=None,
):
    """
    Build a :class:`DatasetFingerprint` directly from a manifest.
    """

    modalities = manifest.modalities
    class_names = manifest.class_names
    manifest_task_type = manifest.task_type
    ignore_class_ids = manifest.ignore_class_ids
    target_class_ids = manifest.target_class_ids

    items = manifest.items
    if max_cases is not None:
        items = items[:max_cases]

    if not items:
        raise FileNotFoundError("No labeled training cases resolved inside manifest.")

    # Keep the declared public task type in the fingerprint. Region targets are
    # represented as channels downstream, but are not independent multilabel data.
    task_type = (
        manifest_task_type
        if manifest_task_type == "region_based"
        else items[0].task_type or manifest_task_type
    )

    dataset_name = dataset_name or manifest.dataset_name
    n_classes = len(class_names)
    if task_type == "multi-label":
        output_channels = _resolve_multilabel_output_channels(items[0], manifest)
    elif task_type == "region_based":
        region_definitions = _resolve_regions(items[0], manifest)
        if not region_definitions:
            raise ValueError("Region-based tasks require at least one region definition.")
        output_channels = len(region_definitions)
    else:
        output_channels = _resolve_output_channels(task_type, class_names, target_class_ids)

    spacings = []
    sizes = []
    median_relative_sizes = []
    spatial_dims = None
    class_voxel_counts = {class_id: 0 for class_id in range(n_classes)}
    total_voxels = 0
    all_images_per_modality = {modality_idx: [] for modality_idx in range(len(modalities))}
    rng = np.random.default_rng(0)

    for item in tqdm(items, desc="Fingerprinting"):
        case_files = [Path(p) for p in item.images]
        if not case_files:
            continue
        image_layout = item.image_layout or manifest.image_layout

        # Native 2D may store several modalities in one channel-last file.
        channels = None
        if manifest.spatial_dims == 2:
            channels, spacing, _, case_spatial_dims, _ = _load_image_channels(
                case_files,
                expected_spatial_dims=2,
                original_spacing_override=item.spacing,
                image_layout=image_layout,
            )
            if len(channels) != len(modalities):
                raise ValueError(
                    f"Case {item.case_id}: image channel count must match TaskSpec.modalities."
                )
            first_mod = channels[0]
            bbox = compute_nonzero_bbox(np.stack(channels, axis=-1), spatial_dims=2)
        else:
            data_0, _, _, loaded_spacing = load_medical_image(case_files[0])
            case_spatial_dims = 3
            data_0, spacing = normalize_layout_and_spacing(
                data_0,
                case_spatial_dims,
                spacing=item.spacing if item.spacing is not None else loaded_spacing,
                layout=image_layout,
            )
            spacing = ensure_spacing(spacing, case_spatial_dims)
            first_mod = collapse_single_channel(data_0, case_spatial_dims)
            if first_mod.ndim > case_spatial_dims:
                first_mod = first_mod[..., 0]
            bbox = compute_nonzero_bbox(first_mod)
        full_shape = first_mod.shape
        cropped_first_mod = first_mod[bbox]
        cropped_shape = cropped_first_mod.shape

        rel_size = np.prod(cropped_shape) / max(np.prod(full_shape), 1)
        median_relative_sizes.append(float(rel_size))

        spacings.append([float(s) for s in spacing])
        sizes.append([int(d) for d in cropped_shape])
        spatial_dims = (
            case_spatial_dims if spatial_dims is None else max(spatial_dims, case_spatial_dims)
        )

        # 3. Load labels early to get foreground mask
        foreground_mask = None
        if item.labels is not None:
            if task_type == "multi-label":
                # For intensity stats, we just need ANY foreground
                # (This part is simplified vs _collect_multilabel_class_stats to avoid double-loading)
                label_paths = item.labels if isinstance(item.labels, list) else [item.labels]
                combined_mask = None
                for lp in label_paths:
                    ld, _, _, ls = load_medical_image(lp)
                    ld_dims = infer_spatial_dims(ld, spacing=ls, is_3d=(manifest.spatial_dims == 3))
                    ld = normalize_layout(
                        ld, ld_dims, layout=item.label_layout or manifest.label_layout
                    )
                    ld = collapse_single_channel(ld, ld_dims)
                    m = ld[bbox] > 0
                    combined_mask = m if combined_mask is None else (combined_mask | m)
                foreground_mask = combined_mask

                # Still need counts for JSON
                multilabel_counts, case_total = _collect_multilabel_class_stats(
                    item, manifest, case_spatial_dims, target_class_ids
                )
                for class_id, count in multilabel_counts.items():
                    if class_id < len(class_names):
                        class_voxel_counts[class_id] += count
                total_voxels += case_total
            else:
                label_path = item.labels[0] if isinstance(item.labels, list) else item.labels
                label_data, _, _, label_spacing = load_medical_image(label_path)
                label_dims = infer_spatial_dims(
                    label_data,
                    spacing=item.spacing or label_spacing,
                    is_3d=(manifest.spatial_dims == 3),
                )
                label_data = normalize_layout(
                    label_data, label_dims, layout=item.label_layout or manifest.label_layout
                )
                label_data = collapse_single_channel(label_data, label_dims)

                cropped_label = label_data[bbox]
                foreground_mask = cropped_label > 0

                unique, counts = np.unique(cropped_label.astype(np.int64), return_counts=True)
                for val, count in zip(unique, counts):
                    if int(val) in class_voxel_counts:
                        class_voxel_counts[int(val)] += int(count)
                total_voxels += int(np.prod(cropped_shape))

        # 4. Collect intensity samples (random foreground or subsampled nonzero)
        def _sample_intensities(img, mask=None, nonzero_only=True):
            if mask is not None and np.any(mask):
                pixels = img[mask]
            elif nonzero_only:
                pixels = img[img != 0]
            else:
                pixels = img.ravel()

            if pixels.size > 10_000:
                return rng.choice(pixels, 10_000, replace=False)
            return pixels

        is_ct_modality = [_is_ct_modality(name) for name in modalities]

        # Modality 0
        all_images_per_modality[0].append(
            _sample_intensities(
                cropped_first_mod, foreground_mask, nonzero_only=not is_ct_modality[0]
            )
        )

        # Other modalities
        for mod_idx in range(1, len(modalities)):
            if channels is not None:
                all_images_per_modality[mod_idx].append(
                    _sample_intensities(
                        channels[mod_idx][bbox],
                        foreground_mask,
                        nonzero_only=not is_ct_modality[mod_idx],
                    )
                )
                continue
            if mod_idx >= len(case_files):
                continue
            image, _, _, image_spacing = load_medical_image(case_files[mod_idx])
            image_dims = infer_spatial_dims(
                image, spacing=image_spacing, is_3d=(manifest.spatial_dims == 3)
            )
            image, _ = normalize_layout_and_spacing(
                image,
                image_dims,
                spacing=image_spacing,
                layout=image_layout,
            )
            image = collapse_single_channel(image, image_dims)
            if image.ndim > image_dims:
                image = image[..., 0]

            cropped_image = image[bbox]
            all_images_per_modality[mod_idx].append(
                _sample_intensities(
                    cropped_image, foreground_mask, nonzero_only=not is_ct_modality[mod_idx]
                )
            )

    intensity_stats = {}
    for mod_idx, mod_name in enumerate(modalities):
        imgs = all_images_per_modality.get(mod_idx, [])
        if not imgs:
            continue
        # compute_intensity_stats already pools the provided pixel arrays
        intensity_stats[mod_name] = compute_intensity_stats(
            imgs,
            nonzero_only=False,  # already handled by sampling
        )

    if not spacings:
        raise RuntimeError("No valid cases found during fingerprinting.")

    num_dims = len(spacings[0])
    median_spacing = [float(np.median([s[i] for s in spacings])) for i in range(num_dims)]
    median_size = [int(np.median([sz[i] for sz in sizes])) for i in range(num_dims)]

    anisotropy_ratio = max(median_spacing) / max(min(median_spacing), 1e-8)
    is_anisotropic = anisotropy_ratio > 3.0

    class_stats = {}
    for class_id in range(n_classes):
        freq = class_voxel_counts[class_id] / max(total_voxels, 1)
        class_stats[class_names[class_id]] = round(freq, 6)

    image_type = "CT" if any(is_ct_modality) else "MRI"

    # GAP-1: Determine use_mask_for_norm
    # True if cropping removed > 75% of the volume on average
    median_rel_size = float(np.median(median_relative_sizes)) if median_relative_sizes else 1.0
    use_mask_for_norm_flag = median_rel_size < 0.25
    use_mask_for_norm = {m: (use_mask_for_norm_flag and not _is_ct_modality(m)) for m in modalities}

    fp = DatasetFingerprint(
        dataset_name=dataset_name,
        n_cases=len(items),
        n_classes=n_classes,
        class_names=class_names,
        modalities=modalities,
        spacings=spacings,
        sizes=sizes,
        median_spacing=median_spacing,
        median_size=median_size,
        intensity_stats=intensity_stats,
        class_stats=class_stats,
        anisotropy_ratio=float(anisotropy_ratio),
        is_anisotropic=is_anisotropic,
        image_type=image_type,
        task_type=task_type,
        ignore_class_ids=ignore_class_ids,
        target_class_ids=target_class_ids,
        output_channels=output_channels,
        spatial_dims=spatial_dims if spatial_dims is not None else 3,
        use_mask_for_norm=use_mask_for_norm,
    )

    if output_file is not None:
        fp.to_json(output_file)
    return fp
