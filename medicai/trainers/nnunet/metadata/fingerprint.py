import hashlib
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from medicai.trainers.nnunet.metadata.manifest import DatasetManifest
from medicai.trainers.nnunet.preprocessing import (
    hash_source_file,
    load_image_channels,
)
from medicai.trainers.nnunet.transforms.intensity.normalization import (
    compute_intensity_stats,
    is_ct_modality,
)
from medicai.trainers.nnunet.transforms.spatial.crop_foreground import compute_nonzero_bbox
from medicai.trainers.nnunet.utils.config import DatasetFingerprint
from medicai.trainers.nnunet.utils.io import (
    collapse_single_channel,
    get_spatial_shape,
    infer_spatial_dims,
    load_medical_image,
    normalize_layout,
)

_FINGERPRINT_SOURCE_VERSION = 4
_INTENSITY_SAMPLES_PER_CASE = 10_000
_CT_SAMPLE_SEED = 1234


def fingerprint_source_signature(manifest: DatasetManifest) -> str | None:
    """Bind validated statistics to the resolved manifest and source file contents."""
    paths = set()
    for item in manifest.items:
        paths.update(item.images)
        labels = item.labels if isinstance(item.labels, list) else [item.labels]
        paths.update(path for path in labels if path is not None)
    try:
        hashes = {path: hash_source_file(path) for path in sorted(paths)}
    except OSError:
        # Let analysis report missing or unreadable files with case context.
        return None
    # Preserve declaration order, including region order and modality-to-image mapping.
    payload = json.dumps(
        {"version": _FINGERPRINT_SOURCE_VERSION, "manifest": manifest.to_dict(), "sources": hashes},
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_output_channels(task_type, class_names, target_class_ids):
    if task_type == "binary":
        return 1
    if task_type == "multi-label":
        if target_class_ids:
            return len(target_class_ids)
        return max(1, len(class_names) - 1)
    return len(class_names)


def resolve_regions(item, manifest):
    return item.regions or manifest.regions


def resolve_multilabel_output_channels(item, manifest):
    if (item.label_output or manifest.label_output) == "regions":
        return len(resolve_regions(item, manifest))
    target_class_ids = manifest.target_class_ids
    if target_class_ids:
        return len(target_class_ids)
    return max(1, len(manifest.class_names) - 1)


def collect_multilabel_class_stats(item, manifest, spatial_dims, target_class_ids):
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
        regions = resolve_regions(item, manifest)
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
        output_channels = resolve_multilabel_output_channels(items[0], manifest)
    elif task_type == "region_based":
        region_definitions = resolve_regions(items[0], manifest)
        if not region_definitions:
            raise ValueError("Region-based tasks require at least one region definition.")
        output_channels = len(region_definitions)
    else:
        output_channels = resolve_output_channels(task_type, class_names, target_class_ids)

    spacings = []
    sizes = []
    median_relative_sizes = []
    spatial_dims = None
    class_voxel_counts = {class_id: 0 for class_id in range(n_classes)}
    total_voxels = 0
    all_images_per_modality = {modality_idx: [] for modality_idx in range(len(modalities))}
    ct_modalities = [is_ct_modality(name) for name in modalities]
    has_ct = any(ct_modalities)
    ct_fallback_samples: dict[int, list[np.ndarray]] = {}
    rng = np.random.default_rng(0)
    fallback_rng = np.random.default_rng(0)

    for item in tqdm(items, desc="Fingerprinting"):
        case_files = [Path(p) for p in item.images]
        if not case_files:
            continue
        image_layout = item.image_layout or manifest.image_layout

        channels, spacing, full_shape, case_spatial_dims, _ = load_image_channels(
            case_files,
            expected_spatial_dims=manifest.spatial_dims,
            original_spacing_override=item.spacing,
            image_layout=image_layout,
        )
        if len(channels) != len(modalities):
            raise ValueError(
                f"Case {item.case_id}: image channel count must match TaskSpec.modalities."
            )
        # Match preprocessing's all-channel crop without allocating a packed image copy.
        nonzero = channels[0] != 0
        for channel in channels[1:]:
            nonzero |= channel != 0
        bbox = compute_nonzero_bbox(nonzero, spatial_dims=case_spatial_dims)
        cropped_shape = tuple(axis.stop - axis.start for axis in bbox)

        rel_size = np.prod(cropped_shape) / max(np.prod(full_shape), 1)
        median_relative_sizes.append(float(rel_size))

        spacings.append([float(s) for s in spacing])
        sizes.append([int(d) for d in cropped_shape])
        spatial_dims = (
            case_spatial_dims if spatial_dims is None else max(spatial_dims, case_spatial_dims)
        )

        # 3. Load labels early to get foreground mask
        foreground_mask = None
        ct_mask = None
        if item.labels is not None:
            if task_type == "multi-label":
                # For intensity stats, we just need ANY foreground
                # (This part is simplified vs collect_multilabel_class_stats to avoid double-loading)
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
                ct_mask = combined_mask if has_ct else None

                # Still need counts for JSON
                multilabel_counts, case_total = collect_multilabel_class_stats(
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
                if has_ct:
                    ct_mask = foreground_mask
                    if ignore_class_ids:
                        ct_mask = ct_mask & ~np.isin(cropped_label, ignore_class_ids)

                unique, counts = np.unique(cropped_label.astype(np.int64), return_counts=True)
                for val, count in zip(unique, counts):
                    if int(val) in class_voxel_counts:
                        class_voxel_counts[int(val)] += int(count)
                total_voxels += int(np.prod(cropped_shape))

        # Keep CT case weighting independent of foreground size. Consume draws
        # in channel order, as upstream does, even when only some channels are CT.
        ct_count = int(np.count_nonzero(ct_mask)) if ct_mask is not None else 0
        ct_rng = np.random.RandomState(_CT_SAMPLE_SEED) if ct_count else None
        if ct_count:
            ct_fallback_samples.clear()

        def sample_intensities(img, mask=None, nonzero_only=True, sampler=rng):
            if mask is not None and np.any(mask):
                pixels = img[mask]
            elif nonzero_only:
                pixels = img[img != 0]
            else:
                pixels = img.ravel()

            if pixels.size > _INTENSITY_SAMPLES_PER_CASE:
                return sampler.choice(pixels, _INTENSITY_SAMPLES_PER_CASE, replace=False)
            return pixels

        for mod_idx, channel in enumerate(channels):
            cropped = channel[bbox]
            if ct_rng is not None:
                indices = ct_rng.choice(ct_count, _INTENSITY_SAMPLES_PER_CASE, replace=True)
            samples = all_images_per_modality[mod_idx]
            if not ct_modalities[mod_idx]:
                samples.append(sample_intensities(cropped, foreground_mask))
            elif ct_rng is not None:
                samples.append(cropped[ct_mask][indices])
            elif not samples:
                # Only use crop intensities if the entire dataset lacks CT foreground.
                ct_fallback_samples.setdefault(mod_idx, []).append(
                    sample_intensities(cropped, nonzero_only=False, sampler=fallback_rng)
                )

    intensity_stats = {}
    for mod_idx, mod_name in enumerate(modalities):
        imgs = all_images_per_modality[mod_idx] or ct_fallback_samples.get(mod_idx, [])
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

    image_type = "CT" if has_ct else "MRI"

    # Use the upstream criterion: masking applies when the median crop loses over 25%.
    median_rel_size = float(np.median(median_relative_sizes)) if median_relative_sizes else 1.0
    use_mask_for_norm_flag = median_rel_size < 0.75
    use_mask_for_norm = {
        name: use_mask_for_norm_flag and not is_ct
        for name, is_ct in zip(modalities, ct_modalities, strict=True)
    }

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
