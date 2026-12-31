"""Isolate label resampling and CT statistics in the paired cache audit."""

from collections import Counter
from typing import Any

import numpy as np


class LabelReplayConfiguration:
    """Wrap the upstream config and capture its exact cropped label input."""

    def __init__(self, base: Any) -> None:
        self.base = base
        self.inputs = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)

    def resampling_fn_seg(
        self, label: np.ndarray, shape: Any, source: Any, target: Any
    ) -> np.ndarray:
        self.inputs = (label, shape, source, target)
        return self.base.resampling_fn_seg(label, shape, source, target)


def label_disagreements(left: np.ndarray, right: np.ndarray, *, coordinate_limit: int = 0) -> dict:
    """Count class changes in bounded chunks, cleaning only synthetic padding."""
    if left.shape != right.shape:
        raise ValueError("Label comparison requires the same output grid.")
    counts: Counter[str] = Counter()
    coordinates = []
    for lo in range(0, left.size, 1_000_000):
        a, b = left.flat[lo : lo + 1_000_000], right.flat[lo : lo + 1_000_000]
        a[a == -1] = 0
        b[b == -1] = 0
        changed = a != b
        remaining = coordinate_limit - len(coordinates)
        if remaining > 0:
            offsets = lo + np.flatnonzero(changed)[:remaining]
            coordinates.extend(np.column_stack(np.unravel_index(offsets, left.shape)).tolist())
        pairs = np.column_stack((a[changed], b[changed])).astype(np.int32)
        values, frequency = np.unique(pairs, axis=0, return_counts=True)
        counts.update({f"{a}->{b}": int(n) for (a, b), n in zip(values, frequency, strict=True)})
    return {
        "changed_voxels": sum(counts.values()),
        "total_voxels": left.size,
        "class_changes": dict(counts),
        **({"coordinates": coordinates} if coordinate_limit else {}),
    }


def replay_labels(
    capture: LabelReplayConfiguration,
    med_labels: np.ndarray,
    up_labels: np.ndarray,
    plan: Any,
    name: str,
    ids: tuple[int, ...],
) -> dict:
    """Isolate the interpolation rule from differences in synthetic padding."""
    from medicai.trainers.nnunet.transforms.spatial.resampling import resample_label_map

    if capture.inputs is None:
        raise RuntimeError("Upstream did not call the configured label resampler.")
    raw, shape, source, target = capture.inputs
    padding_present = bool(np.any(raw == -1))
    shared = np.where(raw == -1, 0, raw) if padding_present else raw
    med_shared = resample_label_map(
        shared[0],
        source,
        target,
        name,
        class_ids=ids,
        separate_coarse_axis=plan.uses_separate_coarse_axis(name),
    )
    up_shared = (
        capture.base.resampling_fn_seg(shared, shape, source, target)[0]
        if padding_present and tuple(shape) != raw.shape[1:]
        else up_labels
    )
    return {
        "source_shape": list(raw.shape[1:]),
        "synthetic_padding_present": padding_present,
        "native": label_disagreements(med_labels, up_labels),
        "shared_cropped_labels": label_disagreements(med_shared, up_shared),
        "upstream_native_vs_padding_as_background": label_disagreements(up_labels, up_shared),
        "medicai_native_vs_shared_input": label_disagreements(med_labels, med_shared),
    }


def replay_ct_images(
    reader: Any,
    case: dict,
    box: list,
    axes: list[int],
    ref: np.ndarray,
    plan: Any,
    name: str,
    spacings: tuple,
    upstream_stats: dict,
) -> dict:
    """Replay MedicAI CT normalization/resampling with the upstream input and statistics."""
    from medicai.trainers.nnunet.preprocessing import normalize_and_resample_images

    data, _ = reader.read_images(case["images"])
    box_slices = tuple(slice(*bounds) for bounds in box)
    image = np.moveaxis(data, 0, -1)
    cropped = image.transpose((*axes, len(axes)))[box_slices]
    source, target = spacings
    calibrated = normalize_and_resample_images(
        cropped,
        source,
        target,
        name,
        ["CT"],
        ["ct"],
        {"CT": upstream_stats},
        {},
        separate_coarse_axis=plan.uses_separate_coarse_axis(name),
        image_resampling=plan.image_resampling,
        normalization_version=plan.normalization_version,
    )
    if calibrated.shape != ref.shape:
        raise ValueError("CT replay must use the native upstream output grid.")
    error = np.abs(calibrated - ref)
    return {
        "mae": float(np.mean(error, dtype=np.float64)),
        "max_abs": float(error.max()),
        "match_at_1e-5": bool(np.all(error <= 1e-5)),
    }
