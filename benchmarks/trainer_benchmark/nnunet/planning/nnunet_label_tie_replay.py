"""Inspect residual label differences on the frozen Spleen and Vesuvius grids."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from importlib.metadata import version
from itertools import product
from math import floor, prod
from pathlib import Path

import numpy as np

from benchmarks.trainer_benchmark.nnunet.common.nnunet_parity_inputs import (
    nifti_pairs,
    unique_folder,
    unpack_spleen,
)
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_prefit_replay import label_disagreements


@dataclass(frozen=True)
class FrozenGrid:
    """Cropped geometry and planned spacing from the pre-fit audit."""

    case_id: str
    configuration: str
    source_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    source_spacing: tuple[float, ...]
    target_spacing: tuple[float, ...]
    prior_changes: int


GRIDS = {
    "spleen": FrozenGrid(
        "case_spleen_12",
        "2d",
        (168, 512, 512),
        (168, 499, 499),
        (1.5, 0.7539060115814209, 0.7539060115814209),
        (1.5, 0.7734375, 0.7734375),
        1,
    ),
    "vesuvius": FrozenGrid(
        "1006462223",
        "3d_lowres",
        (320, 314, 314),
        (205, 202, 202),
        (1.0, 1.0, 1.0),
        (1.5579674166007653,) * 3,
        20,
    ),
}


def load_cropped_label(dataset: str, root: Path, work: Path, grid: FrozenGrid) -> np.ndarray:
    """Read one shared raw label map, then use upstream cropping and padding."""
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

    if dataset == "spleen":
        if not any(root.rglob("imagesTr")):
            work.mkdir(parents=True, exist_ok=True)
            root = unpack_spleen(work, 2)
        image, mask = next((i, m) for key, i, m in nifti_pairs(root) if key == grid.case_id)
        reader = SimpleITKIO()
        data, props = reader.read_images([str(image)])
        seg, _ = reader.read_seg(str(mask))
        if not np.allclose(props["spacing"], grid.source_spacing, rtol=0, atol=1e-6):
            raise ValueError(f"Source spacing changed for {grid.case_id}: {props['spacing']}.")
    else:
        file = f"{grid.case_id}.npy"
        data = np.load(unique_folder(root, "train_images") / file, allow_pickle=False)[None]
        mask = np.load(unique_folder(root, "train_labels") / file, allow_pickle=False)
        seg = mask.astype(np.int16)[None]
    if data.shape != seg.shape:
        raise ValueError("Image and label grids differ before cropping.")
    _, cropped, _ = crop_to_nonzero(data, seg)
    if cropped.shape[1:] != grid.source_shape:
        raise ValueError(f"Expected cropped shape {grid.source_shape}, got {cropped.shape[1:]}.")
    return cropped[0].astype(np.int32)


def exact_memberships(label: np.ndarray, shape: tuple[int, ...], point: tuple[int, ...]) -> dict:
    """Compute exact half-pixel weights and the nearest label at one output voxel."""
    coords, axis_options = [], []
    for source, target, index in zip(label.shape, shape, point, strict=True):
        coordinate = Fraction((2 * index + 1) * source - target, 2 * target)
        coordinate = min(max(coordinate, 0), source - 1)
        coords.append(coordinate)
        lower = floor(coordinate)
        right = coordinate - lower
        axis_options.append(((lower, 1 - right), (min(lower + 1, source - 1), right)))

    scores: Counter[int] = Counter()
    neighbors = []
    for path in product(*axis_options):
        index, weights = zip(*path, strict=True)
        weight = prod(weights)
        if not weight:
            continue
        label_id = int(label[index])
        scores[label_id] += weight
        neighbors.append({"source_index": list(index), "label": label_id, "weight": str(weight)})
    nearest = int(label[tuple(floor(coord + Fraction(1, 2)) for coord in coords)])
    top = sorted(key for key, value in scores.items() if value == max(scores.values()))
    return {
        "source_position": [str(coord) for coord in coords],
        "neighbors": neighbors,
        "exact_scores": {key: str(value) for key, value in sorted(scores.items())},
        "exact_nearest": nearest,
        "exact_winners": top,
        "exact_choice": nearest if nearest in top else top[0],
    }


def trace_disagreements(
    cropped: np.ndarray, med: np.ndarray, upstream: np.ndarray, *, limit: int = 64
) -> dict:
    """Extract upstream's actual FP64 scores at the coordinates that disagreed."""
    from skimage.transform import resize

    report = label_disagreements(med, upstream, coordinate_limit=limit)
    points = report["coordinates"]
    if not points:
        return {**report, "trace": [], "causes": {}}
    indices = tuple(np.asarray(points, dtype=np.intp).T)
    reference = [exact_memberships(cropped, med.shape, tuple(point)) for point in points]
    nearest = resize(cropped.astype(float), med.shape, order=0, mode="edge", anti_aliasing=False)[
        indices
    ]
    scores = [dict() for _ in points]
    for label_id in sorted({key for row in reference for key in row["exact_scores"]}):
        values = resize(
            (cropped == label_id).astype(float),
            med.shape,
            order=1,
            mode="edge",
            anti_aliasing=False,
        )[indices]
        for row, value in zip(scores, values, strict=True):
            row[label_id] = float(value)

    causes: Counter[str] = Counter()
    for row, point, nearest_id, upstream_scores in zip(
        reference, points, nearest, scores, strict=True
    ):
        m, u = int(med[tuple(point)]), int(upstream[tuple(point)])
        nearest_id = int(nearest_id)
        top = sorted(
            key for key, value in upstream_scores.items() if value == max(upstream_scores.values())
        )
        choice = nearest_id if nearest_id in top else top[0]
        cause = "unresolved"
        if row["exact_choice"] == m and choice == u:
            if len(row["exact_winners"]) > 1 and u in row["exact_winners"]:
                if top != row["exact_winners"]:
                    cause = "fp64_membership_tie"
                elif nearest_id != row["exact_nearest"]:
                    cause = "fp64_nearest_tie"
        causes[cause] += 1
        row.update(
            output_index=point,
            medicai=m,
            upstream=u,
            upstream_scores=upstream_scores,
            upstream_nearest=nearest_id,
            upstream_winners=top,
            upstream_choice=choice,
            cause=cause,
        )
    return {**report, "trace": reference, "causes": dict(causes)}


def run(dataset: str, root: Path, work: Path) -> dict:
    """Replay both native label rules on the same cropped input and output grid."""
    from nnunetv2.preprocessing.resampling.default_resampling import (
        determine_do_sep_z_and_axis,
        resample_data_or_seg_to_shape,
    )

    from medicai.trainers.nnunet.transforms.spatial.resampling import resample_label_map

    grid = GRIDS[dataset]
    label = load_cropped_label(dataset, root, work, grid)
    separate, _ = determine_do_sep_z_and_axis(None, grid.source_spacing, grid.target_spacing)
    if separate:
        raise ValueError("The saved replay only covers a joint upstream interpolation grid.")
    upstream = resample_data_or_seg_to_shape(
        label[None],
        grid.output_shape,
        grid.source_spacing,
        grid.target_spacing,
        is_seg=True,
        order=1,
        force_separate_z=None,
    )[0]
    ids = tuple(map(int, np.unique(label)))
    medicai = resample_label_map(
        label,
        grid.source_spacing,
        grid.target_spacing,
        grid.configuration,
        separate_coarse_axis=True,
        class_ids=ids,
    )
    report = trace_disagreements(label, medicai, upstream)
    return {
        "dataset": dataset,
        "grid": asdict(grid),
        "source_label_ids": ids,
        "versions": {
            package: version(package)
            for package in ("nnunetv2", "batchgenerators", "scikit-image", "scipy", "keras")
        },
        "reproduces_prior_count": report["changed_voxels"] == grid.prior_changes,
        **report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=GRIDS)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run(args.dataset, args.root.resolve(), args.work.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"{args.dataset}: {report['changed_voxels']} changed voxels; {report['causes']}", flush=True
    )


if __name__ == "__main__":
    main()
