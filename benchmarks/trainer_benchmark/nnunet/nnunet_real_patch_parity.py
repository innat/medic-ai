"""Replay fixed augmentations and target encoding on shared real nnU-Net patches."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import keras
import numpy as np

from medicai.trainers.nnunet import nnUNetPipeline
from medicai.trainers.nnunet.preprocessing import preprocess_dataset
from medicai.trainers.nnunet.sampling.dataset import nnUNetDataset

from .nnunet_augmentation_parity import (
    INTENSITY_FACTORS,
    MODES,
    LabelContract,
    compare_tensor,
    medicai_outputs,
    target_contract,
    upstream_outputs,
)
from .nnunet_parity_inputs import stage_cohort

COHORTS = ("brats", "acdc", "spleen", "btcv", "heart", "drive", "isic", "busi", "vesuvius")


def label_histogram(label: np.ndarray) -> dict:
    """Count the categorical labels actually present in the patch."""
    ids, counts = np.unique(label, return_counts=True)
    return dict(zip(map(str, ids), map(int, counts), strict=True))


def patch_center(
    label: np.ndarray, ignore: int | None, *, ignored: bool = False
) -> tuple[int, ...]:
    """Choose a reproducible foreground or ignored location without RNG."""
    eligible = label == ignore if ignored else (label > 0) & (label != ignore)
    locations = np.flatnonzero(eligible)
    if not locations.size:
        if ignored:
            raise ValueError(f"Expected source ignore ID {ignore} in the cached case.")
        return tuple(size // 2 for size in label.shape)
    return tuple(map(int, np.unravel_index(locations[len(locations) // 2], label.shape)))


def crop_patch(
    image: np.ndarray,
    label: np.ndarray,
    size: tuple[int, ...],
    center: tuple[int, ...],
    *,
    padded: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Use the native sampler's crop/pad primitive with fixed patch coordinates."""
    lower = [
        max(0, min(pos - patch // 2, length - patch))
        for pos, patch, length in zip(center, size, label.shape, strict=True)
    ]
    if padded:
        lower[-1] = -(size[-1] // 4)
    return (
        nnUNetDataset._crop_and_pad(image, lower, size, 0),
        nnUNetDataset._crop_and_pad(label, lower, size, -1),
        lower,
    )


def load_cache(
    dataset: str, root: Path, work: Path
) -> tuple[dict, LabelContract, np.ndarray, np.ndarray]:
    """Use one MedicAI preprocessed case as the common input to both transforms."""
    manifest, _, adapters = stage_cohort(
        dataset,
        root,
        work / "inputs",
        20 if dataset == "acdc" else 1,
        busi_multi_mask=dataset == "busi",
    )
    pipeline = nnUNetPipeline(work / "medicai")
    manifest.to_json(pipeline.manifest_file)
    analysis = pipeline.analyze()
    analysis.raise_if_errors()
    plan = pipeline.plan()
    configuration = "2d" if manifest.spatial_dims == 2 else "3d_fullres"
    prep = preprocess_dataset(
        analysis.fingerprint,
        plan,
        pipeline.preprocessed_dir,
        configuration=configuration,
        max_cases=1,
        manifest_file=pipeline.manifest_file,
        num_workers=1,
    )
    key = manifest.cases[0].id
    cache = Path(prep["output_dir"])
    properties = json.loads(
        (cache / plan.preprocessed_properties_dirname / f"{key}.json").read_text()
    )
    with np.load(cache / f"{key}.npz", allow_pickle=False) as archive:
        image, label = archive["image"], archive["label"]
    ignore = next(iter(manifest.task.ignore_class_ids), None)
    ids = {-1, *manifest.task.class_names.values(), *manifest.task.ignore_class_ids}
    if manifest.task.task_type == "binary":
        ids.add(1)  # Binary caches encode the declared foreground as 1.
    contract = LabelContract(
        tuple(sorted(ids)),
        manifest.task.task_type,
        tuple(tuple(region) for region in (manifest.task.regions or {}).values()),
        ignore,
    )
    return (
        {
            "id": key,
            "configuration": configuration,
            "spacing": properties["target_spacing"],
            "input_adapter": adapters,
        },
        contract,
        image,
        label,
    )


def compare_patch(
    image: np.ndarray,
    label: np.ndarray,
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    contract: LabelContract,
    *,
    dummy: bool,
    jit_compile: bool,
) -> dict:
    """Apply one deterministic stage at a time and compare the actual native outputs."""
    kernels, scales = target_contract(shape, dummy)
    comparisons = {}
    for mode in (*MODES, *INTENSITY_FACTORS):
        med = medicai_outputs(
            image,
            label,
            shape,
            spacing,
            mode,
            kernels,
            jit_compile=jit_compile,
            contract=contract,
            production_order=True,
        )
        upstream = upstream_outputs(
            image, label, shape, mode, scales, dummy=dummy, contract=contract
        )
        comparisons[mode] = {
            key: compare_tensor(value, upstream[key], tolerance=1e-5 if key == "image" else 0)
            for key, value in med.items()
        }
        if mode == "disabled":
            baseline = med["image"], upstream["image"]
        else:
            comparisons[mode]["changed_image"] = {
                name: not np.array_equal(value["image"], original)
                for name, value, original in zip(
                    ("medicai", "upstream"), (med, upstream), baseline, strict=True
                )
            }
    return comparisons


def run(dataset: str, root: Path, work: Path, output: Path, jit_compile: bool) -> dict:
    """Archive a small set of real input patches and report spatial and target differences."""
    import torch

    torch.set_num_threads(2)
    provenance, contract, image, label = load_cache(dataset, root, work)
    spacing = tuple(provenance["spacing"])
    variants = (
        [("native_2d", False, image, label, spacing)]
        if label.ndim == 2
        else [
            (
                "dummy_2d" if dataset == "acdc" else "native_3d",
                dataset == "acdc",
                image,
                label,
                spacing,
            )
        ]
    )
    if dataset == "acdc":
        depth = patch_center(label, contract.ignore)[0]
        variants.append(("slice", False, image[depth], label[depth], spacing[1:]))
        provenance["slice_depth"] = depth
    report = {
        "dataset": dataset,
        "case": provenance,
        "keras_backend": keras.config.backend(),
        "nnunetv2": version("nnunetv2"),
        "batchgeneratorsv2": version("batchgeneratorsv2"),
        "jit_compile": jit_compile,
        "intensity_factors": INTENSITY_FACTORS,
        "normalization_mask_replay": False,
        "cases": {},
        "complete": False,
    }
    archives = output.parent / f"{dataset}_patches"
    archives.mkdir(parents=True, exist_ok=True)
    for name, dummy, source_image, source_label, patch_spacing in variants:
        final = (6, 24, 28) if dummy else (20, 24, 28) if source_label.ndim == 3 else (32, 36)
        for kind in (
            "foreground",
            "mixed_padded",
            *(("ignored",) if contract.ignore is not None else ()),
        ):
            padded = kind == "mixed_padded"
            source_size = tuple(
                size + (0 if dummy and axis == 0 else 10) for axis, size in enumerate(final)
            )
            target = tuple(
                size - int(padded and axis == len(final) - 1) for axis, size in enumerate(final)
            )
            center = patch_center(source_label, contract.ignore, ignored=kind == "ignored")
            patch, mask, lower = crop_patch(
                source_image, source_label, source_size, center, padded=padded
            )
            key = f"{name}_{kind}"
            path = archives / f"{key}.npz"
            np.savez_compressed(
                path,
                image=patch,
                label=mask,
                spacing=patch_spacing,
                target_shape=target,
                source_start=lower,
            )
            report["cases"][key] = {
                "source_shape": list(mask.shape),
                "target": list(target),
                "source_start": lower,
                "padding_voxels": int(np.count_nonzero(mask == -1)),
                "label_counts": label_histogram(mask),
                "npz": path.relative_to(output.parent).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "modes": compare_patch(
                    patch,
                    mask,
                    target,
                    patch_spacing,
                    contract,
                    dummy=dummy,
                    jit_compile=jit_compile,
                ),
            }
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["complete"] = True
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=COHORTS)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jit-compile", action="store_true")
    args = parser.parse_args()
    report = run(
        args.dataset,
        args.root.resolve(),
        args.work.resolve(),
        args.output.resolve(),
        args.jit_compile,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
