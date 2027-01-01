"""Stage the same bounded, labeled cohorts for the two pre-fit audit paths."""

import json
import shutil
import tarfile
from itertools import zip_longest
from pathlib import Path

import keras
import nibabel as nib
import numpy as np
from PIL import Image

from benchmarks.trainer_benchmark.nnunet.nnunet_paired_acdc import (
    GROUPS,
    LABELS,
    cohort,
    stage_cases,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_paired_brats import _MODALITIES, _find_cases
from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec

SPLEEN_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar"
SPLEEN_MD5 = "410d4a301da4e5b2f6f86ec3ddba524e"
COHORTS = ("brats", "acdc", "spleen", "btcv", "heart", "drive", "isic", "busi", "vesuvius")
ACDC_FRAME_INCREMENT = 2 * len(GROUPS)  # ED and ES for one patient per group.
BTCV_ORGANS = (
    "background",
    "spleen",
    "right_kidney",
    "left_kidney",
    "gallbladder",
    "esophagus",
    "liver",
    "stomach",
    "aorta",
    "inferior_vena_cava",
    "portal_and_splenic_vein",
    "pancreas",
    "right_adrenal",
    "left_adrenal",
)


def unique_folder(root: Path, name: str) -> Path:
    """Find one dataset directory, independent of Kaggle's mount prefix."""
    candidates = {path for path in root.rglob(name) if path.is_dir()}
    if root.name == name:
        candidates.add(root)
    if len(candidates) != 1:
        raise ValueError(f"Expected one {name!r} directory under {root}, found {len(candidates)}.")
    return candidates.pop()


def nifti_pairs(root: Path) -> list[tuple[str, Path, Path]]:
    """Join image and label filenames, respecting the BTCV img/label prefixes."""
    images = unique_folder(root, "imagesTr")
    labels = images.with_name("labelsTr")

    def key(path):
        stem = path.name.split(".nii")[0]
        return stem.removeprefix("img").removeprefix("label")

    def files(folder):
        return [p for p in folder.glob("*.nii*") if p.is_file() and not p.name.startswith(".")]

    masks = {key(path): path for path in files(labels)}
    return [
        (f"case_{key(path)}", path, masks[key(path)])
        for path in sorted(files(images))
        if key(path) in masks
    ]


def unpack_spleen(destination: Path, count: int) -> Path:
    """Verify the tutorial's archive and materialize only the labeled pairs we use."""
    archive = keras.utils.get_file(
        fname="Task09_Spleen.tar",
        origin=SPLEEN_URL,
        file_hash=SPLEEN_MD5,
        hash_algorithm="md5",
        cache_dir=destination,
        cache_subdir="",
    )
    with tarfile.open(archive) as stream:
        members = {}
        for member in stream.getmembers():
            path = Path(member.name)
            if member.isfile() and not path.name.startswith(".") and ".nii" in path.name:
                if path.parent.name in {"imagesTr", "labelsTr"}:
                    members[(path.parent.name, path.name)] = member
        names = sorted(
            name
            for folder, name in members
            if folder == "imagesTr" and ("labelsTr", name) in members
        )
        if len(names) < count:
            raise ValueError(f"Only {len(names)} labeled Task09 pairs in the verified archive.")
        for name in names[:count]:
            for folder in ("imagesTr", "labelsTr"):
                path = destination / folder / name
                path.parent.mkdir(exist_ok=True)
                with (
                    stream.extractfile(members[(folder, name)]) as source,
                    path.open("wb") as output,
                ):
                    shutil.copyfileobj(source, output)
    return destination


def raster_pairs(name: str, root: Path, count: int) -> list[tuple[str, Path, list[Path]]]:
    """Find labeled training rasters and retain all masks for a BUSI image."""
    if name == "drive":
        folders = [
            p
            for p in root.rglob("images")
            if p.parent.name == "training" and p.parent.parent.name == "DRIVE"
        ]
        (images,) = folders
        return [
            (
                f"drive_{i}",
                images / f"{i}_training.tif",
                [images.parent / "1st_manual" / f"{i}_manual1.gif"],
            )
            for i in range(21, 21 + count)
        ]
    if name == "isic":
        masks = {
            p.name.removesuffix("_segmentation.png"): p
            for p in root.rglob("*_segmentation.png")
            if "Training" in str(p)
        }
        return [
            (p.stem, p, [masks[p.stem]])
            for p in sorted(root.rglob("ISIC_*.jpg"))
            if "Training" in str(p) and p.stem in masks
        ][:count]

    folder = unique_folder(root, "Dataset_BUSI_with_GT")
    groups = []
    index = 0
    for group_index, group in enumerate(("benign", "malignant", "normal")):
        paths = sorted(p for p in (folder / group).glob("*.png") if "_mask" not in p.stem)
        take = count // 3 + (count % 3 if group_index == 0 else 0)
        cases = []
        for image in paths[:take]:
            masks = sorted(image.parent.glob(f"{image.stem}_mask*.png"))
            if not masks:
                raise ValueError(f"No masks for BUSI image {image}.")
            cases.append((f"busi_{group}_{index:02d}", image, masks))
            index += 1
        groups.append(cases)
    # The cache probe uses the first few cases, so cover all three diagnosis groups.
    return [
        case for round_robin in zip_longest(*groups) for case in round_robin if case is not None
    ]


def busi_multi_mask_pair(root: Path) -> tuple[str, Path, list[Path]]:
    """Select one genuine multi-mask ultrasound case for a deterministic replay."""
    folder = unique_folder(root, "Dataset_BUSI_with_GT")
    for extra_mask in sorted(folder.rglob("*_mask_[0-9]*.png")):
        stem = extra_mask.stem.split("_mask_", 1)[0]
        image = extra_mask.with_name(f"{stem}.png")
        masks = sorted(extra_mask.parent.glob(f"{stem}_mask*.png"))
        if image.is_file() and len(masks) > 1:
            return f"busi_{image.parent.name}_multi", image, masks
    raise ValueError("No BUSI training image with multiple masks was found.")


def stage_cohort(
    name: str, root: Path, work: Path, count: int, *, busi_multi_mask: bool = False
) -> tuple[DatasetManifest, dict, dict]:
    """Return the MedicAI manifest, stock upstream dataset.json, and adapter notes."""
    work.mkdir(parents=True, exist_ok=True)
    reader, suffix = "SimpleITKIO", ".nii.gz"
    provenance = {"adapter": "shared native NIfTI files"}
    upstream_cases = {}
    dims = 3
    if name == "brats":
        dims = 3
        task = TaskSpec(
            "region_based",
            list(_MODALITIES),
            {"background": 0, "edema": 1, "core": 2, "enhancing": 3},
            regions={"whole_tumor": [1, 2, 3], "tumor_core": [2, 3], "enhancing_tumor": [3]},
            regions_class_order=[1, 2, 3],
        )
        cases = []
        for key, row in _find_cases(root, count).items():
            source = nib.load(row["label"])
            mask = np.asanyarray(source.dataobj)
            if not np.isin(mask, (0, 1, 2, 4)).all():
                raise ValueError(f"Unexpected BraTS label IDs in {key}.")
            labels = np.asarray([0, 2, 1, 0, 3], dtype=np.uint8)[mask.astype(np.uint8)]
            path = work / f"{key}.nii.gz"
            nib.save(nib.Nifti1Image(labels, source.affine), path)
            cases.append(CaseRecord(key, row["image"], path))
        provenance["label_remap"] = {0: 0, 1: 2, 2: 1, 4: 3}
    elif name == "acdc":
        source, _ = cohort(root, patients_per_group=count // ACDC_FRAME_INCREMENT)
        normalized = stage_cases(source, work / "acdc")
        cases = [
            CaseRecord(key, row["image"], row["label"]) for key, row in sorted(normalized.items())
        ]
        task = TaskSpec("multi_class", ["cineMRI"], LABELS)
        provenance = {
            "adapter": "shared reconciled NIfTI headers",
            "patients_per_group": count // ACDC_FRAME_INCREMENT,
            "reconciled": {
                key: row["reconciled"] for key, row in normalized.items() if row["reconciled"]
            },
        }
    elif name in {"spleen", "btcv", "heart"}:
        if name == "spleen" and not any(root.rglob("imagesTr")):
            root = unpack_spleen(work, count)
        pairs = nifti_pairs(root)[:count]
        labels = (
            dict(zip(BTCV_ORGANS, range(len(BTCV_ORGANS))))
            if name == "btcv"
            else {"background": 0, ("left_atrium" if name == "heart" else "spleen"): 1}
        )
        task = TaskSpec(
            "multi_class" if name == "btcv" else "binary",
            ["MRI" if name == "heart" else "CT"],
            labels,
        )
        cases = [CaseRecord(key, image, label) for key, image, label in pairs]
        if name == "spleen":
            provenance["archive"] = {"url": SPLEEN_URL, "md5": SPLEEN_MD5}
    else:
        dims = 3 if name == "vesuvius" else 2
        reader, suffix = ("Tiff3DIO", ".tif") if dims == 3 else ("NaturalImage2DIO", ".png")
        cases = []
        foreground = {"drive": "vessel", "isic": "lesion", "busi": "lesion", "vesuvius": "surface"}[
            name
        ]
        channels = ["CT"] if dims == 3 else ["US"] if name == "busi" else ["R", "G", "B"]
        task = TaskSpec(
            "binary",
            channels,
            {"background": 0, foreground: 1},
            ignore_class_ids=[2] if dims == 3 else [],
        )
        if dims == 3:
            images = unique_folder(root, "train_images")
            labels = unique_folder(root, "train_labels")
            pairs = [
                (p.stem, p, [labels / p.name])
                for p in sorted(images.glob("*.npy"))
                if (labels / p.name).is_file()
            ][:count]
        else:
            pairs = (
                [busi_multi_mask_pair(root)]
                if name == "busi" and busi_multi_mask
                else raster_pairs(name, root, count)
            )
        for key, source, mask_paths in pairs:
            if dims == 3:
                import tifffile

                image = np.load(source, allow_pickle=False)
                mask = np.load(mask_paths[0], allow_pickle=False)
                if (
                    image.ndim != 3
                    or image.shape != mask.shape
                    or not np.isin(mask, (0, 1, 2)).all()
                ):
                    raise ValueError(f"Expected DHW Vesuvius image/mask and IDs 0/1/2: {key}.")
                layout = "DHW"
            else:
                with Image.open(source) as raster:
                    image = np.asarray(raster.convert("L" if name == "busi" else "RGB"))
                masks = []
                for path in mask_paths:
                    with Image.open(path) as raster:
                        masks.append(np.asarray(raster.convert("L")))
                if any(
                    mask.shape != image.shape[:2] or not np.isin(mask, (0, 1, 255)).all()
                    for mask in masks
                ):
                    raise ValueError(f"Expected matching binary raster masks: {key}.")
                mask = np.logical_or.reduce(masks).astype(np.uint8)
                layout = "HW" if name == "busi" else "HWC"
            med_image, med_mask = work / f"{key}_image.npy", work / f"{key}_mask.npy"
            np.save(med_image, image, allow_pickle=False)
            np.save(med_mask, mask, allow_pickle=False)
            cases.append(
                CaseRecord(key, med_image, med_mask, input_layout=layout, spacing=(1,) * dims)
            )
            up_image, up_mask = work / f"{key}_0000{suffix}", work / f"{key}{suffix}"
            if dims == 3:
                tifffile.imwrite(up_image, image, photometric="minisblack")
                tifffile.imwrite(up_mask, mask, photometric="minisblack")
                (work / f"{key}.json").write_text(
                    json.dumps({"spacing": [1, 1, 1]}), encoding="utf-8"
                )
            else:
                Image.fromarray(image).save(up_image)
                Image.fromarray(mask).save(up_mask)
            upstream_cases[key] = {"images": [str(up_image)], "label": str(up_mask)}
        provenance = {
            "adapter": f"same decoded bytes: NumPy vs {suffix}",
            "unit_spacing_assumed": True,
            "mask_union": name == "busi",
        }
        if name == "busi":
            provenance["mask_counts"] = {key: len(masks) for key, _, masks in pairs}

    if len(cases) != count:
        raise ValueError(f"Found {len(cases)} labeled cases for {name}, expected {count}.")
    if not upstream_cases:
        suffix = ".nii.gz" if cases[0].image_paths[0].endswith(".nii.gz") else ".nii"
        upstream_cases = {c.id: {"images": c.image_paths, "label": c.label} for c in cases}
    labels = dict(task.class_names)
    if task.regions:
        labels = {"background": 0, **task.regions}
    if task.ignore_class_ids:
        labels["ignore"] = task.ignore_class_ids[0]
    dataset = {
        "dataset": upstream_cases,
        "channel_names": dict(enumerate(task.channel_names)),
        "numTraining": len(cases),
        "labels": labels,
        "file_ending": suffix,
        "overwrite_image_reader_writer": reader,
    }
    if task.regions:
        dataset["regions_class_order"] = task.regions_class_order
    return (
        DatasetManifest(task=task, cases=cases, name=name, spatial_dims=dims),
        dataset,
        provenance,
    )
