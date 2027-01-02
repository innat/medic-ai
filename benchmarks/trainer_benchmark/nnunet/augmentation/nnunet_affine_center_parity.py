"""A/B the half-voxel affine center on archived real nnU-Net crops."""

import argparse
import hashlib
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import keras
import numpy as np
from keras import ops

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_parity import (
    LabelContract,
    compare_tensor,
    medicai_outputs,
    target_contract,
    upstream_outputs,
)
from medicai.trainers.nnunet.transforms.random.random_affine import (
    LabelAwareAffine,
    SynchronizedScaleAffine,
)
from medicai.trainers.nnunet.transforms.spatial.center_crop import patch_crop_start
from medicai.transforms.random.affine import invert_affine_matrix


def center_offset(source: tuple[int, ...], target: tuple[int, ...]) -> tuple[float, ...]:
    """Shift active affine coordinates from the integer crop to the geometric center."""
    return tuple(
        (size - out) / 2 - patch_crop_start(size, out)
        for size, out in zip(source, target, strict=True)
    )


def adjust_sampling_center(matrix, offset: tuple[float, ...]):
    """Compose the existing inverse sampling matrix with an output-grid translation."""
    rank = len(offset)
    linear = matrix[:, :rank, :rank]
    shift = ops.einsum("bij,j->bi", linear, ops.convert_to_tensor(offset, dtype=matrix.dtype))
    translation = matrix[:, :rank, rank] + shift
    return ops.concatenate(
        (ops.concatenate((linear, translation[..., None]), axis=-1), matrix[:, rank:, :]), axis=1
    )


@contextmanager
def candidate_center(offset: tuple[float, ...]):
    """Patch the affine grid only inside this experiment; direct crops are untouched."""

    def wrap(original):
        def matrices(self, spatial_shape, batch_size):
            _, sampling, active = original(self, spatial_shape, batch_size)
            adjusted = adjust_sampling_center(sampling, offset)
            return invert_affine_matrix(adjusted), adjusted, active

        return matrices

    rotation = wrap(LabelAwareAffine._matrices)
    scale = wrap(SynchronizedScaleAffine._matrices)
    with (
        patch.object(LabelAwareAffine, "_matrices", rotation),
        patch.object(SynchronizedScaleAffine, "_matrices", scale),
    ):
        yield


def run(root: Path, output: Path, jit_compile: bool) -> dict:
    """Reuse archived inputs and compare only the two forced affine modes."""
    import torch

    torch.set_num_threads(2)
    reports = sorted(root.rglob("real_patch_*.json"))
    if not reports:
        raise FileNotFoundError(f"No real-patch report and archives found under {root}.")
    result = {"backend": keras.config.backend(), "jit_compile": jit_compile, "cases": {}}
    for report in reports:
        original = json.loads(report.read_text(encoding="utf-8"))
        for name, record in original["cases"].items():
            archive = report.parent / record["npz"]
            if hashlib.sha256(archive.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Archived input does not match the report: {archive}.")
            with np.load(archive, allow_pickle=False) as data:
                image, label = data["image"], data["label"]
                target, spacing = tuple(map(int, data["target_shape"])), tuple(
                    data["spacing"].tolist()
                )
            dummy = name.startswith("dummy_2d")
            offset = center_offset(label.shape, target)
            # Hold the categorical input fixed. This probe isolates coordinates,
            # not task-specific encoding or the normalization mask policy.
            contract = LabelContract(tuple(sorted({-1, *map(int, np.unique(label))})))
            kernels, scales = target_contract(target, dummy)
            row = {
                "source": label.shape,
                "target": target,
                "offset": offset,
                "archive_sha256": record["sha256"],
                "modes": {},
            }
            for mode in ("zoom", "rotate"):
                reference = upstream_outputs(
                    image, label, target, mode, scales, dummy=dummy, contract=contract
                )
                baseline = medicai_outputs(
                    image,
                    label,
                    target,
                    spacing,
                    mode,
                    kernels,
                    jit_compile=jit_compile,
                    contract=contract,
                    production_order=True,
                )
                candidate = baseline
                if any(offset):
                    with candidate_center(offset):
                        candidate = medicai_outputs(
                            image,
                            label,
                            target,
                            spacing,
                            mode,
                            kernels,
                            jit_compile=jit_compile,
                            contract=contract,
                            production_order=True,
                        )
                padding = reference["raw_label"] == -1
                row["modes"][mode] = {}
                for arm, values in (("baseline", baseline), ("candidate", candidate)):
                    checks = {
                        key: compare_tensor(
                            values[key], reference[key], tolerance=1e-5 if key == "image" else 0
                        )
                        for key in ("image", "raw_label")
                    }
                    checks["padding_mask"] = compare_tensor(values["raw_label"] == -1, padding)
                    if padding.any():
                        checks["padding_image"] = compare_tensor(
                            values["image"][padding], reference["image"][padding], tolerance=1e-5
                        )
                    row["modes"][mode][arm] = checks
            result["cases"][f"{original['dataset']}/{name}"] = row
            output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jit-compile", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.root, args.output, args.jit_compile)


if __name__ == "__main__":
    main()
