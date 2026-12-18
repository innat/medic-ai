"""Sliding-window prediction and fold ensembling for registered NIfTI volumes."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral
from pathlib import Path
from typing import Any, Literal

import keras
import nibabel as nib
import numpy as np
from keras import ops

from medicai.trainers.nnunet.data.augmentation.transforms import _validate_mirror_axes
from medicai.trainers.nnunet.data.preprocessing.pipeline import (
    _load_image_channels,
    _normalize_and_resample_images,
    crop_to_nonzero,
)
from medicai.trainers.nnunet.utils.io import save_nifti, save_npz
from medicai.transforms import Resize
from medicai.utils.inference import sliding_window_inference

_NIFTI_EXTENSIONS = (".nii", ".nii.gz")
_SLICES_PER_BATCH = 8
_CHECKPOINT_FILES = {
    "best": "best_model.weights.h5",
    "final": "final_model.weights.h5",
    "latest": "checkpoint_latest.weights.h5",
}


@dataclass(frozen=True)
class _PreparedVolume:
    image: np.ndarray
    shape: tuple[int, ...]
    bbox: tuple[slice, ...]
    affine: np.ndarray
    reference: Path
    transpose_backward: tuple[int, int, int] = (0, 1, 2)


def _resolve_predict_folds(
    folds: int | Sequence[int] | Literal["all"], checkpoint: str | Path, configuration_dir: Path
) -> tuple[int, ...]:
    named_checkpoint = isinstance(checkpoint, str) and checkpoint in _CHECKPOINT_FILES
    if isinstance(folds, str):
        if folds != "all":
            raise ValueError('Specify an integer fold, a sequence of folds, or "all".')
        if not named_checkpoint:
            raise ValueError('Discovery with folds="all" requires a named checkpoint.')
        available = []
        for folder in configuration_dir.glob("fold_*"):
            suffix = folder.name.removeprefix("fold_")
            if suffix.isascii() and suffix.isdecimal() and str(int(suffix)) == suffix:
                if (folder / _CHECKPOINT_FILES[checkpoint]).is_file():
                    available.append(int(suffix))
        if not available:
            raise FileNotFoundError(
                f"No {checkpoint!r} fold checkpoints found in {configuration_dir}."
            )
        return tuple(sorted(available))

    values = (folds,) if isinstance(folds, Integral) else folds
    if (
        not isinstance(values, Sequence)
        or not values
        or any(
            isinstance(fold, bool) or not isinstance(fold, Integral) or fold < 0 for fold in values
        )
    ):
        raise ValueError("Provide at least one non-negative integer fold.")
    if len(set(values)) != len(values):
        raise ValueError("Prediction folds must be distinct.")
    if len(values) > 1 and not named_checkpoint:
        raise ValueError("Ensembling multiple folds requires a named checkpoint.")
    return tuple(int(fold) for fold in values)


def _ensemble_contract(manifest, plan, fingerprint, configuration: str) -> dict:
    """Record the data contract independently of the network architecture."""
    network = plan.configurations[configuration]
    return {
        "task": manifest.task.to_dict(),
        "region_names": list(manifest.task.regions),
        "target_spacing": network.target_spacing or plan.target_spacing,
        "transpose_forward": plan.transpose_forward,
        "normalization_schemes": plan.normalization_schemes,
        "intensity_stats": fingerprint.intensity_stats,
        "use_mask_for_norm": fingerprint.use_mask_for_norm,
    }


def _ordered_nifti_paths(
    inputs: str | Path | Sequence[str | Path] | Mapping[str, str | Path],
    modalities: Sequence[str],
) -> list[Path]:
    if isinstance(inputs, Mapping):
        if set(inputs) != set(modalities):
            raise ValueError(f"Input modalities must match {list(modalities)}.")
        paths = [Path(inputs[name]) for name in modalities]
    elif isinstance(inputs, (str, Path)):
        paths = [Path(inputs)]
    else:
        paths = [Path(path) for path in inputs]
    if len(paths) != len(modalities):
        raise ValueError(f"Expected {len(modalities)} modality paths, got {len(paths)}.")
    if not all(path.name.lower().endswith(_NIFTI_EXTENSIONS) for path in paths):
        raise ValueError("Volume prediction currently requires registered 3D NIfTI inputs.")
    return paths


def _prepare_volume(
    paths, *, manifest, plan, network, fingerprint, configuration, spacing=None
) -> _PreparedVolume:
    images, source_spacing, shape, rank, affine = _load_image_channels(
        paths, original_spacing_override=spacing
    )
    if rank != 3 or len(images) != network.n_modalities or len(images) != len(paths):
        raise ValueError("Provide one 3D NIfTI volume per planned modality.")
    cropped, _, bbox = crop_to_nonzero(np.stack(images, axis=-1))
    order = plan.transpose_forward
    image = _normalize_and_resample_images(
        cropped.transpose((*order, rank)),
        [source_spacing[i] for i in order],
        network.target_spacing or plan.target_spacing,
        configuration,
        manifest.modalities,
        plan.normalization_schemes,
        fingerprint.intensity_stats,
        fingerprint.use_mask_for_norm,
    )
    return _PreparedVolume(
        image, tuple(shape), bbox, affine, paths[0], tuple(plan.transpose_backward)
    )


def _checkpoint_mirror_axes(
    provenance: dict, *, spatial_rank: int, mirroring: bool
) -> tuple[int, ...]:
    if not mirroring:
        return ()
    axes = provenance.get("run_metadata", {}).get("inference_mirror_axes")
    if axes is None:
        raise ValueError(
            "Test-time mirroring requires recorded training mirror axes. "
            "Use mirroring=False for a checkpoint without that information."
        )
    return _validate_mirror_axes(axes, spatial_rank)


class _FinalOutputPredictor:
    """Expose only the full-resolution head to the sliding-window helper."""

    def __init__(self, model: Any, mirror_axes: tuple[int, ...] = ()) -> None:
        self.model = model
        # Window tensors have one batch dimension before their spatial axes.
        tensor_axes = tuple(axis + 1 for axis in mirror_axes)
        self._flip_groups = tuple(
            axes
            for size in range(1, len(tensor_axes) + 1)
            for axes in combinations(tensor_axes, size)
        )

    def _predict_head(self, x: Any) -> Any:
        outputs = self.model(x, training=False)
        if isinstance(outputs, dict):
            outputs = outputs["final"]
        elif isinstance(outputs, (list, tuple)):
            names = self.model.nnunet_output_spec["names"]
            outputs = outputs[names.index("final")]
        return ops.stop_gradient(ops.cast(outputs, "float32"))

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        if not self._flip_groups:
            return ops.convert_to_numpy(self._predict_head(x))

        x = ops.convert_to_tensor(x)
        prediction = self._predict_head(x)
        for axes in self._flip_groups:
            mirrored = self._predict_head(ops.flip(x, axis=axes))
            prediction = prediction + ops.flip(mirrored, axis=axes)
        return ops.convert_to_numpy(prediction / (len(self._flip_groups) + 1))


def _predict_volume(
    model, image, network, *, overlap, mode, padding_mode, cval, mirror_axes=()
) -> np.ndarray:
    predictor = _FinalOutputPredictor(model, mirror_axes=mirror_axes)

    def predict_windows(batch):
        return sliding_window_inference(
            x=batch,
            model=predictor,
            num_classes=network.n_classes,
            roi_size=network.patch_size,
            sw_batch_size=1,
            overlap=overlap,
            mode=mode,
            padding_mode=padding_mode,
            cval=cval,
        )

    if network.spatial_dims == 3:
        return predict_windows(image[None])[0]

    probabilities = np.empty((*image.shape[:3], network.n_classes), dtype=np.float32)
    for start in range(0, image.shape[0], _SLICES_PER_BATCH):
        slab = slice(start, start + _SLICES_PER_BATCH)
        probabilities[slab] = predict_windows(image[slab])
    return probabilities


def _resize_probabilities(probabilities: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if probabilities.shape[:-1] == shape:
        return probabilities
    with keras.device("cpu"):
        resize = Resize(
            keys=["image"], target_shape=shape, interpolation="trilinear", input_layout="DHWC"
        )
        return ops.convert_to_numpy(resize({"image": probabilities})["image"])


def _channel_names(task) -> list[str]:
    if task.task_type == "region_based":
        return list(task.regions)
    label_names = {number: name for name, number in task.labels.items()}
    if task.task_type == "binary":
        return [label_names[(task.target_class_ids or [1])[0]]]
    return [label_names[index] for index in sorted(label_names)]


def _decode(probabilities, task) -> tuple[np.ndarray, list[str]]:
    if task.task_type == "region_based":
        segmentation = np.zeros(probabilities.shape[:-1], dtype=np.int32)
        for index, label_id in enumerate(task.regions_class_order):
            segmentation[probabilities[..., index] > 0.5] = label_id
        return segmentation, _channel_names(task)
    if task.task_type == "binary":
        foreground = (task.target_class_ids or [1])[0]
        return (probabilities[..., 0] > 0.5).astype(np.int32) * foreground, _channel_names(task)
    return np.argmax(probabilities, axis=-1).astype(np.int32), _channel_names(task)


def _export_prediction(
    volume,
    probabilities,
    task,
    output_path,
    probabilities_path,
    *,
    folds: tuple[int, ...] | None = None,
) -> None:
    crop_shape = tuple(axis.stop - axis.start for axis in volume.bbox)
    backward = volume.transpose_backward
    planned_crop_shape = tuple(crop_shape[backward.index(i)] for i in range(len(backward)))
    cropped = _resize_probabilities(probabilities, planned_crop_shape).transpose((*backward, 3))
    segmentation, names = _decode(cropped, task)
    full_segmentation = np.zeros(volume.shape, dtype=np.int32)
    full_segmentation[volume.bbox] = segmentation
    header = nib.load(str(volume.reference)).header
    save_nifti(full_segmentation, volume.affine, output_path, header, dtype=np.int32)

    if probabilities_path is not None:
        full = np.zeros((*volume.shape, cropped.shape[-1]), dtype=np.float32)
        if task.task_type == "multi_class":
            full[..., 0] = 1.0  # Outside the training crop only background is possible.
        full[volume.bbox] = cropped
        archive = {
            "probabilities": full.transpose(2, 1, 0, 3),
            "channel_names": np.asarray(names),
            "affine": volume.affine,
        }
        if folds is not None:
            archive["folds"] = np.asarray(folds, dtype=np.int64)
        save_npz(archive, probabilities_path)
