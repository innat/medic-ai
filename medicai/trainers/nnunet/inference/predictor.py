"""Sliding-window prediction for NumPy, TIFF, and registered NIfTI inputs."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from numbers import Integral
from pathlib import Path
from typing import Any, Literal

import keras
import nibabel as nib
import numpy as np
from keras import ops
from scipy.special import expit, softmax

from medicai.trainers.nnunet.inference.sliding_window import gaussian_tile_weights, window_starts
from medicai.trainers.nnunet.inference.tta import NO_TTA, TTAConfig
from medicai.trainers.nnunet.metadata.manifest import (
    _ARRAY_SUFFIXES,
    TaskSpec,
    load_sidecar_spacing,
)
from medicai.trainers.nnunet.models.unet import UNet
from medicai.trainers.nnunet.preprocessing import (
    load_image_channels,
    normalize_and_resample_images,
)
from medicai.trainers.nnunet.transforms.spatial.crop_foreground import crop_to_nonzero
from medicai.trainers.nnunet.transforms.spatial.resampling import (
    resize_export_scores,
    resize_spatial,
    select_coarse_axis,
)
from medicai.trainers.nnunet.utils.config import _LEGACY_NORMALIZATION_VERSION
from medicai.trainers.nnunet.utils.io import save_nifti, save_npz
from medicai.utils.inference import (
    extract_patches,
    merge_patches,
    predict_patches,
    sliding_window_inference,
)

_NIFTI_EXTENSIONS = (".nii", ".nii.gz")
_SLICES_PER_BATCH = 8
# TODO(release-cleanup): Remove fixed-stride compatibility after regenerating
# pre-release validation reports and cascade priors on the nnU-Net grid.
_LEGACY_WINDOW_POLICY = "fixed_stride"
_NNUNET_WINDOW_POLICY = "nnunet"
_CHECKPOINT_FILES = {
    "best": "best_model.weights.h5",
    "final": "final_model.weights.h5",
    "latest": "checkpoint_latest.weights.h5",
}


@dataclass(frozen=True)
class PreparedVolume:
    image: np.ndarray
    shape: tuple[int, ...]
    bbox: tuple[slice, ...]
    affine: np.ndarray | None
    reference: Path
    transpose_backward: tuple[int, ...] = (0, 1, 2)
    array_order: tuple[int, ...] = (2, 1, 0)
    source_spacing: tuple[float, ...] | None = None
    planned_spacing: tuple[float, ...] | None = None
    export_coarse_axis: int | None = None


def resolve_predict_folds(
    folds: int | Sequence[int] | Literal["all", "refit"],
    checkpoint: str | Path,
    configuration_dir: Path,
) -> tuple[int | Literal["all"], ...]:
    """Resolve numbered folds or select the single whole-dataset refit."""
    named_checkpoint = isinstance(checkpoint, str) and checkpoint in _CHECKPOINT_FILES
    if isinstance(folds, str):
        if folds == "refit":
            return ("all",)
        if folds != "all":
            raise ValueError('Specify an integer fold, a sequence of folds, "all", or "refit".')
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


def ensemble_contract(manifest, plan, fingerprint, configuration: str) -> dict:
    """Record the data contract independently of the network architecture."""
    network = plan.configurations[configuration]
    contract = {
        "task": manifest.task.to_dict(),
        "region_names": list(manifest.task.regions),
        "target_spacing": network.target_spacing or plan.target_spacing,
        "transpose_forward": plan.transpose_forward,
        "normalization_schemes": plan.normalization_schemes,
        "intensity_stats": fingerprint.intensity_stats,
        "use_mask_for_norm": fingerprint.use_mask_for_norm,
    }
    if plan.uses_separate_coarse_axis(configuration):
        contract["separate_coarse_axis"] = True
    if plan.label_aware_resampling:
        contract["label_aware_resampling"] = True
    if plan.image_resampling != "linear":
        contract["image_resampling"] = plan.image_resampling
    if plan.normalization_version != _LEGACY_NORMALIZATION_VERSION:
        contract["normalization_version"] = plan.normalization_version
    return contract


def ordered_paths(
    inputs: str | Path | Sequence[str | Path] | Mapping[str, str | Path],
    modalities: Sequence[str],
    *,
    packed: bool = False,
) -> list[Path]:
    if isinstance(inputs, Mapping):
        if set(inputs) != set(modalities):
            raise ValueError(f"Input modalities must match {list(modalities)}.")
        paths = [Path(inputs[name]) for name in modalities]
    elif isinstance(inputs, (str, Path)):
        paths = [Path(inputs)]
    else:
        paths = [Path(path) for path in inputs]
    if len(paths) != len(modalities) and not (packed and len(paths) == 1):
        raise ValueError(f"Expected {len(modalities)} modality paths, got {len(paths)}.")
    return paths


def prediction_paths(
    inputs: str | Path | Sequence[str | Path] | Mapping[str, str | Path],
    modalities: Sequence[str],
    spatial_dims: int,
) -> tuple[list[Path], bool]:
    paths = ordered_paths(inputs, modalities, packed=spatial_dims == 2)
    suffixes = {path.suffix.lower() for path in paths}
    if spatial_dims == 2:
        if suffixes != {".npy"}:
            raise ValueError("Native 2D prediction requires .npy input images.")
        return paths, True
    if suffixes <= set(_ARRAY_SUFFIXES):
        return paths, True
    if all(path.name.lower().endswith(_NIFTI_EXTENSIONS) for path in paths):
        return paths, False
    raise ValueError("Use aligned 3D NumPy/TIFF inputs or registered NIfTI volumes, not a mix.")


def prepare_volume(
    paths, *, manifest, plan, network, fingerprint, configuration, spacing=None, input_layout=None
) -> PreparedVolume:
    expected_rank = len(plan.transpose_forward)
    array_input = paths[0].suffix.lower() in _ARRAY_SUFFIXES
    if array_input:
        input_layout = (
            input_layout or manifest.image_layout or ("HW" if expected_rank == 2 else None)
        )
        if input_layout is None:
            raise ValueError("3D NumPy/TIFF prediction requires an explicit input_layout.")
        input_layout = input_layout.upper()
        if spacing is None and any(path.suffix.lower() in {".tif", ".tiff"} for path in paths):
            spacing = load_sidecar_spacing(paths)
            if spacing is None:
                raise ValueError("TIFF prediction requires spacing or a TIFF spacing sidecar.")
        if spacing is not None and (
            len(spacing) != expected_rank
            or any(not np.isfinite(value) or value <= 0 for value in spacing)
        ):
            raise ValueError(f"Array spacing must contain {expected_rank} finite positive values.")

    images, source_spacing, shape, rank, affine = load_image_channels(
        paths,
        original_spacing_override=spacing,
        image_layout=input_layout,
    )
    if rank != expected_rank or len(images) != network.n_modalities:
        raise ValueError(
            f"Expected {network.n_modalities} input channels with {expected_rank} spatial axes."
        )
    if rank == 3 and len(images) != len(paths):
        raise ValueError("Provide one 3D volume per planned modality.")

    cropped, _, bbox = crop_to_nonzero(np.stack(images, axis=-1), spatial_dims=rank)
    order = plan.transpose_forward
    planned_source_spacing = tuple(source_spacing[i] for i in order)
    planned_spacing = tuple(network.target_spacing or plan.target_spacing)
    separate_coarse_axis = plan.uses_separate_coarse_axis(configuration)
    image = normalize_and_resample_images(
        cropped.transpose((*order, rank)),
        planned_source_spacing,
        planned_spacing,
        configuration,
        manifest.channel_names,
        plan.normalization_schemes,
        fingerprint.intensity_stats,
        fingerprint.use_mask_for_norm,
        separate_coarse_axis=separate_coarse_axis,
        image_resampling=plan.image_resampling,
        normalization_version=plan.normalization_version,
    )

    axes = "HW" if rank == 2 else "DHW"
    array_order = (
        tuple(axes.index(axis) for axis in input_layout if axis != "C")
        if array_input
        else (2, 1, 0)
    )
    return PreparedVolume(
        image,
        tuple(shape),
        bbox,
        affine,
        paths[0],
        tuple(plan.transpose_backward),
        array_order,
        tuple(source_spacing[axis] for axis in array_order),
        planned_spacing if separate_coarse_axis else None,
        (
            select_coarse_axis(planned_spacing, planned_source_spacing)
            if separate_coarse_axis
            else None
        ),
    )


@dataclass(frozen=True)
class VolumePrediction:
    values: np.ndarray
    from_logits: bool
    window_policy: str = _LEGACY_WINDOW_POLICY

    @property
    def score_space(self) -> Literal["logits", "probabilities"]:
        return "logits" if self.from_logits else "probabilities"

    def add(self, other: "VolumePrediction") -> None:
        if self.from_logits != other.from_logits:
            raise ValueError("Cannot ensemble folds that mix logits and probability outputs.")
        if self.values.shape != other.values.shape:
            raise ValueError("Cannot ensemble folds with different score shapes.")
        if self.window_policy != other.window_policy:
            raise ValueError("Cannot ensemble folds with different sliding-window policies.")
        self.values[...] += other.values


class FinalOutputPredictor(keras.Model):
    """Expose only the full-resolution head to the sliding-window helper."""

    def __init__(
        self,
        model: Any,
        *,
        tta: TTAConfig = NO_TTA,
        score_space: str = "auto",
        jit_compile: bool | None = None,
    ) -> None:
        super().__init__(autocast=False)
        self.model = model
        logit_head = getattr(model, "predict_logits", None)
        if (
            isinstance(model, UNet)
            and type(model).call is not UNet.call
            and type(model).predict_logits is UNet.predict_logits
        ):
            # A custom call may replace the final head, not just its activation.
            logit_head = None
        self._logit_head = (
            logit_head if callable(logit_head) and score_space != "probabilities" else None
        )
        if score_space == "logits" and self._logit_head is None:
            raise ValueError("The recorded inference policy requires a callable predict_logits().")
        self.from_logits = self._logit_head is not None
        self._views = tta.views[1:]
        if jit_compile is None:
            # Torch uses a separate compiler; keep its eager execution path unchanged.
            jit_compile = keras.config.backend() in {"jax", "tensorflow"}
        if jit_compile and isinstance(model, keras.Model) and model.supports_jit:
            # Compile the adapter, not the training model: its call returns only
            # final scores (and averages augmented logits before the host transfer).
            self.compile(optimizer=None, jit_compile=True)

    def _predict_head(self, x: Any) -> Any:
        if self._logit_head is not None:
            return ops.stop_gradient(ops.cast(self._logit_head(x), "float32"))
        outputs = self.model(x, training=False)
        if isinstance(outputs, dict):
            outputs = outputs["final"]
        elif isinstance(outputs, (list, tuple)):
            names = self.model.nnunet_output_spec["names"]
            outputs = outputs[names.index("final")]
        return ops.stop_gradient(ops.cast(outputs, "float32"))

    def predict_tensor(self, x: Any) -> Any:
        """Return the final-head scores before converting to NumPy."""
        if not self._views:
            return self._predict_head(x)

        x = ops.convert_to_tensor(x)
        prediction = self._predict_head(x)
        if self.compiled:
            # Keep additional views in one loop body instead of unrolling the network.
            forward = tuple(view.apply for view in self._views)
            inverse = tuple(view.inverse for view in self._views)

            def accumulate(index, total):
                scores = self._predict_head(ops.switch(index, forward, x))
                return total + ops.switch(index, inverse, scores)

            prediction = ops.fori_loop(0, len(self._views), accumulate, prediction)
        else:
            for view in self._views:
                prediction = prediction + view.inverse(self._predict_head(view.apply(x)))
        return prediction / (len(self._views) + 1)

    def call(self, inputs: Any) -> Any:
        """Run the tile head as a Keras prediction step."""
        return self.predict_tensor(inputs)

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        """Return tile scores on the host for CPU blending."""
        if self.compiled:
            # The window iterator already produces a batch; avoid a second data adapter.
            return self.predict_on_batch(x)
        return ops.convert_to_numpy(self.predict_tensor(x))


def predict_volume(
    model,
    image,
    network,
    *,
    overlap,
    mode,
    padding_mode,
    cval,
    tta=NO_TTA,
    score_space="auto",
    window_policy=_NNUNET_WINDOW_POLICY,
) -> VolumePrediction:
    predictor = (
        model
        if isinstance(model, FinalOutputPredictor)
        else FinalOutputPredictor(model, tta=tta, score_space=score_space)
    )
    if window_policy not in (_LEGACY_WINDOW_POLICY, _NNUNET_WINDOW_POLICY):
        raise ValueError(f"Unknown sliding-window policy: {window_policy!r}.")
    if not 0 <= overlap < 1:
        raise ValueError(f"Overlap must be >= 0 and < 1, got {overlap}.")

    def predict_windows(batch: np.ndarray) -> np.ndarray:
        if window_policy == _LEGACY_WINDOW_POLICY:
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
        patch_size = tuple(network.patch_size)
        weights = gaussian_tile_weights(patch_size) if mode == "gaussian" else None
        # Reuse shared padding and stitching; replace the coarse grid with nnU-Net's tile starts.
        padded, info = extract_patches(
            batch,
            patch_size,
            overlap=0,
            mode=mode,
            padding_mode=padding_mode,
            cval=cval,
            roi_weight_map=weights,
        )
        axes = [window_starts(n, p, overlap) for n, p in zip(info["padded_image_size"], patch_size)]
        info["slices"] = [
            tuple(slice(start, start + patch) for start, patch in zip(starts, patch_size))
            for starts in product(*axes)
        ]
        patches = predict_patches(padded, info, predictor, sw_batch_size=1)
        return merge_patches(patches, info, num_classes=network.n_classes)

    if image.ndim == network.spatial_dims + 1:
        return VolumePrediction(
            predict_windows(image[None])[0], predictor.from_logits, window_policy
        )

    scores = np.empty((*image.shape[:3], network.n_classes), dtype=np.float32)
    for start in range(0, image.shape[0], _SLICES_PER_BATCH):
        slab = slice(start, start + _SLICES_PER_BATCH)
        scores[slab] = predict_windows(image[slab])
    return VolumePrediction(scores, predictor.from_logits, window_policy)


def restore_probabilities(
    prediction: VolumePrediction,
    shape: tuple[int, ...],
    task_type: str,
    *,
    coarse_axis: int | None = None,
    source_export: bool = False,
) -> np.ndarray:
    """Resize scores before activation, preserving the cascade alignment grid."""
    resize = resize_export_scores if source_export else resize_spatial
    scores = resize(prediction.values, shape, coarse_axis=coarse_axis)
    if not prediction.from_logits:
        return scores
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite logits cannot be exported as segmentation probabilities.")
    return softmax(scores, axis=-1) if task_type == "multi_class" else expit(scores)


def channel_names(task: TaskSpec) -> list[str]:
    """Return the exported channel names in class-ID or declared region order."""
    if task.task_type == "region_based":
        return list(task.regions)
    label_names = {number: name for name, number in task.class_names.items()}
    return [label_names[index] for index in sorted(label_names)]


def decode(probabilities: np.ndarray, task: TaskSpec) -> tuple[np.ndarray, list[str]]:
    """Decode channel-last probabilities to a categorical mask and channel names."""
    names = channel_names(task)
    if probabilities.shape[-1] != len(names):
        raise ValueError(
            f"Expected {len(names)} prediction channels for {names}, "
            f"got {probabilities.shape[-1]}."
        )
    if task.task_type == "region_based":
        segmentation = np.zeros(probabilities.shape[:-1], dtype=np.int32)
        for index, label_id in enumerate(task.regions_class_order):
            segmentation[probabilities[..., index] > 0.5] = label_id
        return segmentation, names
    return np.argmax(probabilities, axis=-1).astype(np.int32), names


def export_prediction(
    volume,
    prediction: VolumePrediction,
    task,
    output_path,
    probabilities_path,
    *,
    folds: tuple[int | Literal["all"], ...] | None = None,
) -> None:
    crop_shape = tuple(axis.stop - axis.start for axis in volume.bbox)
    backward = volume.transpose_backward
    planned_crop_shape = tuple(crop_shape[backward.index(i)] for i in range(len(backward)))
    rank = len(volume.shape)
    cropped = restore_probabilities(
        prediction,
        planned_crop_shape,
        task.task_type,
        coarse_axis=volume.export_coarse_axis,
        source_export=True,
    ).transpose((*backward, rank))
    segmentation, names = decode(cropped, task)
    full_segmentation = np.zeros(volume.shape, dtype=np.int32)
    full_segmentation[volume.bbox] = segmentation
    if volume.affine is None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as stream:
            np.save(stream, full_segmentation.transpose(volume.array_order), allow_pickle=False)
    else:
        header = nib.load(str(volume.reference)).header
        save_nifti(full_segmentation, volume.affine, output_path, header, dtype=np.int32)

    if probabilities_path is not None:
        full = np.zeros((*volume.shape, cropped.shape[-1]), dtype=np.float32)
        if task.task_type == "multi_class":
            full[..., 0] = 1.0  # Outside the training crop only background is possible.
        full[volume.bbox] = cropped
        archive = {
            "probabilities": full.transpose((*volume.array_order, rank)),
            "channel_names": np.asarray(names),
            "score_space": np.asarray(prediction.score_space),
            "window_policy": np.asarray(prediction.window_policy),
        }
        if volume.affine is not None:
            archive["affine"] = volume.affine
        else:
            axes = "HW" if rank == 2 else "DHW"
            archive["spacing"] = np.asarray(volume.source_spacing)
            archive["spatial_layout"] = "".join(axes[axis] for axis in volume.array_order)
        if folds is not None:
            archive["folds"] = np.asarray(folds, dtype=None if folds == ("all",) else np.int64)
        save_npz(archive, probabilities_path)
