"""Replay the same frozen upstream logits through both source-space exporters."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from benchmarks.trainer_benchmark.nnunet.nnunet_postprocessing_parity import (
    _compare_mask,
    _task_from_upstream,
    _write_json,
)


def compare_export(
    logits: np.ndarray,
    properties: dict,
    reference: Path,
    plans: dict,
    dataset: dict,
    configuration: str,
    output: Path,
    *,
    probability_atol: float = 1e-5,
) -> dict:
    """Compare the exports without running preprocessing, a model, or sliding windows."""
    from nnunetv2.inference.export_prediction import export_prediction_from_logits
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    from medicai.trainers.nnunet.inference.predictor import (
        PreparedVolume,
        VolumePrediction,
        export_prediction,
    )
    from medicai.trainers.nnunet.transforms.spatial.resampling import select_coarse_axis

    if plans["image_reader_writer"] not in {"SimpleITKIO", "NibabelIO"}:
        raise ValueError(
            "This NIfTI audit supports upstream readers with DHW order and no reorientation."
        )
    ending = dataset["file_ending"]
    if ending not in {".nii", ".nii.gz"}:
        raise ValueError("This export audit expects an upstream NIfTI artifact.")
    if logits.ndim != 4 or not np.isfinite(logits).all():
        raise ValueError("Expected finite upstream logits with shape (C, D, H, W).")

    manager = PlansManager(plans)
    config = manager.get_configuration(configuration)
    labels = manager.get_label_manager(dataset)
    task = _task_from_upstream(dataset, labels)
    if logits.shape[0] != labels.num_segmentation_heads:
        raise ValueError("The frozen logits do not match the upstream head count.")

    forward = manager.transpose_forward
    backward = tuple(manager.transpose_backward)
    array_order = (2, 1, 0)  # The upstream reader's DHW array writes as XYZ on disk.
    source = nib.load(reference)
    planned_shape = properties["shape_before_cropping"]
    shape = tuple(planned_shape[i] for i in backward)
    if tuple(shape[i] for i in array_order) != source.shape:
        raise ValueError("The NIfTI reference and recorded pre-crop shape do not match.")
    source_spacing = tuple(float(value) for value in properties["spacing"])
    if not np.allclose(source.header.get_zooms(), source_spacing[::-1], atol=1e-5, rtol=0):
        raise ValueError("The NIfTI reference and recorded source spacing do not match.")
    bounds = properties["bbox_used_for_cropping"]
    bbox = tuple(slice(*bounds[i]) for i in backward)
    planned_source_spacing = tuple(source_spacing[i] for i in forward)
    planned_spacing = tuple(config.spacing)
    if len(planned_spacing) == 2:
        planned_spacing = (planned_source_spacing[0], *planned_spacing)
    volume = PreparedVolume(
        np.empty(0, dtype=np.float32),
        shape,
        bbox,
        source.affine,
        reference,
        transpose_backward=backward,
        array_order=array_order,
        export_coarse_axis=select_coarse_axis(planned_spacing, planned_source_spacing),
    )

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Use an empty case output directory: {output}.")
    logits = np.asarray(logits, dtype=np.float32)
    upstream = output / "upstream"
    export_prediction_from_logits(
        logits, properties, config, manager, dataset, str(upstream), save_probabilities=True
    )
    # Upstream's two-class softmax foreground equals sigmoid(foreground - background).
    values = (logits[1:2] - logits[:1]) if task.task_type == "binary" else logits
    medicai_mask = output / "medicai.nii.gz"
    medicai_probs = output / "medicai.npz"
    export_prediction(
        volume,
        VolumePrediction(np.moveaxis(values, 0, -1), True),
        task,
        medicai_mask,
        medicai_probs,
    )

    with np.load(upstream.with_suffix(".npz"), allow_pickle=False) as archive:
        upstream_probs = archive["probabilities"].transpose(3, 2, 1, 0)
    if task.task_type == "binary":
        upstream_probs = upstream_probs[..., 1:2]
    with np.load(medicai_probs, allow_pickle=False) as archive:
        candidate_probs = archive["probabilities"]
    delta = (
        np.abs(upstream_probs - candidate_probs)
        if upstream_probs.shape == candidate_probs.shape
        else None
    )
    mask = _compare_mask(reference, upstream.with_suffix(ending), medicai_mask)
    return {
        "source_shape_xyz": source.shape,
        "task_type": task.task_type,
        "mask": mask,
        "probability_shapes": {"upstream": upstream_probs.shape, "medicai": candidate_probs.shape},
        "max_probability_error": float(delta.max()) if delta is not None else None,
        "mean_probability_error": float(delta.mean()) if delta is not None else None,
        "probability_atol": probability_atol,
        "probabilities_outside_tolerance": (
            int(np.count_nonzero(delta > probability_atol)) if delta is not None else None
        ),
        "matches": mask["matches"]
        and delta is not None
        and bool(np.all(delta <= probability_atol)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.artifacts
    dataset = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    plans = json.loads((root / "plans.json").read_text(encoding="utf-8"))
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    captures = {path.stem: path for path in (root / "pre_export").glob("*.npz")}
    if not captures or set(captures) != set(run["split"]["val"]):
        raise ValueError("The artifact directory must contain the whole recorded validation split.")
    results = {}
    for case, capture in sorted(captures.items()):
        folder = "replay_reference" if case == run["postprocessing_replay_case"] else "references"
        reference = root / folder / f"{case}{dataset['file_ending']}"
        with np.load(capture, allow_pickle=False) as data:
            results[case] = compare_export(
                data["logits"],
                json.loads(data["properties"].item()),
                reference,
                plans,
                dataset,
                run["configuration"],
                args.output_dir / case,
            )
    report = args.output_dir / "export_parity.json"
    _write_json(report, results)
    print(f"Wrote {report}")
    if not all(result["matches"] for result in results.values()):
        raise SystemExit("Source-space export mismatch; inspect the saved report.")


if __name__ == "__main__":
    main()
