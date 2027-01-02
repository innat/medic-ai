"""Attribute archived ACDC export differences to resampling or softmax."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import ndimage
from scipy.special import softmax

from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_boundaries import save_json


def read_case(archive: ZipFile, case: str) -> tuple[np.ndarray, dict]:
    """Read the frozen input without extracting it or loading pickled objects."""
    with np.load(io.BytesIO(archive.read(f"{case}.npz")), allow_pickle=False) as data:
        return data["logits"], json.loads(data["properties"].item())


def reference_resize(values: np.ndarray, shape: tuple[int, ...], axis: int | None) -> np.ndarray:
    """Independent FP64 linear resize on the half-pixel grid, with edge extension."""
    scale = [target / source for source, target in zip(values.shape[:3], shape, strict=True)]
    if axis is not None:
        scale[axis] = 1.0
    result = ndimage.zoom(
        values.astype(np.float64), (*scale, 1.0), order=1, mode="nearest", grid_mode=True
    )
    if axis is not None and result.shape[axis] != shape[axis]:
        size = shape[axis]
        indices = (2 * np.arange(size, dtype=np.intp) + 1) * result.shape[axis] // (2 * size)
        result = np.take(result, indices, axis=axis)
    return result.astype(np.float32)


def compare_scores(
    upstream: np.ndarray, candidate: np.ndarray, upstream_probs: np.ndarray, atol: float
) -> dict:
    """Hold one stage fixed at a time and report samples on the restored grid."""
    shared_softmax = softmax(upstream, axis=-1)
    candidate_probs = softmax(candidate, axis=-1)
    logits_delta = np.abs(upstream - candidate)
    softmax_delta = np.abs(upstream_probs - shared_softmax)
    delta = np.abs(upstream_probs - candidate_probs)
    offsets = np.flatnonzero(delta > atol)
    details = []
    for offset in offsets[:8]:
        index = np.unravel_index(offset, delta.shape)
        details.append(
            {
                "planned_crop_index": [int(i) for i in index],
                "upstream_logit": float(upstream[index]),
                "medicai_logit": float(candidate[index]),
                "probability_error": float(delta[index]),
                "softmax_only_error": float(softmax_delta[index]),
            }
        )
    return {
        "max_logit_error": float(logits_delta.max()),
        "max_softmax_only_error": float(softmax_delta.max()),
        "max_resample_only_probability_error": float(
            np.max(np.abs(shared_softmax - candidate_probs))
        ),
        "max_probability_error": float(delta.max()),
        "probability_outliers": int(offsets.size),
        "different_hard_voxels": int(np.count_nonzero(upstream.argmax(-1) != candidate.argmax(-1))),
        "examples": details,
    }


def run(args: argparse.Namespace) -> None:
    """Run the native reference or compare it against the production JAX export math."""
    args.work.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        plans = json.loads(archive.read("plans.json"))
        dataset = json.loads(archive.read("dataset.json"))
        run_info = json.loads(archive.read("run.json"))
        config_name = run_info["configuration"]
        config_spacing = plans["configurations"][config_name]["spacing"]
        if args.engine == "upstream":
            from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

            manager = PlansManager(plans)
            config = manager.get_configuration(config_name)
            label_manager = manager.get_label_manager(dataset)
        else:
            import keras

            from medicai.trainers.nnunet.transforms.spatial.resampling import (
                resize_export_scores,
                resize_spatial,
                select_coarse_axis,
            )

            if keras.config.backend() != "jax":
                raise ValueError("Run the MedicAI arm with the JAX backend.")

        results = {}
        for case in args.cases or sorted(run_info["records"]):
            logits, properties = read_case(archive, case)
            shape = tuple(properties["shape_after_cropping_and_before_resampling"])
            spacing = tuple(properties["spacing"][i] for i in plans["transpose_forward"])
            path = args.work / f"{case}.npz"
            if args.engine == "upstream":
                resized = config.resampling_fn_probabilities(logits, shape, config_spacing, spacing)
                probabilities = np.asarray(label_manager.apply_inference_nonlin(resized))
                np.savez(path, resized=resized, probabilities=probabilities)
                continue
            axis = select_coarse_axis(config_spacing, spacing)
            values = np.moveaxis(logits, 0, -1)
            legacy = resize_spatial(values, shape, coarse_axis=axis)
            oracle = reference_resize(values, shape, axis)
            production = resize_export_scores(values, shape, coarse_axis=axis)
            with np.load(path, allow_pickle=False) as data:
                upstream = np.moveaxis(data["resized"], 0, -1)
                probs = np.moveaxis(data["probabilities"], 0, -1)
            results[case] = {
                "separate_axis": axis,
                "input_shape": list(values.shape[:3]),
                "output_shape": list(shape),
                "legacy_grid": compare_scores(upstream, legacy, probs, args.atol),
                "production_grid": compare_scores(upstream, production, probs, args.atol),
                "upstream_vs_fp64_grid": float(np.max(np.abs(upstream - oracle))),
                "legacy_vs_fp64_grid": float(np.max(np.abs(legacy - oracle))),
                "production_vs_fp64_grid": float(np.max(np.abs(production - oracle))),
            }
        if args.engine == "medicai":
            save_json(args.output, {"probability_atol": args.atol, "cases": results})


def main() -> None:
    """Keep the native upstream and MedicAI JAX reference processes isolated."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("upstream", "medicai"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()
    if args.engine == "medicai" and args.output is None:
        parser.error("The MedicAI comparison requires --output.")
    run(args)


if __name__ == "__main__":
    main()
