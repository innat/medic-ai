"""Locate the DRIVE ResEnc M capacity boundary without changing the planner."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import keras
import numpy as np
from keras import ops

from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_boundaries import save_json
from benchmarks.trainer_benchmark.nnunet.planning.nnunet_real_planner_memory import (
    prepare_real_data,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _profile_fit
from medicai.trainers.nnunet import CrossValidationConfig, nnUNetPipeline
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.preprocessing import hash_source_file

ARMS = {12: "resenc_m_current", 13: "resenc_m_final_head"}
WORKLOADS = ("prepare", "loader", "train", "validation", "train_then_validation")


def open_drive(work: Path, batch: int) -> tuple[nnUNetPipeline, dict]:
    """Open a distinct plan on the shared DRIVE cache."""
    arm = ARMS[batch]
    base = work / "shared"
    fixture = json.loads((base / "fixture.json").read_text(encoding="utf-8"))
    plan = fixture["arms"][arm]["network"]
    if fixture["dataset"] != "DRIVEPlannerMemory" or plan["patch_size"] != [512, 512]:
        raise ValueError("The probe requires the frozen native DRIVE ResEnc M boundary plans.")
    if plan["batch_size"] != batch or not plan["deep_supervision"]:
        raise ValueError("Unexpected planned batch size or disabled deep supervision.")
    pipeline = nnUNetPipeline(work / arm, manifest_file=base / "manifest.json")
    pipeline.fingerprint_path = base / "dataset_fingerprint.json"
    pipeline.preprocessed_dir = base / "preprocessed"
    pipeline.set_configuration("2d")
    return pipeline, fixture


def save_batch(path: Path, image: np.ndarray, targets: dict) -> None:
    """Freeze real, unmodified patch and deep-supervision arrays without pickle."""
    if image.ndim != 4 or "final" not in targets or len(targets) < 2:
        raise ValueError("Expected BHWC images with named deep-supervision targets.")
    np.savez(path, image=image, **targets)


def load_batch(path: Path) -> tuple:
    """Load one host batch; the caller controls placement."""
    with np.load(path, allow_pickle=False) as archive:
        return archive["image"], {key: archive[key] for key in archive.files if key != "image"}


def measured_batch(batch: tuple, mode: str, model: keras.Model) -> dict:
    """Synchronize actual Keras loss/metrics after one train or test step."""
    step = model.train_on_batch if mode == "train" else model.test_on_batch
    start = perf_counter()
    outputs = step(*batch, return_dict=True)
    loss = float(ops.convert_to_numpy(outputs["loss"]))
    if not np.isfinite(loss):
        raise ValueError(f"The {mode} step produced a nonfinite loss.")
    return {"seconds": perf_counter() - start, "loss": loss}


def run(args: argparse.Namespace) -> None:
    """Persist phase timings and the first failure, even when a CUDA call raises."""
    gpu = args.device == "gpu"
    report = {"workload": args.workload, "batch": args.batch, "backend": keras.config.backend()}
    phases = report["phases"] = {}

    def profile(name):
        report["stage"] = name
        phase = phases.setdefault(name, {})
        save_json(args.output, report)
        return (
            _profile_fit(phase, sample_interval_seconds=0.02, monitor_host=True)
            if gpu
            else nullcontext()
        )

    try:
        if keras.config.backend() != "jax" or (gpu and not keras.distribution.list_devices("gpu")):
            raise RuntimeError("The probe requires Keras JAX and an active requested device.")
        keras.utils.set_random_seed(57)
        keras.mixed_precision.set_global_policy("mixed_float16" if gpu else "float32")
        with keras.device("gpu:0" if gpu else "cpu"):
            if args.workload == "prepare":
                fixture = prepare_real_data("drive", args.dataset_root, args.work, (8.0,))
                report["cache_sha256"] = fixture["cache_sha256"]
            else:
                pipeline, fixture = open_drive(args.work, args.batch)
                report["cache_sha256"] = fixture["cache_sha256"]
                batches = args.work / f"batches_{args.batch}"
                if args.workload == "loader":
                    batches.mkdir(exist_ok=True)
                    for mode, split, count in (
                        ("train", "train", args.steps),
                        ("validation", "validation", 2),
                    ):
                        timings = []
                        with profile(f"loader_{mode}"):
                            with patch.object(
                                pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", args.steps
                            ):
                                stream = iter(
                                    pipeline.dataset(
                                        split=split,
                                        num_threads=4,
                                        cross_validation=CrossValidationConfig(**fixture["split"]),
                                    )
                                )
                                for index in range(count):
                                    started = perf_counter()
                                    image, targets = next(stream)
                                    timings.append(perf_counter() - started)
                                    if index == 0:
                                        save_batch(batches / f"{mode}.npz", image, targets)
                                del stream
                        phases[f"loader_{mode}"]["batch_seconds"] = timings
                else:
                    with profile("compile"):
                        pipeline.compile(jit_compile=gpu)
                        model = pipeline._compiled_trainer.model
                    modes = (
                        ("train", "validation")
                        if args.workload == "train_then_validation"
                        else (args.workload,)
                    )
                    for mode in modes:
                        phase = phases.setdefault(mode, {"steps": []})
                        with profile(mode):
                            path = batches / f"{mode}.npz"
                            phase["input_sha256"] = hash_source_file(path)
                            batch = load_batch(path)
                            before = int(ops.convert_to_numpy(model.optimizer.iterations))
                            for _ in range(args.steps if mode == "train" else 2):
                                phase["steps"].append(measured_batch(batch, mode, model))
                                save_json(args.output, report)
                            after = int(ops.convert_to_numpy(model.optimizer.iterations))
                            phase["optimizer_updates"] = after - before
                            if mode == "validation" and after != before:
                                raise RuntimeError("Validation unexpectedly updated the optimizer.")
                            del batch
        report["stage"] = "complete"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_json(args.output, report)


def main() -> None:
    """Prepare, freeze real loader outputs, or test one model phase in isolation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=tuple(ARMS), default=13)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if args.steps < 1 or (args.workload == "prepare" and args.dataset_root is None):
        parser.error("Use positive steps and supply --dataset-root for preparation.")
    run(args)


if __name__ == "__main__":
    main()
