"""Compare stable/nightly Keras training with live or prebuilt BraTS batches."""

import argparse
import os
import subprocess
import sys
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import (
    _array_digest,
    _batch_arrays,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _CONFIG,
    _CONTROLS,
    _find_cases,
    _folds,
    _prepare_medicai,
    _read_json,
    _run_medicai,
    _write_json,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_workflow_timing import _summarize

_ARMS = {
    "torch_stable_live": ("torch", False, False),
    "torch_nightly_live": ("torch", True, False),
    "torch_stable_replay": ("torch", False, True),
    "torch_nightly_replay": ("torch", True, True),
    "tensorflow_live": ("tensorflow", False, False),
    "tensorflow_replay": ("tensorflow", False, True),
    "jax_live": ("jax", False, False),
}
_REPLAYS = 2


def _settings() -> argparse.Namespace:
    return argparse.Namespace(
        fold=1,
        seed=19,
        epochs=2,
        train_steps=12,
        val_steps=2,
        batch_size=2,
        patch_size=[128] * 3,
        training_only=True,
        trace_jax_fit=False,
        loader_stages=None,
        diagnose_jax_steps=0,
        full_grid_reference=False,
        audit_initial_weights=True,
    )


def _prepare(cases: dict, splits: list[dict], inputs: Path) -> None:
    import jax
    import keras

    from medicai.trainers.nnunet import CrossValidationConfig

    if keras.config.backend() != "jax" or jax.default_backend() != "cpu":
        raise ValueError("Prepare the replay batches using JAX CPU.")
    args = _settings()
    keras.utils.set_random_seed(args.seed)
    manifest = {}
    with TemporaryDirectory(prefix="preparing-", dir=inputs.parent) as scratch:
        pipeline, _ = _prepare_medicai(args, Path(scratch), cases, {})
        cv = CrossValidationConfig(splits=splits)
        for split in ("train", "validation"):
            stream = pipeline.dataset(
                fold=args.fold, split=split, cross_validation=cv, num_threads=1, seed=args.seed
            )
            manifest[split] = []
            for index, batch in enumerate(islice(stream, _REPLAYS)):
                arrays = _batch_arrays(batch)
                np.savez(inputs / f"{split}-{index}.npz", **arrays)
                manifest[split].append(
                    {name: _array_digest(value) for name, value in arrays.items()}
                )
            if len(manifest[split]) != _REPLAYS:
                raise ValueError(f"Expected {_REPLAYS} replay batches for {split}.")
    _write_json(inputs / "digests.json", manifest)


def _replay_builder(inputs: Path):
    import grain.python as grain

    manifest = _read_json(inputs / "digests.json")
    batches = {split: [] for split in ("train", "validation")}
    for split, saved in batches.items():
        for index in range(_REPLAYS):
            with np.load(inputs / f"{split}-{index}.npz", allow_pickle=False) as archive:
                arrays = dict(archive)
            if {name: _array_digest(value) for name, value in arrays.items()} != manifest[split][
                index
            ]:
                raise ValueError(f"Corrupted {split} replay batch {index}.")
            saved.append(
                (
                    arrays["image"],
                    {
                        name[7:]: value
                        for name, value in arrays.items()
                        if name.startswith("target_")
                    },
                )
            )

    def build(patch_dataset, *, num_threads, num_epochs=1, start_epoch=0, **_):
        source = batches["train" if patch_dataset.augment else "validation"]
        count = len(patch_dataset)
        repeats = (count * num_epochs + len(source) - 1) // len(source)
        return (
            grain.MapDataset.source(source)
            .repeat(repeats)[start_epoch * count : num_epochs * count]
            .to_iter_dataset(read_options=grain.ReadOptions(num_threads=num_threads))
        )

    return build, manifest


def _environment(name: str, nightly_path: Path, base: dict[str, str]) -> dict[str, str]:
    backend, nightly, _ = _ARMS[name]
    env = dict(
        base,
        KERAS_BACKEND=backend,
        JAX_ENABLE_COMPILATION_CACHE="false",
        TF_FORCE_GPU_ALLOW_GROWTH="true",
    )
    if nightly:
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(nightly_path), env.get("PYTHONPATH")))
        )
    return env


def _fit(
    name: str, cases: dict, splits: list[dict], inputs: Path, work: Path, nightly_path: Path
) -> None:
    import keras

    backend, nightly, replay = _ARMS[name]
    print(
        f"Keras {keras.__version__}: {keras.__file__}, backend={keras.config.backend()}", flush=True
    )
    if (
        keras.config.backend() != backend
        or (Path(keras.__file__).resolve().is_relative_to(nightly_path.resolve())) != nightly
    ):
        raise RuntimeError(f"Wrong Keras installation or backend for {name}.")
    args = _settings()
    report = {
        "split": splits[args.fold],
        "configuration": _CONFIG,
        "precision": "mixed_float16",
        "mirroring": False,
        **{key: getattr(args, key) for key in _CONTROLS if key not in ("split", "configuration")},
    }
    builder = None
    if replay:
        builder, report["replay_digests"] = _replay_builder(inputs)
    _run_medicai(args, work, cases, splits, report, dataset_builder=builder)
    _write_json(work / "fit.json", report)


def _study(args, cases: dict) -> None:
    args.work_dir.mkdir(parents=True, exist_ok=False)
    args.inputs.mkdir(parents=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "benchmarks.trainer_benchmark.nnunet.training.nnunet_backend_training",
        "--dataset-root",
        str(args.dataset_root),
        "--inputs",
        str(args.inputs),
        "--nightly-path",
        str(args.nightly_path),
    ]
    base = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONHASHSEED="0")
    subprocess.run(
        [*command, "prepare"], env=dict(base, KERAS_BACKEND="jax", JAX_PLATFORMS="cpu"), check=True
    )
    batch_manifest = _read_json(args.inputs / "digests.json")
    arms = {}
    output = args.output_dir / "backend_training.json"
    for name in _ARMS:
        print(f"Starting {name}", flush=True)
        with TemporaryDirectory(prefix=f"{name}-", dir=args.work_dir) as scratch:
            start = perf_counter()
            with (args.output_dir / f"{name}.log").open("w", encoding="utf-8") as log:
                process = subprocess.run(
                    [*command, "fit", "--arm", name, "--work-dir", scratch],
                    env=_environment(name, args.nightly_path, base),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            arm = {"returncode": process.returncode, "process_seconds": perf_counter() - start}
            if process.returncode == 0:
                arm["fit"] = _read_json(Path(scratch) / "fit.json")
                if _ARMS[name][2] and arm["fit"]["replay_digests"] != batch_manifest:
                    raise ValueError(f"Replay inputs changed for {name}.")
            arms[name] = arm
            _write_json(output, {"arms": arms})
    summary = _summarize(arms)["timings"]
    _write_json(output, {"arms": arms, "timings": summary, "replay_inputs": batch_manifest})
    if failures := [name for name, arm in arms.items() if arm["returncode"]]:
        raise RuntimeError(f"Training arms failed: {failures}. See {output} and per-arm logs.")


def main() -> None:
    """Prepare replay batches, fit one backend, or run the full comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "study"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--nightly-path", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--arm", choices=_ARMS)
    args = parser.parse_args()
    cases = _find_cases(args.dataset_root, 12)
    splits = _folds(list(cases))
    if args.stage == "prepare":
        _prepare(cases, splits, args.inputs)
    elif args.stage == "fit" and args.arm and args.work_dir:
        _fit(args.arm, cases, splits, args.inputs, args.work_dir, args.nightly_path)
    elif args.stage == "study" and args.work_dir and args.output_dir:
        _study(args, cases)
    else:
        parser.error(
            "Fit requires an arm and work directory; study requires work/output directories."
        )


if __name__ == "__main__":
    main()
