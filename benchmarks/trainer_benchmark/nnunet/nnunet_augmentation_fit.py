"""Smoke-test two matched BraTS training recipes with separate checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax
import keras
import numpy as np

from benchmarks.trainer_benchmark.nnunet.nnunet_augmentation_profile import (
    _CONFIGURATION,
    _SEED,
    _matched_augmentor,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_cascade import _FoldAudit, _verify_export
from benchmarks.trainer_benchmark.nnunet.nnunet_fit_batches import BatchTrace, replay_dataset
from benchmarks.trainer_benchmark.nnunet.recipes import SpatialOnlyPipeline
from medicai.trainers.nnunet import (
    CrossValidationConfig,
    DatasetManifest,
    PerFoldFactory,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.utils.config import DatasetFingerprint


def _weight_digest(model: keras.Model) -> str:
    digest = hashlib.sha256()
    for weight in model.get_weights():
        digest.update(weight.tobytes())
    return digest.hexdigest()


class _FitAudit(_FoldAudit):
    def __init__(self, metrics: dict, trace: BatchTrace | None = None) -> None:
        super().__init__(metrics)
        self.trace = trace

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        self.metrics["initial_weights_sha256"] = _weight_digest(self.model)
        self.metrics["train_batch_intervals_seconds"] = []
        if self.trace is not None:
            self._train_function = self.model.train_function
            self.model.train_function = self.trace.wrap(self._train_function, "train")
        self._last_train_batch_end = perf_counter()

    def on_train_batch_end(self, batch, logs=None):
        super().on_train_batch_end(batch, logs)
        finished = perf_counter()
        self.metrics["train_batch_intervals_seconds"].append(finished - self._last_train_batch_end)
        self._last_train_batch_end = finished

    def on_train_end(self, logs=None):
        if self.trace is not None:
            self.model.train_function = self._train_function
        self.metrics["optimizer_updates"] = int(
            keras.ops.convert_to_numpy(self.model.optimizer.iterations)
        )

    def on_test_begin(self, logs=None):
        if self.trace is not None:
            self._test_function = self.model.test_function
            self.model.test_function = self.trace.wrap(self._test_function, "validation")

    def on_test_end(self, logs=None):
        if self.trace is not None:
            self.model.test_function = self._test_function


def _run(
    work_dir: Path,
    output_dir: Path,
    enabled: bool,
    train_batches: int,
    validation_batches: int,
    *,
    capture_batches: Path | None = None,
    replay_batches: Path | None = None,
    pipeline_recipe: bool = False,
) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Use a fresh checkpoint directory: {output_dir}.")
    device = jax.devices()[0]
    keras.utils.set_random_seed(_SEED)
    keras.mixed_precision.set_global_policy(
        "mixed_float16" if device.platform == "gpu" else "float32"
    )
    pipeline_class = nnUNetPipeline if enabled else SpatialOnlyPipeline
    pipeline = pipeline_class(work_dir, output_path=output_dir)
    pipeline.set_configuration(_CONFIGURATION)
    fingerprint = DatasetFingerprint.from_json(pipeline.fingerprint_path)
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    ids = [case.id for case in manifest.cases]
    if len(ids) < 2:
        raise ValueError("The smoke run needs at least one training case and one holdout.")
    cv = CrossValidationConfig(
        splits=[
            {"train": [case for case in ids if case != holdout], "val": [holdout]}
            for holdout in ids
        ]
    )

    audit = {"training_batches": 0, "validation_batches": 0}
    trace = (
        BatchTrace(capture_batches)
        if capture_batches is not None or replay_batches is not None
        else None
    )
    overrides: dict = {}
    if not pipeline_recipe:
        overrides["AugmentationPipeline"] = _matched_augmentor(enabled)
    if replay_batches is not None:

        def load_recorded(patch_dataset, *, num_threads, num_epochs=1, **_kwargs):
            if num_epochs != 1:
                raise ValueError("This replay expects one epoch.")
            split = "train" if patch_dataset.augment else "validation"
            return replay_dataset(replay_batches, split, len(patch_dataset), num_threads)

        overrides["build_pygrain_dataset"] = load_recorded

    pipeline.compile(jit_compile=device.platform == "gpu")
    start = perf_counter()
    with patch.multiple(
        pipeline_module,
        _DEFAULT_STEPS_PER_EPOCH=train_batches,
        _DEFAULT_VALIDATION_STEPS=validation_batches,
        _DEFAULT_NUM_THREADS=1,
        **overrides,
    ):
        history = pipeline.fit(
            cross_validation=cv,
            epochs=1,
            verbose=2,
            callbacks=[PerFoldFactory(lambda: _FitAudit(audit, trace))],
        )
    fit_seconds = perf_counter() - start
    if (
        audit["initial_optimizer_iteration"] != 0
        or not 0 < audit["optimizer_updates"] <= train_batches
    ):
        raise RuntimeError(f"Expected a fresh optimizer and at least one update: {audit}.")
    if (audit["training_batches"], audit["validation_batches"]) != (
        train_batches,
        validation_batches,
    ):
        raise RuntimeError(f"The fit did not consume its planned batches: {audit}.")
    if trace is not None:
        if (len(trace.digests["train"]), len(trace.digests["validation"])) != (
            train_batches,
            validation_batches,
        ):
            raise RuntimeError("The trace does not match the train and validation step counts.")
        audit["consumed_batch_digests"] = trace.digests
    losses = {key: float(history[key][-1]) for key in ("loss", "val_loss")}
    if not np.isfinite(list(losses.values())).all():
        raise RuntimeError(f"Non-finite training or validation loss: {losses}.")
    allocator = device.memory_stats() if device.platform == "gpu" else None

    paths = list(output_dir.rglob("training_run.json"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected a single fold's training metadata, found {paths}.")
    provenance = json.loads(paths[0].read_text(encoding="utf-8"))
    metadata = provenance["run_metadata"]
    recipe = metadata.get("intensity_augmentation")
    if bool(recipe and recipe["stages"]) != enabled:
        raise RuntimeError(f"The recorded recipe does not match the requested trial: {recipe}.")

    # Check that loading the final weights also reproduces the trained model outputs.
    reopened = nnUNetPipeline(work_dir, output_path=output_dir)
    reopened.set_configuration(_CONFIGURATION)
    images, _ = next(iter(reopened.dataset(split="validation", cross_validation=cv, num_threads=1)))
    before = pipeline._compiled_trainer.model(images[:1], training=False)["final"]
    restored_model = reopened.load_model(checkpoint="final")
    restored = restored_model(images[:1], training=False)["final"]
    before, restored = (np.asarray(value) for value in (before, restored))
    np.testing.assert_allclose(restored, before, atol=1e-5, rtol=1e-5)
    reload_error = float(np.max(np.abs(before - restored)))
    final_weights = _weight_digest(restored_model)
    del restored_model

    holdout = next(
        case for case in manifest.cases if case.id == metadata["fold_validation_cases"][0]
    )
    start = perf_counter()
    scores = output_dir / "heldout_probabilities.npz"
    segmentation = reopened.predict(
        holdout.image,
        output_dir / "heldout_prediction.nii.gz",
        checkpoint="final",
        probabilities_path=scores,
        tta=[],
    )
    export = _verify_export(Path(holdout.image[0]), segmentation, scores)
    warm_intervals = audit["train_batch_intervals_seconds"][1:]
    return {
        "recipe": "intensity" if enabled else "spatial",
        "pipeline_recipe": pipeline_recipe,
        "image_resampling": provenance.get("image_resampling", "linear"),
        "device": device.device_kind,
        "backend": keras.config.backend(),
        "jax_version": jax.__version__,
        "keras_version": keras.__version__,
        "precision": keras.mixed_precision.global_policy().name,
        "network_config": provenance["network_config"],
        "compile_config": provenance["compile_config"],
        "train_cases": metadata["fold_train_cases"],
        "validation_cases": metadata["fold_validation_cases"],
        "mask_modalities": fingerprint.use_mask_for_norm,
        "augmentation": recipe,
        "fit_seconds": fit_seconds,
        "median_warm_train_batch_seconds": median(warm_intervals) if warm_intervals else None,
        "peak_gpu_allocator_bytes": (allocator or {}).get("peak_bytes_in_use"),
        "checkpoint_reload_max_abs_error": reload_error,
        "final_weights_sha256": final_weights,
        "prediction_seconds": perf_counter() - start,
        "export": export,
        **losses,
        **audit,
    }


def main() -> None:
    """Run a bounded fit, load its final checkpoint, and export a held-out case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--recipe", choices=("spatial", "intensity"), required=True)
    parser.add_argument(
        "--pipeline-recipe",
        action="store_true",
        help="Use the pipeline augmentation directly, without the timing probe's transform overrides.",
    )
    parser.add_argument("--train-batches", type=int, default=8)
    parser.add_argument("--validation-batches", type=int, default=2)
    input_audit = parser.add_mutually_exclusive_group()
    input_audit.add_argument("--capture-batches", type=Path, help="Write actual JAX step batches.")
    input_audit.add_argument("--replay-batches", type=Path, help="Fit on a saved capture in order.")
    args = parser.parse_args()
    if keras.config.backend() != "jax" or min(args.train_batches, args.validation_batches) < 1:
        parser.error("This smoke run requires KERAS_BACKEND=jax and positive batch counts.")
    report = _run(
        args.work_dir,
        args.output_dir,
        args.recipe == "intensity",
        args.train_batches,
        args.validation_batches,
        capture_batches=args.capture_batches,
        replay_batches=args.replay_batches,
        pipeline_recipe=args.pipeline_recipe,
    )
    encoded = json.dumps(report, indent=2, allow_nan=False)
    args.report.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
