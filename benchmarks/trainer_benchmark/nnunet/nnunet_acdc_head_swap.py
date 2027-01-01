"""Isolate segmentation-head initialization on one captured ACDC training stream."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .nnunet_acdc_epoch_probe import load_probe, score_fixed_patches
from .nnunet_acdc_frozen_fit import (
    evaluate_medicai,
    medicai_streams,
    prepare_upstream_replay,
    read_batch,
    upstream_environment,
    weight_digest,
)
from .nnunet_acdc_full_network_replay import parameter_map, reference_array
from .nnunet_acdc_long_fold import CONFIGURATION, read_fixture, verify_epoch_updates
from .nnunet_acdc_stream_crossover import capture_stream
from .nnunet_paired_acdc import DATASET, SEED, checksum, write_json


def mix_initial_weights(
    body: Mapping[str, np.ndarray], heads: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Keep the encoder and decoder from body and every segmentation head from heads."""
    if set(body) != set(heads):
        raise ValueError("The weight archives must describe the same network.")
    mixed = {}
    for key in sorted(body):
        left, right = body[key], heads[key]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f"Initial tensor contracts differ for {key}.")
        mixed[key] = right if key.startswith("head.") else left
    if not any(key.startswith("head.") for key in mixed) or all(
        key.startswith("head.") for key in mixed
    ):
        raise ValueError("Both body and segmentation-head parameters are required.")
    return mixed


def group_digests(weights: Mapping[str, np.ndarray]) -> dict[str, str]:
    """Hash each parameter group so the four-arm swap can be verified independently."""
    return {
        group: weight_digest(
            weights[key] for key in sorted(weights) if key.startswith("head.") == is_head
        )
        for group, is_head in (("body", False), ("heads", True))
    }


def capture_reference(args: argparse.Namespace) -> dict:
    """Recreate the original untrained upstream model and verify the v5 digest."""
    cases, folds = read_fixture(args.fixture)
    work = args.work / "upstream_initializer"
    plans = prepare_upstream_replay(args, work, cases, folds, {})
    with patch.dict("os.environ", upstream_environment(work)):
        import torch
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

        dataset = json.loads((work / "raw" / DATASET / "dataset.json").read_text(encoding="utf-8"))
        plans["continue_training"] = False
        trainer = nnUNetTrainer(plans, CONFIGURATION, 0, dataset, device=torch.device("cpu"))
        torch.manual_seed(SEED)
        model = trainer.build_network_architecture(
            trainer.plans_manager,
            trainer.configuration_manager,
            len(dataset["channel_names"]),
            trainer.label_manager.num_segmentation_heads,
            enable_deep_supervision=True,
        )
        params = parameter_map(model, reference=True)
        arrays = {name: reference_array(var, axes) for name, (var, axes) in params.items()}
        digest = weight_digest(arrays[name] for name in sorted(arrays))
        if digest != args.reference_digest:
            raise ValueError(f"The recreated upstream start did not match v5: {digest}.")
        np.savez(args.work / "upstream_initial.npz", **arrays)
    receipt = {"initial_digest": digest, "groups": group_digests(arrays)}
    write_json(args.work / "upstream_initial.json", receipt)
    return receipt


def capture_training(args: argparse.Namespace) -> dict:
    """Archive the native MedicAI batches in order, with no repetition across epochs."""
    import keras

    cases, folds = read_fixture(args.fixture)
    probe = json.loads((args.work / "probe.json").read_text(encoding="utf-8"))
    if probe["fixture_sha256"] != checksum(args.fixture):
        raise ValueError("Training and frozen validation must use the same staged cohort.")
    keras.utils.set_random_seed(SEED)
    network, files, splits, create, _ = medicai_streams(
        args, cases, folds, validation_batches=1, num_threads=2, dataset_name="ACDCLongFold"
    )
    train_ids = set(folds[0]["train"])
    paths = [path for path in files if path.stem in train_ids]
    if {path.stem for path in paths} != train_ids or set(splits[0]["train"]) != train_ids:
        raise ValueError("The native capture must use the exact training split.")
    if network != probe["network"]:
        raise ValueError("The native plan differs from the validation probe.")
    directory = args.work / "training"
    stream = create(paths, augment=True, num_epochs=args.epochs)

    def ordered_batches():
        for index, batch in enumerate(stream, start=1):
            if index % args.steps == 0:
                print(
                    f"Captured inputs through batch {index}/{args.epochs * args.steps}", flush=True
                )
            yield [], batch

    batches, contract = capture_stream(
        ordered_batches(),
        directory,
        count=args.epochs * args.steps,
        allowed_cases=train_ids,
        contract=probe["tensor_contract"],
    )
    result = {
        "fixture_sha256": probe["fixture_sha256"],
        "network": network,
        "tensor_contract": contract,
        "steps": args.steps,
        "epochs": args.epochs,
        "batches": batches,
        "capture_bytes": sum(row["bytes"] for row in batches),
    }
    write_json(directory / "manifest.json", result)
    return result


def load_initialization(args: argparse.Namespace) -> dict[str, np.ndarray]:
    """Verify both source archives before composing a matched arm."""
    filenames = {
        "v4": ("shared_initial.npz", "medicai_initial.json"),
        "v5": ("upstream_initial.npz", "upstream_initial.json"),
    }
    sources = {}
    for tag in {args.body, args.heads}:
        filename, receipt_filename = filenames[tag]
        receipt = json.loads((args.work / receipt_filename).read_text(encoding="utf-8"))
        with np.load(args.work / filename, allow_pickle=False) as archive:
            arrays = dict(archive)
        digest = weight_digest(arrays[key] for key in sorted(arrays))
        if digest != receipt["initial_digest"]:
            raise ValueError(f"The source archive changed for {tag}.")
        sources[tag] = arrays
    return mix_initial_weights(sources[args.body], sources[args.heads])


def train(args: argparse.Namespace, report: dict) -> None:
    """Fit one arm with the production Keras objective and the shared ordered batches."""
    import grain.python as pygrain
    import keras

    from medicai.trainers.nnunet import nnUNetPipeline

    if keras.config.backend() != "jax":
        raise ValueError("Run this matched comparison with the JAX backend.")
    keras.mixed_precision.set_global_policy("mixed_float16" if args.device == "cuda" else "float32")
    keras.utils.set_random_seed(SEED)
    cases, folds = read_fixture(args.fixture)
    directory = args.work / "training"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    probe, validation = load_probe(args.work, manifest["network"])
    if not checksum(args.fixture) == manifest["fixture_sha256"] == probe["fixture_sha256"]:
        raise ValueError("The training, validation, and source fixtures must match.")
    records = manifest["batches"]
    if (manifest["epochs"], manifest["steps"], len(records)) != (
        args.epochs,
        args.steps,
        args.epochs * args.steps,
    ):
        raise ValueError("The archive does not cover the requested training budget.")
    stream = (
        pygrain.MapDataset.range(len(records))
        .map(lambda i: read_batch(directory, records[i]))
        .to_iter_dataset(read_options=pygrain.ReadOptions(num_threads=2, prefetch_buffer_size=2))
    )

    initial = load_initialization(args)
    initial_digest = weight_digest(initial[key] for key in sorted(initial))
    report.update(
        body=args.body,
        heads=args.heads,
        initial_digest=initial_digest,
        initial_groups=group_digests(initial),
        training_manifest_sha256=checksum(directory / "manifest.json"),
        validation_batch_hashes=[record["sha256"] for record in probe["batches"]],
        epochs=[],
        precision=keras.mixed_precision.global_policy().name,
    )

    class Audit(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            params = parameter_map(self.model, reference=False)
            actual = weight_digest(keras.ops.convert_to_numpy(params[k][0]) for k in sorted(params))
            if actual != initial_digest or int(
                keras.ops.convert_to_numpy(self.model.optimizer.iterations)
            ):
                raise ValueError(
                    "The training arm did not start from the expected weights and fresh optimizer."
                )

        def on_epoch_begin(self, epoch, logs=None):
            self.last_batch = -1

        def on_train_batch_end(self, batch, logs=None):
            self.last_batch = batch

        def on_epoch_end(self, epoch, logs=None):
            if self.last_batch + 1 != args.steps:
                raise RuntimeError("The frozen training stream did not supply a full epoch.")
            fixed = score_fixed_patches(
                lambda x: self.model.predict_on_batch(x)["final"], validation
            )
            loss = float(logs["loss"])
            if not np.isfinite(loss):
                raise RuntimeError("The training loss became nonfinite.")
            report["epochs"].append(
                {
                    "epoch": epoch,
                    "loss": loss,
                    "attempted_updates": (epoch + 1) * args.steps,
                    "optimizer_updates": int(
                        keras.ops.convert_to_numpy(self.model.optimizer.iterations)
                    ),
                    "learning_rate": float(
                        keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)
                    ),
                    "fixed_validation": fixed,
                }
            )
            write_json(args.output, report)
            print(f"{args.body}/{args.heads} epoch {epoch + 1}: {fixed['classes']}", flush=True)

    with keras.device("gpu:0" if args.device == "cuda" else "cpu"):
        pipeline = nnUNetPipeline(args.work / "medicai")
        pipeline.set_configuration(CONFIGURATION)
        pipeline.compile(jit_compile=args.device == "cuda")
        trainer = pipeline._compiled_trainer
        model = trainer.model
        if not model.loss["final"].from_logits:
            raise ValueError("The experiment requires the production multiclass logits loss.")
        params = parameter_map(model, reference=False)
        if set(params) != set(initial):
            raise ValueError("The selected initialization doesn't describe the compiled network.")
        for key, (variable, _) in params.items():
            variable.assign(initial[key])
        del initial
        rate = keras.callbacks.LearningRateScheduler(
            lambda epoch, _: trainer.cfg.lr * (1 - epoch / args.epochs) ** trainer.cfg.poly_exp
        )
        model.fit(
            stream,
            epochs=args.epochs,
            steps_per_epoch=args.steps,
            shuffle=False,
            callbacks=[rate, Audit()],
            verbose=2,
        )
        verify_epoch_updates(report["epochs"], args.epochs, args.steps, allow_skipped=True)
        report["held_out"] = evaluate_medicai(
            pipeline,
            model,
            cases,
            folds[0]["val"],
            args.work / f"predictions_{args.body}_{args.heads}",
        )


def main() -> None:
    """Run preparation or one matched arm in a fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reference-start", "capture", "train"))
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-digest")
    parser.add_argument("--body", choices=("v4", "v5"))
    parser.add_argument("--heads", choices=("v4", "v5"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.steps) < 1:
        parser.error("Epoch and step counts must be positive.")
    if args.stage == "reference-start" and not args.reference_digest:
        parser.error("reference-start requires the recorded v5 digest.")
    if args.stage == "train" and (not args.body or not args.heads):
        parser.error("train requires --body and --heads.")
    report = {}
    try:
        if args.stage == "reference-start":
            report.update(capture_reference(args))
        elif args.stage == "capture":
            report.update(capture_training(args))
        else:
            train(args, report)
        report["complete"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(args.output, report)


if __name__ == "__main__":
    main()
