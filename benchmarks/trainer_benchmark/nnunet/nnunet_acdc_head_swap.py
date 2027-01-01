"""Compare ACDC initializations on one captured training stream."""

import argparse
import json
from collections.abc import Mapping
from importlib.metadata import version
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

INITIALIZERS = ("medicai", "upstream_heads", "keras_heads", "upstream")
HEAD_ONLY_INITIALIZERS = ("upstream_heads", "keras_heads")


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


def keras_head_initialization(native: Mapping[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    """Replace all segmentation heads with upstream-style Kaiming normal kernels."""
    import keras

    # Upstream plain U-Net uses untruncated Kaiming normal with a=0.01 and zero bias.
    initializer = keras.initializers.VarianceScaling(
        scale=2 / (1 + 0.01**2),
        mode="fan_in",
        distribution="untruncated_normal",
        seed=keras.random.SeedGenerator(seed),
    )
    heads = {}
    for key, array in sorted(native.items()):
        if not key.startswith("head."):
            continue
        if key.endswith(".kernel"):
            value = initializer(array.shape, dtype=array.dtype.name)
            heads[key] = keras.ops.convert_to_numpy(value)
        elif key.endswith(".bias"):
            heads[key] = np.zeros_like(array)
        else:
            raise ValueError(f"Unexpected segmentation-head parameter {key}.")
    return mix_initial_weights(native, {**native, **heads})


def group_digests(weights: Mapping[str, np.ndarray]) -> dict[str, str]:
    """Hash each parameter group so the four-arm swap can be verified independently."""
    return {
        group: weight_digest(
            weights[key] for key in sorted(weights) if key.startswith("head.") == is_head
        )
        for group, is_head in (("body", False), ("heads", True))
    }


def summarize_initializer_seed(arms: Mapping[str, dict]) -> dict:
    """Verify which weight groups changed and summarize matched held-out scores."""
    if set(arms) != set(INITIALIZERS):
        raise ValueError("The seed must contain all four initializer arms.")
    native = arms["medicai"]["initial_groups"]
    upstream = arms["upstream"]["initial_groups"]
    exact_heads = arms["upstream_heads"]["initial_groups"]
    keras_heads = arms["keras_heads"]["initial_groups"]
    if exact_heads != {"body": native["body"], "heads": upstream["heads"]}:
        raise ValueError("Imported heads must preserve the native body and match upstream.")
    if keras_heads["body"] != native["body"] or keras_heads["heads"] in {
        native["heads"],
        upstream["heads"],
    }:
        raise ValueError("The Keras candidate must change only the heads and draw fresh weights.")

    held_out = {
        name: {**arm["held_out"]["mean_by_class"], "mean_fg": arm["held_out"]["mean_fg"]}
        for name, arm in arms.items()
    }
    baseline = held_out["medicai"]
    return {
        "held_out": held_out,
        "delta_vs_medicai": {
            name: {key: scores[key] - baseline[key] for key in baseline}
            for name, scores in held_out.items()
            if name != "medicai"
        },
        "applied_updates": {
            name: arm["epochs"][-1]["optimizer_updates"] for name, arm in arms.items()
        },
    }


def capture_reference(args: argparse.Namespace) -> dict:
    """Archive upstream starts from its native architecture and initializer."""
    cases, folds = read_fixture(args.fixture)
    work = args.work / "upstream_initializer"
    plans = prepare_upstream_replay(args, work, cases, folds, {})
    historical = args.reference_digest is not None
    seeds = [SEED] if historical else args.seeds
    receipts = {}
    with patch.dict("os.environ", upstream_environment(work)):
        import torch
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

        dataset = json.loads((work / "raw" / DATASET / "dataset.json").read_text(encoding="utf-8"))
        plans["continue_training"] = False
        trainer = nnUNetTrainer(plans, CONFIGURATION, 0, dataset, device=torch.device("cpu"))
        for seed in seeds:
            torch.manual_seed(seed)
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
            if historical and digest != args.reference_digest:
                raise ValueError(f"The recreated upstream start did not match v5: {digest}.")
            receipt = {
                "seed": seed,
                "fixture_sha256": checksum(args.fixture),
                "initial_digest": digest,
                "groups": group_digests(arrays),
                "versions": {
                    name: version(name)
                    for name in ("torch", "nnunetv2", "dynamic-network-architectures")
                },
            }
            stem = "upstream_initial" if historical else f"upstream_initial_{seed}"
            np.savez(args.work / f"{stem}.npz", **arrays)
            write_json(args.work / f"{stem}.json", receipt)
            receipts[str(seed)] = receipt
            del model, params, arrays
    return receipts[str(SEED)] if historical else {"starts": receipts}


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


def load_weight_archive(path: Path, expected_digest: str) -> dict[str, np.ndarray]:
    """Load only numeric arrays and verify their semantic-key ordered digest."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if weight_digest(arrays[key] for key in sorted(arrays)) != expected_digest:
        raise ValueError(f"The source archive changed: {path.name}.")
    return arrays


def load_initialization(args: argparse.Namespace) -> dict[str, np.ndarray] | None:
    """Verify imported weights, or keep the freshly built MedicAI weights."""
    if args.initializer in ("medicai", "keras_heads"):
        return None
    if args.initializer in ("upstream", "upstream_heads"):
        stem = args.work / f"upstream_initial_{args.seed}"
        receipt = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        if (receipt["seed"], receipt["fixture_sha256"]) != (args.seed, checksum(args.fixture)):
            raise ValueError("The upstream start has the wrong seed or fixture.")
        return load_weight_archive(stem.with_suffix(".npz"), receipt["initial_digest"])

    filenames = {
        "v4": ("shared_initial.npz", "medicai_initial.json"),
        "v5": ("upstream_initial.npz", "upstream_initial.json"),
    }
    sources = {}
    for tag in {args.body, args.heads}:
        filename, receipt_filename = filenames[tag]
        receipt = json.loads((args.work / receipt_filename).read_text(encoding="utf-8"))
        sources[tag] = load_weight_archive(args.work / filename, receipt["initial_digest"])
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
    arm = f"{args.initializer}_{args.seed}" if args.initializer else f"{args.body}_{args.heads}"
    report.update(
        body=args.body,
        heads=args.heads,
        seed=args.seed if args.initializer else SEED,
        initializer=args.initializer,
        fixture_sha256=probe["fixture_sha256"],
        training_manifest_sha256=checksum(directory / "manifest.json"),
        validation_batch_hashes=[record["sha256"] for record in probe["batches"]],
        epochs=[],
        precision=keras.mixed_precision.global_policy().name,
        versions={"keras": version("keras"), "jax": version("jax")},
    )

    class Audit(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            params = parameter_map(self.model, reference=False)
            actual = weight_digest(keras.ops.convert_to_numpy(params[k][0]) for k in sorted(params))
            if actual != report["initial_digest"] or int(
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
            print(f"{arm} epoch {epoch + 1}: {fixed['classes']}", flush=True)

    with keras.device("gpu:0" if args.device == "cuda" else "cpu"):
        pipeline = nnUNetPipeline(args.work / "medicai")
        pipeline.set_configuration(CONFIGURATION)
        if args.initializer:
            keras.utils.set_random_seed(args.seed)
        pipeline.compile(jit_compile=args.device == "cuda")
        trainer = pipeline._compiled_trainer
        model = trainer.model
        if not model.loss["final"].from_logits:
            raise ValueError("The experiment requires the production multiclass logits loss.")
        params = parameter_map(model, reference=False)
        if args.initializer in HEAD_ONLY_INITIALIZERS or initial is None:
            native = {key: keras.ops.convert_to_numpy(var) for key, (var, _) in params.items()}
            if args.initializer == "upstream_heads":
                initial = mix_initial_weights(native, initial)
            elif args.initializer == "keras_heads":
                initial = keras_head_initialization(native, args.seed)
            else:
                initial = native
            del native
        if args.initializer != "medicai":
            if set(params) != set(initial):
                raise ValueError(
                    "The selected initialization doesn't describe the compiled network."
                )
            for key, (variable, _) in params.items():
                if args.initializer not in HEAD_ONLY_INITIALIZERS or key.startswith("head."):
                    variable.assign(initial[key])
        report.update(
            initial_digest=weight_digest(initial[key] for key in sorted(initial)),
            initial_groups=group_digests(initial),
        )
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
            args.work / f"predictions_{arm}",
        )


def main() -> None:
    """Run preparation or one matched arm in a fresh process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reference-start", "capture", "train"))
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-digest")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--initializer", choices=INITIALIZERS)
    parser.add_argument("--body", choices=("v4", "v5"))
    parser.add_argument("--heads", choices=("v4", "v5"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.steps) < 1:
        parser.error("Epoch and step counts must be positive.")
    if args.stage == "reference-start":
        if bool(args.reference_digest) == bool(args.seeds):
            parser.error("reference-start requires either --reference-digest or --seeds.")
        if args.seeds and (min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)):
            parser.error("--seeds must contain distinct nonnegative integers.")
    if args.stage == "train":
        if args.initializer:
            if args.seed is None or args.seed < 0 or args.body or args.heads:
                parser.error(
                    "Use --initializer and a nonnegative --seed without --body or --heads."
                )
        elif not args.body or not args.heads or args.seed is not None:
            parser.error("Use --body and --heads together, or --initializer and --seed.")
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
