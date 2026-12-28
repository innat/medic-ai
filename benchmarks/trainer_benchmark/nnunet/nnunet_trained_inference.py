"""Compare JAX inference policies on the same trained BraTS folds and exports."""

import argparse
from pathlib import Path
from unittest.mock import patch

import keras
import nibabel as nib
import numpy as np

from benchmarks.trainer_benchmark.nnunet.nnunet_batched_sliding_window import timed_windows
from benchmarks.trainer_benchmark.nnunet.nnunet_inference_stages import (
    resident_function,
    score_delta,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_paired_brats import (
    _CONFIG,
    _MODALITIES,
    _REGIONS,
    _find_cases,
    _read_json,
    _write_json,
)
from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor
from medicai.trainers.nnunet.planning.planners import patch_topology
from medicai.trainers.nnunet.preprocessing import hash_source_file

ARMS = ("direct", "bare_jit", "mirror", "rot90", "ensemble")


class BareJaxTilePredictor(FinalOutputPredictor):
    """Compile only the tile network and reuse that graph for each TTA view."""

    def __init__(self, model, *, tta, score_space):
        super().__init__(model, tta=tta, score_space=score_space, jit_compile=False)
        self.single_view = FinalOutputPredictor(model, score_space=score_space, jit_compile=False)
        self.forward = None

    def predict(self, x, verbose=0):
        import jax

        tile = jax.device_put(x)
        if self.forward is None:
            self.forward = resident_function(self.single_view, tile)
        scores = self.forward(tile)
        for view in self._views:
            scores = scores + view.inverse(self.forward(view.apply(tile)))
        return np.asarray(scores / (len(self._views) + 1))


def prepare(args):
    if args.train_steps < 1 or args.patch < 32 or args.patch % 32:
        raise ValueError("Use positive training steps and a cubic patch divisible by 32.")
    cases = _find_cases(args.dataset_root, 10)
    train_ids = list(cases)[:4]
    evaluation = {case: cases[case] for case in list(cases)[8:10]}
    manifest = DatasetManifest(
        task=TaskSpec(
            "region_based",
            list(_MODALITIES),
            {"background": 0, "core": 1, "edema": 2, "enhancing": 4},
            regions=_REGIONS,
            regions_class_order=[2, 1, 4],
        ),
        cases=[CaseRecord(case, **cases[case]) for case in train_ids],
        name="BraTSTrainedInference",
    )
    pipeline = nnUNetPipeline(args.work)
    manifest.to_json(pipeline.manifest_file)
    plan = pipeline.plan()
    pipeline.set_configuration(_CONFIG)
    network = plan.get_configuration(_CONFIG)
    network.patch_size = [args.patch] * 3
    network.pool_op_kernel_sizes, network.conv_kernel_sizes = patch_topology(
        network.patch_size, network.target_spacing
    )
    network.n_pooling = len(network.pool_op_kernel_sizes)
    plan.to_json(pipeline.plan_path)
    pipeline.preprocess(configurations=_CONFIG, num_workers=1)
    cv = CrossValidationConfig(n_folds=2)
    folds = []
    pipeline.compile(jit_compile=args.device == "cuda")
    with patch.multiple(
        pipeline_module,
        _DEFAULT_STEPS_PER_EPOCH=args.train_steps,
        _DEFAULT_VALIDATION_STEPS=1,
        _DEFAULT_NUM_THREADS=1,
    ):
        for fold in range(2):
            audit = pipeline.fit(fold=fold, cross_validation=cv, epochs=1, verbose=2)
            updates = int(
                keras.ops.convert_to_numpy(pipeline._compiled_trainer.model.optimizer.iterations)
            )
            if updates < 1 or not all(np.isfinite(audit[key][-1]) for key in ("loss", "val_loss")):
                raise RuntimeError(f"Fold {fold} did not produce valid trained weights.")
            (weights,) = pipeline.output_path.rglob(f"fold_{fold}/final_model.weights.h5")
            folds.append({"fold": fold, "updates": updates, "sha256": hash_source_file(weights)})
    report = {
        "training_pool": train_ids,
        "evaluation": evaluation,
        "folds": folds,
        "patch_size": network.patch_size,
        "batch_size": network.batch_size,
        "base_filters": network.base_filters,
    }
    _write_json(args.work / "fixture.json", report)
    return report


def dice(left, right):
    size = np.count_nonzero(left) + np.count_nonzero(right)
    return float(2 * np.count_nonzero(left & right) / size) if size else 1.0


def compare_exports(reference, candidate, label_path):
    """Report exact decoded changes and threshold-level region parity separately."""
    truth_image = nib.load(label_path)
    truth = np.asarray(truth_image.dataobj)
    masks, probabilities = [], []
    for folder in (reference, candidate):
        image = nib.load(folder / "mask.nii.gz")
        np.testing.assert_allclose(image.affine, truth_image.affine, rtol=0, atol=1e-5)
        if image.shape != truth.shape:
            raise ValueError("Export does not match the reference grid.")
        masks.append(np.asarray(image.dataobj))
        with np.load(folder / "probabilities.npz", allow_pickle=False) as archive:
            np.testing.assert_equal(archive["channel_names"], list(_REGIONS))
            value = archive["probabilities"]
            if value.shape != (*truth.shape, len(_REGIONS)) or not np.isfinite(value).all():
                raise ValueError("Invalid source-space probability export.")
            probabilities.append(value)
    deltas = np.abs(probabilities[0] - probabilities[1])
    regions = {}
    for index, (name, labels) in enumerate(_REGIONS.items()):
        left, right = (value[..., index] > 0.5 for value in probabilities)
        expected = np.isin(truth, labels)
        regions[name] = {
            "changed_voxels": int(np.count_nonzero(left != right)),
            "mask_agreement_dice": dice(left, right),
            "reference_dice": dice(left, expected),
            "candidate_dice": dice(right, expected),
        }
    return {
        "max_probability_error": float(deltas.max()),
        "mean_probability_error": float(deltas.mean()),
        "changed_exported_labels": int(np.count_nonzero(masks[0] != masks[1])),
        "source_voxels": int(truth.size),
        "regions": regions,
        "within_probe_tolerance": bool(
            deltas.max() <= 0.005
            and all(
                r["mask_agreement_dice"] >= 0.999
                and abs(r["candidate_dice"] - r["reference_dice"]) <= 0.001
                for r in regions.values()
            )
        ),
    }


def run_prediction(args, pipeline, mode, paths, folder, folds, tta, *, repeats=0):
    """Use production preprocessing, windows, aggregation and export; swap only the tile call."""
    import jax

    predict_volume = pipeline_module.predict_volume
    export_prediction = pipeline_module.export_prediction
    stats = jax.devices()[0].memory_stats if args.device == "cuda" else None
    timings, per_fold = [], []

    def predict(model, image, network, **kwargs):
        tta_policy = kwargs["tta"]
        score_space = kwargs.get("score_space", "auto")
        if mode == "bare_jit":
            adapter = BareJaxTilePredictor(model, tta=tta_policy, score_space=score_space)
        else:
            adapter = FinalOutputPredictor(
                model, tta=tta_policy, score_space=score_space, jit_compile=(mode == "keras")
            )

        def call():
            return predict_volume(adapter, image, network, **kwargs)

        if repeats:
            output, timing = timed_windows(call, repeats, args.device, stats)
            timings.append(timing)
        else:
            output = call()
        if len(folds) > 1:
            per_fold.append(output.values.copy())
        return output

    def export(volume, prediction, *params, **kwargs):
        if per_fold:
            # Verify pipeline aggregation independently before restoring the grid.
            expected = np.mean(per_fold, axis=0, dtype=np.float32)
            np.testing.assert_allclose(prediction.values, expected, rtol=0, atol=1e-6)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "stitched_logits.npy", prediction.values, allow_pickle=False)
        return export_prediction(volume, prediction, *params, **kwargs)

    with patch.multiple(pipeline_module, predict_volume=predict, export_prediction=export):
        pipeline.predict(
            paths,
            folder / "mask.nii.gz",
            folds=folds,
            checkpoint="final",
            probabilities_path=folder / "probabilities.npz",
            tta=tta,
        )
    return timings


def run_arm(args):
    fixture = _read_json(args.work / "fixture.json")
    pipeline = nnUNetPipeline(args.work)
    pipeline.set_configuration(_CONFIG)
    for fold in fixture["folds"]:
        (weights,) = pipeline.output_path.rglob(f"fold_{fold['fold']}/final_model.weights.h5")
        if hash_source_file(weights) != fold["sha256"]:
            raise RuntimeError(f"Checkpoint changed: {weights}.")
    policies = {
        "direct": ((), (0,)),
        "bare_jit": ((), (0,)),
        "mirror": (("mirror",), (0,)),
        "rot90": (("rot90",), (0,)),
        "ensemble": (("mirror",), (0, 1)),
    }
    tta, folds = policies[args.arm]
    reports = {}
    for index, (case, inputs) in enumerate(fixture["evaluation"].items()):
        if index and args.arm not in {"direct", "bare_jit"}:
            break
        root = args.work / "predictions" / case
        reports[case] = result = {}

        def run_mode(mode, folder_name, timed=False):
            folder = root / folder_name
            runs = run_prediction(
                args,
                pipeline,
                mode,
                inputs["image"],
                folder,
                folds,
                tta,
                repeats=args.repeats if timed else 0,
            )
            if runs:
                result["windows"] = runs[0]
            return folder

        if args.arm == "direct":
            run_mode("direct", "direct", timed=(index == 0))
            continue
        if args.arm == "bare_jit":
            candidate = run_mode("bare_jit", "bare_jit", timed=(index == 0))
            reference = run_mode("direct", "direct_replay")
            if (prior := root / "direct").is_dir():
                result["direct_cross_process"] = compare_exports(prior, reference, inputs["label"])
        else:
            reference = run_mode("direct", f"{args.arm}_direct")
            candidate = run_mode("bare_jit", f"{args.arm}_bare_jit")

        result["comparison"] = compare_exports(reference, candidate, inputs["label"])
        result["stitched_logits"] = score_delta(
            np.load(reference / "stitched_logits.npy", mmap_mode="r"),
            np.load(candidate / "stitched_logits.npy", mmap_mode="r"),
        )
        if args.arm == "mirror":
            production = run_mode("keras", "mirror_keras")
            result["vs_current_default"] = compare_exports(production, candidate, inputs["label"])

    return {"tta": tta, "folds": folds, "checkpoint_ids": fixture["folds"], "cases": reports}


def main():
    import jax

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("prepare", *ARMS))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--train-steps", type=int, default=24)
    parser.add_argument("--patch", type=int, default=128)
    args = parser.parse_args()
    if args.repeats < 1 or (args.arm == "prepare" and args.dataset_root is None):
        parser.error("Use positive repeats and provide a dataset root when preparing the fixture.")
    expected = "gpu" if args.device == "cuda" else "cpu"
    if keras.config.backend() != "jax" or jax.default_backend() != expected:
        raise ValueError(f"The probe requires JAX with an active {expected} device.")
    args.work.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(27)
    keras.mixed_precision.set_global_policy("mixed_float16" if expected == "gpu" else "float32")
    result = prepare(args) if args.arm == "prepare" else run_arm(args)
    _write_json(args.output, {"arm": args.arm, **result})


if __name__ == "__main__":
    main()
