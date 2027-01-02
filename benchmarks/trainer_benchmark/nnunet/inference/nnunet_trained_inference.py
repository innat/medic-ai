"""Compare inference policies on the same trained BraTS folds and exports."""

import argparse
from collections import defaultdict
from functools import wraps
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import keras
import nibabel as nib
import numpy as np

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_batched_sliding_window import (
    timed_windows,
)
from benchmarks.trainer_benchmark.nnunet.inference.nnunet_keras_stitching import (
    KerasMirrorPairPredictor,
    KerasTileTrace,
    KerasVolumeStitcher,
    prepare_windows,
    replay_cpu,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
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
from medicai.trainers.nnunet.inference import predictor as predictor_module
from medicai.trainers.nnunet.inference.predictor import FinalOutputPredictor, VolumePrediction
from medicai.trainers.nnunet.inference.tta import TTAConfig
from medicai.trainers.nnunet.metadata.fingerprint import DatasetFingerprint
from medicai.trainers.nnunet.planning.planners import patch_topology
from medicai.trainers.nnunet.preprocessing import hash_source_file
from medicai.trainers.nnunet.utils.config import nnUNetPlan

KERAS_ARMS = {
    "keras_batch": ("keras", (), "keras_batch"),
    "keras_predict": ("keras_predict", (), "keras_batch"),
    "keras_grouped": ("keras_grouped", (), "keras_batch"),
    "keras_batch_mirror": ("keras", ("mirror",), "keras_batch_mirror"),
    "keras_grouped_mirror": ("keras_grouped", ("mirror",), "keras_batch_mirror"),
    "keras_stitch": ("keras_stitch", (), "keras_batch"),
    "keras_stitch_mirror": ("keras_stitch", ("mirror",), "keras_batch_mirror"),
    "keras_mirror_pairs": ("keras_mirror_pairs", ("mirror",), "keras_batch_mirror"),
}
LOOP_ARMS = {"tile_loop": (), "tile_loop_mirror": ("mirror",)}
STAGING_ARMS = {
    "tiles_host": ("host", ()),
    "tiles_resident": ("resident", ()),
    "tiles_host_mirror": ("host", ("mirror",)),
    "tiles_resident_mirror": ("resident", ("mirror",)),
    "tiles_paired_mirror": ("paired", ("mirror",)),
}
READBACK_ARMS = {
    f"readback_{placement}{suffix}": (placement, tta)
    for placement in ("host", "resident")
    for suffix, tta in (("", ()), ("_mirror", ("mirror",)))
}
TILES_PER_CHUNK = 4


def prepare(args):
    if args.train_steps < 1 or args.patch < 32 or args.patch % 32:
        raise ValueError("Use positive training steps and a cubic patch divisible by 32.")
    cases = _find_cases(args.dataset_root, 10)
    train_ids = list(cases)[:4]
    evaluation = {case: cases[case] for case in list(cases)[8:10]}
    manifest = DatasetManifest(
        task=TaskSpec(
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


def predict_patch_chunks(padded, info, model, sw_batch_size, *, keras_predict):
    """Use bounded Keras predict calls without increasing the model batch size."""
    if sw_batch_size != 1 or info["batch_size"] != 1:
        raise ValueError("The Keras chunk probe expects one volumetric tile per model batch.")
    windows = info["slices"]
    for start in range(0, len(windows), TILES_PER_CHUNK):
        group = windows[start : start + TILES_PER_CHUNK]
        batches = (
            (np.ascontiguousarray(padded[(slice(None), *window, slice(None))]),) for window in group
        )
        scores = keras_predict(model, batches, verbose=0, steps=len(group))
        if scores.shape[0] != len(group) or scores.shape[1:-1] != tuple(info["roi_size"]):
            raise ValueError("Keras chunk output does not match the requested windows.")
        for index, window in enumerate(group):
            yield scores[index : index + 1], [window], info["importance_map"]


def profile_window_pass(adapter, mode, invoke):
    """Time blocking Keras calls and separate lazy tile production from host blending."""
    times = defaultdict(float)
    calls = 0

    def timed(fn, field):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            times[field] += perf_counter() - start
            return result

        return wrapped

    def dispatch(run, *args, **kwargs):
        nonlocal calls
        calls += 1
        return timed(run, "keras_call_s")(*args, **kwargs)

    def predict_patches(padded, info, model, sw_batch_size):
        if mode == "keras":
            return original_predict_patches(padded, info, model, sw_batch_size)
        if mode == "keras_grouped" and not adapter.built:
            # Keras symbolic build can otherwise see the extra execution-step axis.
            start = perf_counter()
            tile = np.ascontiguousarray(padded[(slice(None), *info["slices"][0], slice(None))])
            keras.ops.convert_to_numpy(adapter(tile))
            times["initialize_s"] = perf_counter() - start
        return predict_patch_chunks(
            padded,
            info,
            model,
            sw_batch_size,
            keras_predict=lambda *a, **kw: dispatch(keras.Model.predict, *a, **kw),
        )

    original_predict_patches = predictor_module.predict_patches

    def trace_generator(*args, **kwargs):
        batches = iter(predict_patches(*args, **kwargs))
        while True:
            start = perf_counter()
            batch = next(batches, None)
            times["patch_iterator_s"] += perf_counter() - start
            if batch is None:
                return
            yield batch

    on_batch = adapter.predict_on_batch
    with (
        patch.object(adapter, "predict_on_batch", lambda *a, **kw: dispatch(on_batch, *a, **kw)),
        patch.multiple(
            predictor_module,
            extract_patches=timed(predictor_module.extract_patches, "padding_metadata_s"),
            predict_patches=trace_generator,
            merge_patches=timed(predictor_module.merge_patches, "merge_inclusive_s"),
        ),
    ):
        output = invoke()
    return output, {
        "predict_api_calls": calls,
        "initialize_s": times["initialize_s"],
        "padding_metadata_s": times["padding_metadata_s"],
        "keras_call_s": times["keras_call_s"],
        "patch_iterator_outside_keras_s": (
            times["patch_iterator_s"] - times["keras_call_s"] - times["initialize_s"]
        ),
        "stitching_s": times["merge_inclusive_s"] - times["patch_iterator_s"],
    }


def profile_stitch_replay(args, info, num_classes):
    """Compare blends on identical synthetic FP32 tile scores with no network calls."""
    shape = (len(info["slices"]), *info["roi_size"], num_classes)
    tiles = np.random.default_rng(27).standard_normal(shape, dtype=np.float32)
    stitcher = KerasVolumeStitcher(info, num_classes)
    cpu_scores, cpu = timed_windows(lambda: replay_cpu(tiles, info), args.repeats, args.device)
    keras_scores, device = timed_windows(
        lambda: stitcher.predict_on_batch(tiles[None]), args.repeats, args.device
    )
    error = np.abs(cpu_scores - keras_scores)
    return {
        "scores": "seeded FP32, same window grid as the held-out case",
        "tile_shape": shape,
        "cpu_blend": cpu,
        "keras_blend_including_upload_and_readback": device,
        "max_score_error": float(error.max()),
        "within_probe_tolerance": bool(np.allclose(cpu_scores, keras_scores, atol=1e-6, rtol=1e-6)),
    }


def run_prediction(args, pipeline, mode, paths, folder, tta, *, repeats=0, stages=None):
    """Use production preprocessing and export around alternate window passes."""
    predict_volume = pipeline_module.predict_volume
    export_prediction = pipeline_module.export_prediction
    timings = []

    def predict(model, image, network, **kwargs):
        tta_policy = kwargs["tta"]
        score_space = kwargs.get("score_space", "auto")
        if mode == "keras_mirror_pairs":
            adapter = KerasMirrorPairPredictor(
                model, n_classes=network.n_classes, tta=tta_policy, score_space=score_space
            )
        else:
            adapter = FinalOutputPredictor(
                model, tta=tta_policy, score_space=score_space, jit_compile=True
            )
        if mode == "keras_grouped":
            adapter.compile(optimizer=None, jit_compile=True, steps_per_execution=2)

        if mode == "keras_stitch":
            if kwargs.get("window_policy", "nnunet") != "nnunet":
                raise ValueError("Keras stitching is only profiled on the nnU-Net grid.")
            stitcher = None

            def call():
                nonlocal stitcher
                started = perf_counter()
                # Count host padding/grid preparation as in the production pass.
                padded, info = prepare_windows(
                    image,
                    tuple(network.patch_size),
                    overlap=kwargs["overlap"],
                    mode=kwargs["mode"],
                    padding_mode=kwargs["padding_mode"],
                    cval=kwargs["cval"],
                )
                if stitcher is None:
                    stitcher = KerasVolumeStitcher(info, network.n_classes, adapter)
                if stages is not None:
                    stages.setdefault("windows", []).append(
                        {
                            "setup_s": perf_counter() - started,
                            "tile_count": len(info["slices"]),
                            "tta_view_count": len(tta_policy.views),
                            "host_prediction_calls": 1,
                            "accumulation_dtype": "float32",
                        }
                    )
                return stitcher.predict_on_batch(padded)

            if repeats:
                scores, timing = timed_windows(call, repeats, args.device)
                timings.append(timing)
            else:
                scores = call()
            return VolumePrediction(scores[0], adapter.from_logits, "nnunet")

        def call():
            if stages is not None:
                output, trace = profile_window_pass(
                    adapter,
                    "keras" if mode == "keras_mirror_pairs" else mode,
                    lambda: predict_volume(adapter, image, network, **kwargs),
                )
                stages.setdefault("windows", []).append(trace)
                return output
            return predict_volume(adapter, image, network, **kwargs)

        if repeats:
            output, timing = timed_windows(call, repeats, args.device)
            timings.append(timing)
        else:
            output = call()
        return output

    def export(volume, prediction, *params, **kwargs):
        start = perf_counter()
        result = export_prediction(volume, prediction, *params, **kwargs)
        if stages is not None:
            stages["source_export_s"] = perf_counter() - start
        return result

    def profile_call(fn, field):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            stages[field] = stages.get(field, 0.0) + perf_counter() - start
            return result

        return wrapped

    overrides = dict(predict_volume=predict, export_prediction=export)
    if stages is not None:
        overrides["prepare_volume"] = profile_call(pipeline_module.prepare_volume, "preprocess_s")
    with patch.multiple(pipeline_module, **overrides):
        pipeline.predict(
            paths,
            folder / "mask.nii.gz",
            folds=0,
            checkpoint="final",
            probabilities_path=folder / "probabilities.npz",
            tta=tta,
        )
    return timings


def run_keras_arm(args, fixture, pipeline):
    mode, tta, reference_arm = KERAS_ARMS[args.arm]
    results = {}
    for index, (case, inputs) in enumerate(fixture["evaluation"].items()):
        if index and tta:
            break
        root = args.work / "keras_profiles" / case
        folder = root / args.arm
        stages = {}
        timings = run_prediction(
            args,
            pipeline,
            mode,
            inputs["image"],
            folder,
            tta,
            repeats=args.repeats if index == 0 else 0,
            stages=stages,
        )
        result = {"windows": timings[0] if timings else None, "stages": stages}
        if args.arm != reference_arm:
            prior = root / reference_arm
            # Preserve the isolated timing above; replay the baseline in this
            # process as well so cross-process drift is visible.
            replay = root / (args.arm + "_reference")
            run_prediction(args, pipeline, "keras", inputs["image"], replay, tta)
            result["same_process"] = compare_exports(replay, folder, inputs["label"])
            if all((prior / name).is_file() for name in ("mask.nii.gz", "probabilities.npz")):
                result["reference_drift"] = compare_exports(prior, replay, inputs["label"])
                result["cross_process"] = compare_exports(prior, folder, inputs["label"])
            else:
                result["cross_process_unavailable"] = f"{reference_arm} did not export this case"
        results[case] = result
    return {
        "tta": tta,
        "mode": mode,
        "keras": keras.__version__,
        "checkpoint_ids": fixture["folds"],
        "cases": results,
    }


def profile_source_export(volume, prediction, task, folder, repeats):
    """Replay identical scores through production export with and without the archive."""
    folder.mkdir(parents=True, exist_ok=True)
    mask_only, mask_and_probabilities = (folder / f"{name}.nii.gz" for name in ("mask", "both"))
    probabilities = folder / "probabilities.npz"
    outputs = {
        "mask_only": (mask_only, None),
        "mask_and_probabilities": (mask_and_probabilities, probabilities),
    }
    stages = {
        "restore_probabilities": "resample_and_activate_s",
        "decode": "decode_s",
        "save_nifti": "write_mask_s",
        "save_npz": "write_probability_archive_s",
    }
    originals = {key: getattr(predictor_module, key) for key in stages}
    results = {key: [] for key in outputs}
    for repeat in range(repeats + 1):
        order = outputs if repeat % 2 == 0 else reversed(tuple(outputs))
        for mode in order:
            times = dict.fromkeys(stages.values(), 0.0)

            def timed(fn, field):
                @wraps(fn)
                def wrapped(*args, **kwargs):
                    start = perf_counter()
                    result = fn(*args, **kwargs)
                    times[field] += perf_counter() - start
                    return result

                return wrapped

            with patch.multiple(
                predictor_module,
                **{key: timed(originals[key], field) for key, field in stages.items()},
            ):
                start = perf_counter()
                predictor_module.export_prediction(volume, prediction, task, *outputs[mode])
                total = perf_counter() - start
            results[mode].append(
                {"total_s": total, **times, "other_export_s": total - sum(times.values())}
            )

    left, right = (nib.load(path) for path in (mask_only, mask_and_probabilities))
    np.testing.assert_array_equal(np.asarray(left.dataobj), np.asarray(right.dataobj))
    np.testing.assert_array_equal(left.affine, right.affine)
    return {
        **{
            mode: {
                "first": timings[0],
                "warm": timings[1:],
                "warm_median": {key: median(row[key] for row in timings[1:]) for key in timings[0]},
            }
            for mode, timings in results.items()
        },
        "identical_masks": True,
        "mask_bytes": mask_only.stat().st_size,
        "archive_bytes": probabilities.stat().st_size,
    }


def run_export_arm(args, fixture, pipeline):
    cases = {}
    for case, inputs in fixture["evaluation"].items():
        folder = args.work / "export_profile" / case
        captured = []

        def capture(volume, prediction, task, *_args, **_kwargs):
            captured.append((volume, prediction, task))

        # Exclude reading, forward execution and stitching from all export timings.
        with patch.object(pipeline_module, "export_prediction", capture):
            pipeline.predict(inputs["image"], folder / "capture.nii.gz", checkpoint="final", tta=[])
        (scores,) = captured
        cases[case] = profile_source_export(*scores, folder, args.repeats)
    return {"checkpoint_ids": fixture["folds"], "cases": cases}


def prepare_first_case(fixture, pipeline):
    case, inputs = next(iter(fixture["evaluation"].items()))
    manifest = DatasetManifest.from_json(pipeline.manifest_file)
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    network = plan.configurations[pipeline.configuration]
    volume = predictor_module.prepare_volume(
        predictor_module.ordered_paths(inputs["image"], manifest.task.channel_names),
        manifest=manifest,
        plan=plan,
        network=network,
        fingerprint=DatasetFingerprint.from_json(pipeline.fingerprint_path),
        configuration=pipeline.configuration,
    )
    padded, info = prepare_windows(
        volume.image,
        tuple(network.patch_size),
        overlap=0.5,
        mode="gaussian",
        padding_mode="constant",
        cval=0.0,
    )
    return case, network, padded, info


def run_stitch_replay_arm(args, fixture, pipeline):
    case, network, _, info = prepare_first_case(fixture, pipeline)
    return {
        "case": case,
        "keras": keras.__version__,
        "replay": profile_stitch_replay(args, info, network.n_classes),
    }


def run_tile_loop_arm(args, fixture, pipeline):
    case, network, padded, info = prepare_first_case(fixture, pipeline)
    model, _, provenance = pipeline._load_fold_model(0, "final")
    tta = TTAConfig.resolve(LOOP_ARMS[args.arm], network, provenance)
    head = FinalOutputPredictor(model, tta=tta, jit_compile=True)
    # Stage both representations before timing. Return only tiny statistics.
    image = keras.ops.convert_to_tensor(padded)
    tiles = [
        keras.ops.convert_to_tensor(np.ascontiguousarray(padded[(slice(None), *s, slice(None))]))
        for s in info["slices"]
    ]
    packed = keras.ops.stack(tiles, axis=1)
    tile = KerasTileTrace(head, info, network.n_classes, "tile")
    expected, direct = timed_windows(
        lambda: np.concatenate([tile.predict_on_batch(x) for x in tiles]),
        args.repeats,
        args.device,
    )
    results = {"separate_calls": direct}
    for mode, data in (("packed_loop", packed), ("volume_loop", image)):
        probe = KerasTileTrace(head, info, network.n_classes, mode)
        trace, timing = timed_windows(
            lambda: probe.predict_on_batch(data), args.repeats, args.device
        )
        results[mode] = {
            **timing,
            "max_trace_delta": float(np.max(np.abs(trace[0] - expected))),
            "trace_close": bool(np.allclose(trace[0], expected, atol=0.01, rtol=0.005)),
        }
    stitcher = KerasVolumeStitcher(info, network.n_classes, head, trace_only=True)
    trace, timing = timed_windows(
        lambda: stitcher.predict_on_batch(image), args.repeats, args.device
    )
    if not np.isfinite(trace).all():
        raise ValueError("The stitched score summary contains nonfinite values.")
    results["volume_loop_with_blend"] = {**timing, "score_summary": trace.tolist()}
    return {
        "case": case,
        "tile_count": len(tiles),
        "view_count": len(tta.views),
        "keras": keras.__version__,
        "timings": results,
    }


def staged_tile_pass(head, tiles, info, num_classes):
    """Return a normal FP32 stitched volume and time the full-score Keras calls."""
    calls = []

    def predict_tiles():
        for tile, window in zip(tiles, info["slices"], strict=True):
            started = perf_counter()
            scores = head.predict_on_batch(tile)
            calls.append(perf_counter() - started)
            yield scores, [window], info["importance_map"]

    started = perf_counter()
    scores = predictor_module.merge_patches(predict_tiles(), info, num_classes=num_classes)
    return scores, {"window_s": perf_counter() - started, "keras_call_s": sum(calls)}


def profile_staged_pair(head, host, resident, info, num_classes, repeats):
    """Alternate input order in-process without changing the compiled tile predictor."""
    inputs = {"host": host, "resident": resident}
    samples = {name: [] for name in inputs}
    for tiles in inputs.values():
        staged_tile_pass(head, tiles, info, num_classes)
    predict_function = head.predict_function
    max_delta = 0.0
    exact = True
    close = True
    paired_deltas = []
    for index in range(repeats):
        order = ("host", "resident") if index % 2 == 0 else ("resident", "host")
        scores = {}
        for name in order:
            scores[name], sample = staged_tile_pass(head, inputs[name], info, num_classes)
            samples[name].append(sample)
        delta = np.abs(scores["host"] - scores["resident"])
        if not np.isfinite(delta).all():
            raise ValueError("Staging comparison produced nonfinite stitched scores.")
        max_delta = max(max_delta, float(delta.max()))
        exact &= bool(np.array_equal(scores["host"], scores["resident"]))
        close &= bool(np.allclose(scores["host"], scores["resident"], atol=1e-6, rtol=1e-6))
        paired_deltas.append(
            samples["host"][-1]["keras_call_s"] - samples["resident"][-1]["keras_call_s"]
        )
    return {
        "samples": samples,
        "median_window_s": {
            name: median(sample["window_s"] for sample in rows) for name, rows in samples.items()
        },
        "median_keras_call_s": {
            name: median(sample["keras_call_s"] for sample in rows)
            for name, rows in samples.items()
        },
        "paired_host_minus_resident_keras_s": paired_deltas,
        "median_host_minus_resident_keras_s": median(paired_deltas),
        "same_predict_function": predict_function is head.predict_function,
        "same_process_max_score_error": max_delta,
        "same_process_scores_exact": exact,
        "same_process_scores_close": close,
    }


def run_staged_tile_arm(args, fixture, pipeline):
    mode, tta_names = STAGING_ARMS[args.arm]
    if args.device == "cuda" and not keras.distribution.list_devices("gpu"):
        raise RuntimeError("No GPU is visible; cannot measure GPU tile staging.")
    case, network, padded, info = prepare_first_case(fixture, pipeline)
    model, _, provenance = pipeline._load_fold_model(0, "final")
    tta = TTAConfig.resolve(tta_names, network, provenance)
    head = FinalOutputPredictor(model, tta=tta, jit_compile=True)
    host = tuple(
        np.ascontiguousarray(padded[(slice(None), *window, slice(None))])
        for window in info["slices"]
    )
    resident = ()
    if mode != "host":
        # Move only placement outside the timed window; both call predict_on_batch
        # and return all scores to the same NumPy stitcher.
        resident = tuple(keras.ops.convert_to_tensor(tile) for tile in host)
    report = {
        "case": case,
        "keras": keras.__version__,
        "checkpoint_ids": fixture["folds"],
        "device": args.device,
        "tile_count": len(host),
        "view_count": len(tta.views),
        "tile_dtype": str(host[0].dtype),
        "tile_bytes_per_volume": sum(tile.nbytes for tile in host),
        "resident_input_bytes": sum(tile.nbytes for tile in host) if resident else 0,
        "placement": mode,
    }
    if mode == "paired":
        report["paired"] = profile_staged_pair(
            head, host, resident, info, network.n_classes, args.repeats
        )
        return report

    samples = []
    tiles = resident if mode == "resident" else host

    def call():
        scores, sample = staged_tile_pass(head, tiles, info, network.n_classes)
        samples.append(sample)
        return scores

    scores, timings = timed_windows(call, args.repeats, args.device)
    if not np.isfinite(scores).all():
        raise ValueError("Staging comparison produced nonfinite stitched scores.")
    reference_path = (
        args.work
        / "staging_scores"
        / f"{args.device}_{keras.config.backend()}"
        / case
        / f"{len(tta.views)}_views.npy"
    )
    if mode == "host":
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(reference_path, scores, allow_pickle=False)
    elif reference_path.is_file():
        reference = np.load(reference_path, allow_pickle=False)
        delta = np.abs(reference - scores)
        report["cross_process_max_score_error"] = float(delta.max())
        report["cross_process_mean_score_error"] = float(delta.mean())
    report["windows"] = timings
    report["warm_keras_call_s"] = [sample["keras_call_s"] for sample in samples[1:]]
    report["median_warm_keras_call_s"] = median(report["warm_keras_call_s"])
    report["stitched_score_sha256"] = sha256(
        np.ascontiguousarray(scores).view(np.uint8)
    ).hexdigest()
    return report


def profile_tile_readback(head, tiles, repeats):
    """Pair untouched calls with a fence on the same compiled score output."""
    reference = tuple(head.predict_on_batch(tile) for tile in tiles)
    if not all(np.isfinite(scores).all() for scores in reference):
        raise ValueError("Tile predictions contain nonfinite values.")
    predict_function = head.predict_function
    if not callable(predict_function):
        raise RuntimeError("Keras did not expose its built prediction callable.")

    @wraps(predict_function)
    def wait_for_scores(*args, **kwargs):
        outputs = predict_function(*args, **kwargs)
        # The sole prediction leaf comes first, before any returned model state.
        scores = keras.tree.flatten(outputs)[0]
        if scores.shape != reference[0].shape or isinstance(scores, np.ndarray):
            raise RuntimeError("The Keras prediction callable no longer returns device scores.")
        # Read one value from the materialized result without recompiling the network
        # with a different output. This fence has a cost of its own.
        rank = len(scores.shape)
        keras.ops.convert_to_numpy(keras.ops.slice(scores, (0,) * rank, (1,) * rank))
        fences.append(perf_counter())
        return outputs

    def batch_pass(fenced):
        times = defaultdict(float)
        fences.clear()
        with patch.object(
            head, "predict_function", wait_for_scores if fenced else predict_function
        ):
            for tile, expected in zip(tiles, reference, strict=True):
                before = len(fences)
                started = perf_counter()
                scores = head.predict_on_batch(tile)
                stopped = perf_counter()
                times["call_s"] += stopped - started
                if fenced:
                    if len(fences) != before + 1:
                        raise RuntimeError("Expected one score fence per tile prediction.")
                    times["through_fence_s"] += fences[-1] - started
                    times["after_fence_s"] += stopped - fences[-1]
                if not np.array_equal(scores, expected):
                    raise ValueError("Tile scores changed on same-process replay.")
        return dict(times)

    fences = []
    batch_pass(True)  # Warm the fence operation before measuring either path.
    samples = {"original": [], "fenced": []}
    for index in range(repeats):
        for fenced in (False, True) if index % 2 == 0 else (True, False):
            samples["fenced" if fenced else "original"].append(batch_pass(fenced))

    overhead_s = [
        fenced["call_s"] - original["call_s"]
        for original, fenced in zip(samples["original"], samples["fenced"], strict=True)
    ]
    return {
        "samples": samples,
        "median_s": {
            name: {key: median(row[key] for row in rows) for key in rows[0]}
            for name, rows in samples.items()
        },
        "paired_fenced_minus_original_s": overhead_s,
        "median_fenced_minus_original_s": median(overhead_s),
        "score_bytes": sum(scores.nbytes for scores in reference),
        "scores_exact": True,
    }


def run_tile_readback_arm(args, fixture, pipeline):
    placement, tta_names = READBACK_ARMS[args.arm]
    if args.device == "cuda" and not keras.distribution.list_devices("gpu"):
        raise RuntimeError("No GPU is visible; cannot measure tile readback.")
    case, network, padded, info = prepare_first_case(fixture, pipeline)
    model, _, provenance = pipeline._load_fold_model(0, "final")
    tta = TTAConfig.resolve(tta_names, network, provenance)
    head = FinalOutputPredictor(model, tta=tta, jit_compile=True)
    tiles = tuple(
        np.ascontiguousarray(padded[(slice(None), *window, slice(None))])
        for window in info["slices"]
    )
    if placement == "resident":
        tiles = tuple(keras.ops.convert_to_tensor(tile) for tile in tiles)
    return {
        "case": case,
        "keras": keras.__version__,
        "checkpoint_ids": fixture["folds"],
        "device": args.device,
        "placement": placement,
        "tile_count": len(tiles),
        "view_count": len(tta.views),
        **profile_tile_readback(head, tiles, args.repeats),
    }


def run_arm(args):
    fixture = _read_json(args.work / "fixture.json")
    pipeline = nnUNetPipeline(args.work)
    pipeline.set_configuration(_CONFIG)
    for fold in fixture["folds"]:
        (weights,) = pipeline.output_path.rglob(f"fold_{fold['fold']}/final_model.weights.h5")
        if hash_source_file(weights) != fold["sha256"]:
            raise RuntimeError(f"Checkpoint changed: {weights}.")
    if args.arm == "export_profile":
        return run_export_arm(args, fixture, pipeline)
    if args.arm == "stitch_replay":
        return run_stitch_replay_arm(args, fixture, pipeline)
    if args.arm in LOOP_ARMS:
        return run_tile_loop_arm(args, fixture, pipeline)
    if args.arm in STAGING_ARMS:
        return run_staged_tile_arm(args, fixture, pipeline)
    if args.arm in READBACK_ARMS:
        return run_tile_readback_arm(args, fixture, pipeline)
    return run_keras_arm(args, fixture, pipeline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm",
        choices=(
            "prepare",
            "export_profile",
            "stitch_replay",
            *LOOP_ARMS,
            *STAGING_ARMS,
            *READBACK_ARMS,
            *KERAS_ARMS,
        ),
    )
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
    args.work.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(27)
    gpu = args.device == "cuda"
    keras.mixed_precision.set_global_policy("mixed_float16" if gpu else "float32")
    with keras.device("gpu:0" if gpu else "cpu"):
        result = prepare(args) if args.arm == "prepare" else run_arm(args)
    _write_json(args.output, {"arm": args.arm, **result})


if __name__ == "__main__":
    main()
