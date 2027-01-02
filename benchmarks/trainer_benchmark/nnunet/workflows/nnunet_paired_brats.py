"""Run a bounded paired comparison of upstream and MedicAI nnU-Net on BraTS20."""

import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
import subprocess
from contextlib import contextmanager, nullcontext
from functools import wraps
from importlib.metadata import version
from math import prod
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import nibabel as nib
import numpy as np

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_loader_stages import (
    LoaderStageProbe,
    summarize_loader_steps,
)
from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import (
    BatchTrace,
    _array_digest,
    _batch_arrays,
    probe_jax_steps,
    probe_warm_jax_steps,
)

_DATASET = "Dataset901_BraTS2020Paired"
_CONFIG = "3d_fullres"
_MODALITIES = ("t1", "t1ce", "t2", "flair")
_REGIONS = {"whole_tumor": [1, 2, 4], "tumor_core": [1, 4], "enhancing_tumor": [4]}
_FROM_UPSTREAM = np.array([0, 2, 1, 4], dtype=np.uint8)
_CONTROLS = (
    "fold",
    "split",
    "configuration",
    "batch_size",
    "epochs",
    "train_steps",
    "val_steps",
    "seed",
)


def _folds(case_ids: list[str]) -> list[dict]:
    if len(case_ids) < 4 or len(set(case_ids)) != len(case_ids):
        raise ValueError("The paired run needs at least four distinct BraTS cases.")
    return [
        {"train": sorted(set(case_ids) - set(case_ids[i::4])), "val": case_ids[i::4]}
        for i in range(4)
    ]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _find_cases(root: Path, count: int) -> dict:
    ids = [f"BraTS20_Training_{i:03d}" for i in range(1, count + 1)]
    candidates = [path.parent for path in root.rglob(ids[0]) if path.is_dir()]
    if (root / ids[0]).is_dir():
        candidates.append(root)
    matches = {parent.resolve() for parent in candidates if all((parent / i).is_dir() for i in ids)}
    if len(matches) != 1:
        raise ValueError(f"Expected one BraTS20 training root for {count} cases, found {matches}.")
    folder = matches.pop()
    cases = {}
    for case_id in ids:
        files = []
        for suffix in (*_MODALITIES, "seg"):
            stem = f"{case_id}_{suffix}"
            for extension in (".nii.gz", ".nii"):
                path = folder / case_id / (stem + extension)
                if path.is_file():
                    files.append(str(path))
                    break
            else:
                raise FileNotFoundError(f"No NIfTI file found for {stem}.")
        cases[case_id] = {"image": files[:-1], "label": files[-1]}
    return cases


class _FitTimings:
    """Collect host-visible timings without inserting GPU synchronization per batch."""

    def __init__(self, clock=perf_counter):
        self.clock = clock
        self.started = {}
        self.samples = {}
        self.training_epoch_offsets = []

    def start(self, name: str) -> None:
        self.started[name] = self.clock()

    def stop(self, name: str) -> None:
        self.samples.setdefault(name, []).append(self.clock() - self.started.pop(name))

    def mark(self, name: str, *, since: str) -> None:
        self.samples.setdefault(name, []).append(self.clock() - self.started[since])

    def next_batch(self, name: str) -> float:
        now = self.clock()
        elapsed = now - self.started[name]
        self.samples.setdefault(name, []).append(elapsed)
        self.started[name] = now
        return elapsed

    def train_epoch_start(self) -> None:
        if "before_first_epoch" in self.started:
            self.stop("before_first_epoch")
        self.training_epoch_offsets.append(len(self.samples.get("training_batch_interval", ())))
        self.start("training_batch_interval")

    def validation_start(self) -> None:
        self.start("validation_epoch")
        self.start("validation_batch_interval")

    def wrap(self, name, fn):
        @wraps(fn)
        def timed(*args, **kwargs):
            self.start(name)
            try:
                return fn(*args, **kwargs)
            finally:
                self.stop(name)

        return timed

    def after(self, fn, callback):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            result = fn(*args, **kwargs)
            callback()
            return result

        return wrapped

    def summary(self) -> dict:
        report = {
            name: {
                "count": len(values),
                "total_seconds": sum(values),
                "first_seconds": values[0],
                "median_after_first_seconds": median(values[1:]) if len(values) > 1 else None,
            }
            for name, values in self.samples.items()
        }
        if self.training_epoch_offsets:
            updates = self.samples.get("training_batch_interval", [])
            bounds = [*self.training_epoch_offsets, len(updates)]
            report["training_epoch_batches"] = [
                {
                    "count": end - start,
                    "total_seconds": sum(updates[start:end]),
                    "median_seconds": median(updates[start:end]) if end > start else None,
                }
                for start, end in zip(bounds, bounds[1:])
            ]
        return report


def _effective_patch(native: list[int], strides: list, requested: list[int] | None) -> list[int]:
    if requested is None:
        return list(native)
    factors = [prod(axis) for axis in zip(*strides, strict=True)] if strides else [1] * len(native)
    if len(requested) != len(factors) or any(
        size < 1 or size % factor for size, factor in zip(requested, factors, strict=True)
    ):
        raise ValueError(f"Patch {requested} is not divisible by planned strides {factors}.")
    return list(requested)


def _audit_plain_unet(features, kernels, strides, inputs, outputs, *, conv_bias, affine_norm):
    """Account for parameters in the default two-convolution stages of each arm."""
    encoder = sum(
        prod(kernel) * (previous * width + width**2)
        for kernel, previous, width in zip(kernels, [inputs, *features[:-1]], features, strict=True)
    )
    decoder = sum(
        prod(kernel) * 3 * width**2
        for kernel, width in zip(kernels[:-1], features[:-1], strict=True)
    )
    upsample = sum(
        prod(stride) * low * high
        for stride, low, high in zip(strides[1:], features[1:], features[:-1], strict=True)
    )
    normalized_channels = 2 * (sum(features) + sum(features[:-1]))
    counts = {
        "encoder_conv_kernels": encoder,
        "decoder_conv_kernels": decoder,
        "upsampling_kernels": upsample,
        "upsampling_biases": sum(features[:-1]),
        "head_parameters": sum((width + 1) * outputs for width in features[:-1]),
        "normalized_conv_biases": normalized_channels if conv_bias else 0,
        "instance_norm_affine_parameters": 2 * normalized_channels if affine_norm else 0,
    }
    return {
        "stage_channels": list(features),
        "encoder_strides": [list(stride) for stride in strides],
        "conv_kernels_by_stage": [list(kernel) for kernel in kernels],
        "convs_per_stage": 2,
        "supervision_heads": len(features) - 1,
        "normalized_conv_bias": conv_bias,
        "instance_norm_affine": affine_norm,
        "parameter_groups": counts,
        "accounted_parameters": sum(counts.values()),
    }


@contextmanager
def _profile_fit(
    report: dict,
    *,
    sample_interval_seconds: float = 0.2,
    monitor_host: bool = False,
    gpu_index: int = 0,
    utilization_samples: list[tuple[float, int, int]] | None = None,
):
    # Compare sampled total device usage, not framework-specific allocator counters.
    import pynvml as nvml

    if monitor_host:
        import psutil

        process = psutil.Process()
        rss = [process.memory_info().rss]

    nvml.nvmlInit()
    try:
        handle = nvml.nvmlDeviceGetHandleByIndex(gpu_index)
        name = nvml.nvmlDeviceGetName(handle)
        first = nvml.nvmlDeviceGetMemoryInfo(handle)
        samples = [int(first.used)]
        stop = Event()

        def sample():
            while not stop.wait(sample_interval_seconds):
                samples.append(int(nvml.nvmlDeviceGetMemoryInfo(handle).used))
                if utilization_samples is not None:
                    utilization = nvml.nvmlDeviceGetUtilizationRates(handle)
                    utilization_samples.append(
                        (perf_counter(), int(utilization.gpu), int(utilization.memory))
                    )
                if monitor_host:
                    rss.append(process.memory_info().rss)

        monitor = Thread(target=sample, daemon=True)
        monitor.start()
        start = perf_counter()
        try:
            yield
        finally:
            report["fit_seconds"] = perf_counter() - start
            stop.set()
            monitor.join()
            samples.append(int(nvml.nvmlDeviceGetMemoryInfo(handle).used))
            if monitor_host:
                rss.append(process.memory_info().rss)
                report["host_memory"] = {
                    "baseline_rss_bytes": rss[0],
                    "peak_sampled_rss_bytes": max(rss),
                    "memory_samples": len(rss),
                }
            report["gpu"] = {
                "name": name.decode() if isinstance(name, bytes) else name,
                "total_bytes": int(first.total),
                "baseline_device_bytes": samples[0],
                "end_device_bytes": samples[-1],
                "peak_sampled_device_bytes": max(samples),
                "memory_samples": len(samples),
                "sample_interval_seconds": sample_interval_seconds,
            }
    finally:
        nvml.nvmlShutdown()


def _record_prediction_timing(report: dict, timings: _FitTimings, elapsed: float) -> None:
    phases = timings.summary()
    report["prediction_seconds"] = elapsed
    report["prediction_phases"] = phases
    report["prediction_other_seconds"] = max(
        0.0, elapsed - sum(phase["total_seconds"] for phase in phases.values())
    )


def _prepare_upstream(work: Path, cases: dict, splits: list[dict]):
    from nnunetv2.dataset_conversion.Dataset137_BraTS21 import (
        copy_BraTS_segmentation_and_convert_labels_to_nnUNet,
    )

    raw = work / "raw" / _DATASET
    images, labels = raw / "imagesTr", raw / "labelsTr"
    images.mkdir(parents=True)
    labels.mkdir()
    for case_id, case in cases.items():
        for index, source in enumerate(case["image"]):
            output = images / f"{case_id}_{index:04d}.nii.gz"
            if source.endswith(".nii.gz"):
                shutil.copyfile(source, output)
            else:
                with (
                    Path(source).open("rb") as stream,
                    gzip.open(output, "wb", compresslevel=1) as gz,
                ):
                    shutil.copyfileobj(stream, gz)
        copy_BraTS_segmentation_and_convert_labels_to_nnUNet(
            case["label"], str(labels / f"{case_id}.nii.gz")
        )
    _write_json(
        raw / "dataset.json",
        {
            "channel_names": dict(enumerate(_MODALITIES)),
            "labels": {
                "background": 0,
                "whole_tumor": [1, 2, 3],
                "tumor_core": [2, 3],
                "enhancing_tumor": [3],
            },
            "numTraining": len(cases),
            "file_ending": ".nii.gz",
            "regions_class_order": [1, 2, 3],
        },
    )
    _write_json(raw / "splits_final.json", splits)
    for command in (
        ["nnUNetv2_extract_fingerprint", "-d", "901", "-np", "2", "--verify_dataset_integrity"],
        ["nnUNetv2_plan_experiment", "-d", "901"],
    ):
        subprocess.run(command, check=True)


def _set_upstream_paths(work: Path) -> None:
    os.environ.update(
        nnUNet_raw=str(work / "raw"),
        nnUNet_preprocessed=str(work / "cache"),
        nnUNet_results=str(work / "models"),
        nnUNet_n_proc_DA="4",
        nnUNet_compile="false",
    )


def _prepare_upstream_plan(args, work: Path, cases: dict, splits: list[dict], report: dict):
    _prepare_upstream(work, cases, splits)
    preprocessed = work / "cache" / _DATASET
    plan_file = preprocessed / "nnUNetPlans.json"
    plan = _read_json(plan_file)
    config = plan["configurations"][_CONFIG]
    report["native_plan"] = {key: config[key] for key in ("batch_size", "patch_size", "spacing")}
    config["patch_size"] = _effective_patch(
        config["patch_size"], config["architecture"]["arch_kwargs"]["strides"], args.patch_size
    )
    config["batch_size"] = args.batch_size
    report["effective_geometry"] = {key: config[key] for key in ("patch_size", "spacing")}
    _write_json(plan_file, plan)
    return config, preprocessed


def _run_upstream(args, work: Path, cases: dict, splits: list[dict], report: dict) -> None:
    _set_upstream_paths(work)
    import torch
    from nnunetv2.inference import predict_from_raw_data as raw_inference
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.run.run_training import get_trainer_from_args

    if torch.cuda.device_count() != 1:
        raise RuntimeError("The paired comparison requires exactly one visible CUDA GPU.")
    mode = getattr(args, "upstream_mode", "legacy_eager")
    if mode == "cuda_default":
        os.environ.pop("nnUNet_compile", None)
    if mode != "legacy_eager":
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    start = perf_counter()
    config, preprocessed = _prepare_upstream_plan(args, work, cases, splits, report)
    subprocess.run(["nnUNetv2_preprocess", "-d", "901", "-c", _CONFIG, "-np", "2"], check=True)
    _write_json(preprocessed / "splits_final.json", splits)
    report["preparation_seconds"] = perf_counter() - start

    timings = _FitTimings()
    with _profile_fit(report):
        timings.start("before_first_epoch")
        timings.start("model_setup")
        trainer = get_trainer_from_args(_DATASET, _CONFIG, args.fold, device=torch.device("cuda"))
        trainer.num_epochs, trainer.num_iterations_per_epoch = args.epochs, args.train_steps
        trainer.num_val_iterations_per_epoch = args.val_steps
        trainer.initialize()
        compiled = hasattr(trainer.network, "_orig_mod")
        if compiled != (mode == "cuda_default"):
            raise RuntimeError(f"Unexpected upstream torch.compile state for {mode}: {compiled}.")
        timings.stop("model_setup")
        training, validation = trainer.do_split()
        if (
            trainer.batch_size != args.batch_size
            or {"train": sorted(training), "val": sorted(validation)} != splits[args.fold]
        ):
            raise RuntimeError("The upstream trainer did not load the paired batch size and split.")
        if (
            list(trainer.configuration_manager.patch_size)
            != report["effective_geometry"]["patch_size"]
        ):
            raise RuntimeError("The upstream trainer did not use the planned patch size.")
        updates = []
        hook = trainer.optimizer.register_step_post_hook(lambda *_: updates.append(None))
        try:
            with patch.multiple(
                trainer,
                get_dataloaders=timings.wrap("data_setup", trainer.get_dataloaders),
                on_train_epoch_start=timings.after(
                    trainer.on_train_epoch_start, timings.train_epoch_start
                ),
                train_step=timings.after(
                    trainer.train_step, lambda: timings.next_batch("training_batch_interval")
                ),
                on_validation_epoch_start=timings.after(
                    trainer.on_validation_epoch_start, timings.validation_start
                ),
                validation_step=timings.after(
                    trainer.validation_step, lambda: timings.next_batch("validation_batch_interval")
                ),
                on_validation_epoch_end=timings.after(
                    trainer.on_validation_epoch_end, lambda: timings.stop("validation_epoch")
                ),
                save_checkpoint=timings.wrap("checkpoint_save", trainer.save_checkpoint),
            ):
                trainer.run_training()
        finally:
            hook.remove()
        torch.cuda.synchronize()
    report["fit_phases"] = timings.summary()
    report.update(
        optimizer_updates=len(updates),
        implementation_version=version("nnunetv2"),
        backend_version=torch.__version__,
        jit_compile=compiled,
        upstream_mode=mode,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        model_parameters=sum(p.numel() for p in trainer.network.parameters()),
    )
    arch = config["architecture"]["arch_kwargs"]
    report["architecture_audit"] = _audit_plain_unet(
        arch["features_per_stage"],
        arch["kernel_sizes"],
        arch["strides"],
        trainer.num_input_channels,
        trainer.label_manager.num_segmentation_heads,
        conv_bias=arch["conv_bias"],
        affine_norm=arch["norm_op_kwargs"]["affine"],
    )
    report["architecture_audit"]["matches_model_count"] = (
        report["architecture_audit"]["accounted_parameters"] == report["model_parameters"]
    )
    if getattr(args, "training_only", False):
        return
    _write_json(work / "fit.json", report)
    model_dir = str(Path(trainer.output_folder).parent)
    del trainer
    torch.cuda.empty_cache()
    prediction_dir = work / "predictions"
    prediction_dir.mkdir()
    predictor = nnUNetPredictor(use_mirroring=False, device=torch.device("cuda"))
    holdouts = splits[args.fold]["val"]
    raw_images = work / "raw" / _DATASET / "imagesTr"
    prediction_times = _FitTimings()
    with (
        patch.object(
            raw_inference,
            "export_prediction_from_logits",
            prediction_times.wrap(
                "restore_and_export", raw_inference.export_prediction_from_logits
            ),
        ),
        patch.object(
            predictor,
            "predict_logits_from_preprocessed_data",
            prediction_times.wrap(
                "sliding_window", predictor.predict_logits_from_preprocessed_data
            ),
        ),
    ):
        start = perf_counter()
        load = prediction_times.wrap(
            "checkpoint_load", predictor.initialize_from_trained_model_folder
        )
        load(model_dir, (args.fold,))
        predictor.predict_from_files_sequential(
            [
                [str(raw_images / f"{case}_{index:04d}.nii.gz") for index in range(4)]
                for case in holdouts
            ],
            [str(prediction_dir / case) for case in holdouts],
        )
        torch.cuda.synchronize()
        _record_prediction_timing(report, prediction_times, perf_counter() - start)


def _prepare_medicai(args, work: Path, cases: dict, report: dict, *, trainer=None):
    from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline

    trainer_options = {"trainer": trainer} if trainer is not None else {}
    pipeline = nnUNetPipeline(work, **trainer_options)
    DatasetManifest(
        TaskSpec(
            list(_MODALITIES),
            {"background": 0, "core": 1, "edema": 2, "enhancing": 4},
            regions=_REGIONS,
            regions_class_order=[2, 1, 4],
        ),
        [CaseRecord(case_id, **case) for case_id, case in cases.items()],
        name="BraTS2020Paired",
    ).to_json(pipeline.manifest_file)
    start = perf_counter()
    pipeline.analyze().raise_if_errors()
    plan = pipeline.plan()
    config = plan.configurations[_CONFIG]
    report["native_plan"] = {
        "batch_size": config.batch_size,
        "patch_size": config.patch_size,
        "spacing": config.target_spacing or plan.target_spacing,
    }
    config.patch_size = _effective_patch(
        config.patch_size, config.pool_op_kernel_sizes, args.patch_size
    )
    report["effective_geometry"] = {
        "patch_size": config.patch_size,
        "spacing": config.target_spacing or plan.target_spacing,
    }
    config.batch_size = args.batch_size
    plan.to_json(pipeline.plan_path)
    pipeline.set_configuration(_CONFIG)
    pipeline.preprocess(configurations=_CONFIG, num_workers=1)
    report["preparation_seconds"] = perf_counter() - start
    return pipeline, config


def _with_training_grain_options(
    builder, *, num_threads: int | None, prefetch_buffer_size: int | None = None, report: dict
):
    from grain.python import ReadOptions

    @wraps(builder)
    def build(patch_dataset, **kwargs):
        split = "train" if patch_dataset.augment else "validation"
        if split == "train":
            if num_threads is not None:
                kwargs["num_threads"] = num_threads
            if prefetch_buffer_size is not None:
                kwargs["prefetch_buffer_size"] = prefetch_buffer_size
        read_kwargs = {"num_threads": kwargs["num_threads"]}
        if "prefetch_buffer_size" in kwargs:
            read_kwargs["prefetch_buffer_size"] = kwargs["prefetch_buffer_size"]
        options = ReadOptions(**read_kwargs)
        report.setdefault("grain_read_options", {})[split] = {
            "num_threads": options.num_threads,
            "prefetch_buffer_size": options.prefetch_buffer_size,
        }
        return builder(patch_dataset, **kwargs)

    return build


def _run_medicai(
    args,
    work: Path,
    cases: dict,
    splits: list[dict],
    report: dict,
    *,
    trainer=None,
    batch_trace: BatchTrace | None = None,
    dataset_builder=None,
) -> dict | None:
    import keras

    from medicai.trainers.nnunet import CrossValidationConfig, PerFoldFactory, nnUNetTrainer
    from medicai.trainers.nnunet import pipeline as pipeline_module

    backend = keras.config.backend()
    jit_compile = backend == "jax"
    audit_validation_cache = getattr(args, "audit_validation_cache", False)
    train_reader_threads = getattr(args, "train_reader_threads", None)
    train_prefetch_buffer = getattr(args, "train_prefetch_buffer", None)
    tune_loader = train_reader_threads is not None or train_prefetch_buffer is not None
    trace_warm_loader = getattr(args, "trace_warm_loader", False)
    warm_augmentation_readiness = getattr(args, "warm_augmentation_readiness", None)
    warm_stride = 1 if trace_warm_loader else getattr(args, "profile_warm_every", 0)
    if jit_compile:
        import jax

        gpu_count = len(jax.devices("gpu"))
        runtime_version = jax.__version__
    elif backend == "torch":
        import torch

        gpu_count = torch.cuda.device_count()
        runtime_version = torch.__version__
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    elif backend == "tensorflow":
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        gpu_count = len(gpus)
        runtime_version = tf.__version__
    else:
        raise RuntimeError("The MedicAI arm requires the JAX, Torch, or TensorFlow backend.")
    if gpu_count != 1:
        raise RuntimeError("The MedicAI arm requires exactly one visible CUDA GPU.")
    if not jit_compile and (
        args.diagnose_jax_steps
        or args.trace_jax_fit
        or args.loader_stages
        or audit_validation_cache
        or warm_stride
        or batch_trace is not None
    ):
        raise ValueError("The JAX timing and capture hooks require KERAS_BACKEND=jax.")
    if batch_trace is not None and (
        args.diagnose_jax_steps or args.trace_jax_fit or audit_validation_cache or warm_stride
    ):
        raise ValueError("Use either batch capture or step timing in one fit, not both.")
    keras.utils.set_random_seed(args.seed)
    keras.mixed_precision.set_global_policy("mixed_float16")
    pipeline, _ = _prepare_medicai(args, work, cases, report, trainer=trainer)
    if tune_loader:
        if dataset_builder is not None:
            raise ValueError("The reader comparison requires the live Grain dataset builder.")
        dataset_builder = _with_training_grain_options(
            pipeline_module.build_pygrain_dataset,
            num_threads=train_reader_threads,
            prefetch_buffer_size=train_prefetch_buffer,
            report=report,
        )

    timings = _FitTimings()
    if trace_warm_loader:
        report["warm_augmentation_readiness"] = warm_augmentation_readiness or "async"
    loader_probe = (
        LoaderStageProbe(
            device_ready=jax.block_until_ready if args.loader_stages == "sync" else None,
            augmentation_ready=(
                jax.block_until_ready
                if args.loader_stages in ("aug_ready", "aug_substages")
                or warm_augmentation_readiness is not None
                else None
            ),
            split_augmentation=(
                args.loader_stages == "aug_substages" or warm_augmentation_readiness == "chains"
            ),
        )
        if args.loader_stages or trace_warm_loader
        else None
    )
    loader_context = loader_probe.input_read if loader_probe else nullcontext
    center_context = nullcontext()
    if args.full_grid_reference:
        from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_center_fit import (
            full_grid_augmentor,
        )

        center_context = patch.object(pipeline_module, "AugmentationPipeline", full_grid_augmentor)
    use_shared_vote = getattr(args, "shared_neighbor_vote", False)
    vote_context = nullcontext({"shared_vote_traced": False})
    if use_shared_vote:
        from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_categorical_vote import (
            live_shared_neighbor_vote,
        )

        vote_context = live_shared_neighbor_vote()

    build_datasets = pipeline._build_datasets

    def audited_datasets(*args, **kwargs):
        result = build_datasets(*args, **kwargs)
        report["center_output_enabled"] = result[3]._uses_center_output
        return result

    def audit_first_batch(batch):
        report["first_training_batch_digests"] = {
            key: _array_digest(value) for key, value in _batch_arrays(batch).items()
        }

    class Audit(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            if backend == "torch" and self.model.weights[0].value.device.type != "cuda":
                raise RuntimeError("The MedicAI Torch model must train on CUDA, not CPU.")
            if backend == "tensorflow" and "GPU:" not in self.model.weights[0].value.device:
                raise RuntimeError("The MedicAI TensorFlow model must train on CUDA, not CPU.")
            if args.trace_jax_fit:
                timings.mark("keras_fit_before_train_begin", since="keras_fit")
            report.update(training_batches=0, validation_batches=0)
            if args.audit_initial_weights:
                start = perf_counter()
                digest = hashlib.sha256()
                for weights in self.model.get_weights():
                    digest.update(f"{weights.dtype.str}:{weights.shape}:".encode("ascii"))
                    digest.update(memoryview(np.ascontiguousarray(weights)).cast("B"))
                report["initial_weights_sha256"] = digest.hexdigest()
                report["initial_weight_audit_seconds"] = perf_counter() - start
            if args.diagnose_jax_steps or warm_stride:
                self.original_train_function = self.model.train_function
            if args.diagnose_jax_steps:
                report["jax_training_step_probe"] = []
                self.model.train_function = probe_jax_steps(
                    self.original_train_function,
                    report["jax_training_step_probe"],
                    limit=args.diagnose_jax_steps,
                    ready=jax.block_until_ready,
                    first_context=lambda: jax.log_compiles(True),
                    input_context=nullcontext if trace_warm_loader else loader_context,
                    observe_first_input=(
                        audit_first_batch if getattr(args, "audit_first_batch", False) else None
                    ),
                )
            if batch_trace is not None:
                self.original_train_function = self.model.train_function
                self.model.train_function = batch_trace.wrap(self.original_train_function, "train")
            if warm_stride:
                key = "jax_warm_loader_probe" if trace_warm_loader else "jax_warm_step_probe"
                report[key] = []
                self.model.train_function = probe_warm_jax_steps(
                    self.model.train_function,
                    report[key],
                    stride=warm_stride,
                    limit=(args.epochs - 1) * (args.train_steps // warm_stride),
                    position=lambda: (
                        self.epoch + 1,
                        report["training_batches"] % args.train_steps + 1,
                    ),
                    ready=None if trace_warm_loader else jax.block_until_ready,
                    input_context=loader_context if trace_warm_loader else nullcontext,
                )

        def on_epoch_begin(self, epoch, logs=None):
            self.epoch = epoch
            timings.train_epoch_start()

        def on_train_batch_end(self, batch, logs=None):
            interval = timings.next_batch("training_batch_interval")
            if args.trace_jax_fit:
                report["jax_training_step_probe"][-1].update(
                    epoch=self.epoch + 1, batch=batch + 1, callback_interval_seconds=interval
                )
            report["training_batches"] += 1

        def on_test_begin(self, logs=None):
            timings.validation_start()
            if args.trace_jax_fit or audit_validation_cache:
                records = report.setdefault("jax_validation_step_probe", [])
                self.original_test_function = self.model.test_function
                self.model.test_function = probe_jax_steps(
                    self.original_test_function,
                    records,
                    limit=args.epochs * args.val_steps if args.trace_jax_fit else 1,
                    ready=jax.block_until_ready,
                    first_context=lambda: jax.log_compiles(True),
                    input_context=nullcontext if trace_warm_loader else loader_context,
                )
            if batch_trace is not None:
                self.original_test_function = self.model.test_function
                self.model.test_function = batch_trace.wrap(
                    self.original_test_function, "validation"
                )

        def on_test_batch_end(self, batch, logs=None):
            interval = timings.next_batch("validation_batch_interval")
            if args.trace_jax_fit:
                report["jax_validation_step_probe"][-1].update(
                    epoch=self.epoch + 1, batch=batch + 1, callback_interval_seconds=interval
                )
            report["validation_batches"] += 1

        def on_test_end(self, logs=None):
            timings.stop("validation_epoch")
            if args.trace_jax_fit or audit_validation_cache or batch_trace is not None:
                self.model.test_function = self.original_test_function

        def on_train_end(self, logs=None):
            if args.diagnose_jax_steps or warm_stride or batch_trace is not None:
                self.model.train_function = self.original_train_function
            report["optimizer_updates"] = int(
                keras.ops.convert_to_numpy(self.model.optimizer.iterations)
            )
            report["model_parameters"] = self.model.count_params()

    with (
        _profile_fit(report, monitor_host=tune_loader),
        loader_probe.install() if loader_probe else nullcontext(),
        center_context,
        vote_context as vote_proof,
        patch.object(keras.Model, "fit", timings.wrap("keras_fit", keras.Model.fit)),
        patch.object(pipeline, "compile", timings.wrap("model_setup", pipeline.compile)),
        patch.object(pipeline, "_build_datasets", timings.wrap("data_setup", audited_datasets)),
        patch.object(
            keras.Model, "save_weights", timings.wrap("checkpoint_save", keras.Model.save_weights)
        ),
        patch.object(
            nnUNetTrainer,
            "derive_output_spec",
            timings.wrap("model_output_probe", nnUNetTrainer.derive_output_spec),
        ),
    ):
        timings.start("before_first_epoch")
        pipeline.compile(jit_compile=jit_compile)
        overrides = (
            {"build_pygrain_dataset": dataset_builder} if dataset_builder is not None else {}
        )
        with patch.multiple(
            pipeline_module,
            _DEFAULT_STEPS_PER_EPOCH=args.train_steps,
            _DEFAULT_VALIDATION_STEPS=args.val_steps,
            _DEFAULT_SEED=args.seed,
            **overrides,
        ):
            history = pipeline.fit(
                fold=args.fold,
                cross_validation=CrossValidationConfig(splits=splits),
                epochs=args.epochs,
                verbose=2,
                callbacks=[PerFoldFactory(Audit)],
            )
        if backend == "torch":
            torch.cuda.synchronize()
        elif backend == "tensorflow":
            tf.test.experimental.sync_devices()
    report["fit_phases"] = timings.summary()
    report["augmentation_vote"] = "shared" if use_shared_vote else "reference"
    report.update(vote_proof)
    if use_shared_vote and not vote_proof["shared_vote_traced"]:
        raise RuntimeError("The live fit did not trace the shared-neighbor label vote.")
    if jit_compile:
        report["allocator_peak_bytes_in_use"] = (jax.devices("gpu")[0].memory_stats() or {}).get(
            "peak_bytes_in_use"
        )
    if len(history["loss"]) != args.epochs or not np.isfinite(history["loss"]).all():
        raise RuntimeError("The MedicAI arm did not complete the scheduled finite training epochs.")
    if (report["training_batches"], report["validation_batches"]) != (
        args.epochs * args.train_steps,
        args.epochs * args.val_steps,
    ):
        raise RuntimeError("The MedicAI arm did not consume the scheduled batch counts.")
    if args.diagnose_jax_steps and len(report["jax_training_step_probe"]) != min(
        args.diagnose_jax_steps, report["training_batches"]
    ):
        raise RuntimeError("The JAX training-step probe did not record the requested steps.")
    if args.trace_jax_fit:
        for phase, steps in (("training", args.train_steps), ("validation", args.val_steps)):
            observed = [
                (step.get("epoch"), step.get("batch"), step["batches_read"])
                for step in report[f"jax_{phase}_step_probe"]
            ]
            expected = [
                (epoch + 1, batch + 1, 1) for epoch in range(args.epochs) for batch in range(steps)
            ]
            if observed != expected:
                raise RuntimeError(f"The JAX {phase} trace did not match the fit batch schedule.")
            if loader_probe:
                records = report[f"jax_{phase}_step_probe"]
                summary = summarize_loader_steps(records)
                report.setdefault("loader_stage_trace", {})[phase] = summary
                if (
                    summary["step_reads"] != len(expected)
                    or summary["adapter_reads"] != summary["matched_producers"]
                    or summary["adapter_reads"] != summary["staging_calls"]
                    or not summary["adapter_reads"]
                ):
                    raise RuntimeError(f"The {phase} loader trace did not match sampled batches.")
                if args.loader_stages.startswith("aug_") and phase == "training":
                    expected_patches = summary["matched_producers"] * args.batch_size
                    if (
                        summary["augmented_patches"] != expected_patches
                        or summary["numpy_conversion_calls"] != 2 * expected_patches
                    ):
                        raise RuntimeError(
                            "The loader trace did not match augmented patch outputs."
                        )
    (run_path,) = pipeline.output_path.rglob("training_run.json")
    run = _read_json(run_path)
    metadata = run["run_metadata"]
    if (
        metadata["batch_size"] != args.batch_size
        or {"train": metadata["fold_train_cases"], "val": metadata["fold_validation_cases"]}
        != splits[args.fold]
    ):
        raise RuntimeError("The MedicAI trainer did not load the paired batch size and split.")
    if run["network_config"]["patch_size"] != report["effective_geometry"]["patch_size"]:
        raise RuntimeError("The MedicAI trainer did not use the planned patch size.")
    report.update(
        implementation_version=version("medicai"),
        backend=backend,
        backend_version=runtime_version,
        keras_version=keras.__version__,
        jit_compile=jit_compile,
    )
    model = pipeline._compiled_trainer.model
    report["highest_decoder_stage"] = len(model.decoder_blocks) - 1
    report["padded_decoder_stages"] = [
        index for index, block in enumerate(model.decoder_blocks) if block.jax_padded_upsampling
    ]
    if batch_trace is not None:
        report["batch_digests"] = batch_trace.digests
    report["architecture_audit"] = _audit_plain_unet(
        model._filter_schedule,
        model.conv_kernel_sizes,
        [(1, 1, 1), *model.pool_op_kernel_sizes],
        model.n_input_channels,
        model.n_classes,
        conv_bias=model.stem.conv1.conv.use_bias,
        affine_norm=model.stem.conv1.affine_norm,
    )
    report["architecture_audit"]["matches_model_count"] = (
        report["architecture_audit"]["accounted_parameters"] == report["model_parameters"]
    )
    if getattr(args, "training_only", False):
        return None
    _write_json(work / "fit.json", report)
    from medicai.trainers.nnunet.inference import evaluation

    prediction_times = _FitTimings()
    with (
        patch.object(
            pipeline,
            "_load_fold_model",
            prediction_times.wrap("checkpoint_load", pipeline._load_fold_model),
        ),
        patch.object(
            evaluation,
            "prepare_volume",
            prediction_times.wrap("input_preparation", evaluation.prepare_volume),
        ),
        patch.object(
            evaluation,
            "predict_volume",
            prediction_times.wrap("sliding_window", evaluation.predict_volume),
        ),
        patch.object(
            evaluation,
            "export_prediction",
            prediction_times.wrap("restore_and_export", evaluation.export_prediction),
        ),
    ):
        start = perf_counter()
        result = pipeline.evaluate(fold=args.fold, output_path=work / "predictions", tta=[])
        if backend == "torch":
            torch.cuda.synchronize()
        _record_prediction_timing(report, prediction_times, perf_counter() - start)
    if result["source_provenance"] != "verified" or sorted(
        case["case_id"] for case in result["metric_per_case"]
    ) != sorted(splits[args.fold]["val"]):
        raise RuntimeError("The MedicAI holdout source or split verification did not complete.")
    return result


def _score_case(reference_path: str, prediction_path: Path, *, upstream: bool) -> dict:
    reference, prediction = nib.load(reference_path), nib.load(prediction_path)
    if reference.shape != prediction.shape or not np.allclose(
        reference.affine, prediction.affine, atol=1e-4
    ):
        raise ValueError(f"Prediction geometry differs from the source: {prediction_path}.")
    truth, predicted = np.asanyarray(reference.dataobj), np.asanyarray(prediction.dataobj)
    allowed = [0, 1, 2, 4]
    if (
        not np.isin(truth, allowed).all()
        or not np.isin(predicted, range(4) if upstream else allowed).all()
    ):
        raise ValueError(f"Unexpected BraTS label IDs in {reference_path} or {prediction_path}.")
    if upstream:
        predicted = _FROM_UPSTREAM[predicted.astype(np.intp)]
    scores = {}
    for name, ids in _REGIONS.items():
        target, output = np.isin(truth, ids), np.isin(predicted, ids)
        overlap = int(np.count_nonzero(target & output))
        reference_voxels = int(np.count_nonzero(target))
        predicted_voxels = int(np.count_nonzero(output))
        mass = reference_voxels + predicted_voxels
        scores[name] = {
            "Dice": 2 * overlap / mass if mass else None,
            "IoU": overlap / (mass - overlap) if mass else None,
            "reference_voxels": reference_voxels,
            "predicted_voxels": predicted_voxels,
            "intersection_voxels": overlap,
        }
    return scores


def _score_means(scores: dict) -> tuple[dict, dict]:
    regional = {region: {} for region in _REGIONS}
    foreground = {}
    for metric in ("Dice", "IoU"):
        for region in regional:
            values = [
                case[region][metric] for case in scores.values() if case[region][metric] is not None
            ]
            regional[region][metric] = float(np.mean(values)) if values else None
        means = [region[metric] for region in regional.values() if region[metric] is not None]
        foreground[metric] = float(np.mean(means)) if means else None
    return regional, foreground


def _compare(work: Path, cases: dict, split: dict, *, fold: int = 0) -> dict:
    arms = {name: _read_json(work / name / "fit.json") for name in ("upstream", "medicai")}
    one, two = arms.values()
    for key in (*_CONTROLS, "precision", "mirroring"):
        if one[key] != two[key]:
            raise ValueError(f"The comparison arms do not share {key}.")
    if (
        one["fold"] != fold
        or one["split"] != split
        or any(one["gpu"][key] != two["gpu"][key] for key in ("name", "total_bytes"))
    ):
        raise ValueError("The arms must use the designated holdout and the same GPU model.")
    if one.get("requested_patch_size") != two.get("requested_patch_size"):
        raise ValueError("The comparison arms do not share the requested patch size.")
    requested = one.get("requested_patch_size")
    geometry = one.get("effective_geometry")
    same_geometry = None if geometry is None else geometry == two.get("effective_geometry")
    if requested is not None and (
        not same_geometry or geometry.get("patch_size") != requested or not geometry.get("spacing")
    ):
        raise ValueError(
            "The requested matched geometry requires the same effective patch and spacing."
        )
    for name, arm in arms.items():
        if not 0 < arm["optimizer_updates"] <= arm["epochs"] * arm["train_steps"]:
            raise ValueError(f"Unexpected optimizer update count for {name}.")
        if "fit_phases" in arm:
            expected_counts = {
                "before_first_epoch": 1,
                "training_batch_interval": arm["epochs"] * arm["train_steps"],
                "validation_batch_interval": arm["epochs"] * arm["val_steps"],
                "validation_epoch": arm["epochs"],
            }
            phases = arm["fit_phases"]
            if any(
                phases.get(phase, {}).get("count") != count
                for phase, count in expected_counts.items()
            ) or not phases.get("checkpoint_save"):
                raise ValueError(f"Incomplete fit timings for {name}.")
        scores = {
            case: _score_case(
                cases[case]["label"],
                work / name / "predictions" / f"{case}.nii.gz",
                upstream=name == "upstream",
            )
            for case in split["val"]
        }
        arm["source_scores"] = scores
        arm["regional_mean"], arm["foreground_mean"] = _score_means(scores)
    return {
        "arms": arms,
        "same_optimizer_updates": one["optimizer_updates"] == two["optimizer_updates"],
        "same_effective_geometry": same_geometry,
        "scope": "One bounded pilot, not evidence of quality or memory parity.",
    }


def _summarize_study(folds: dict) -> dict:
    """Score each unique holdout once and report the paired per-case Dice delta."""
    by_arm = {"upstream": {}, "medicai": {}}
    for comparison in folds.values():
        arms = comparison["arms"]
        if set(arms["upstream"]["source_scores"]) != set(arms["medicai"]["source_scores"]):
            raise ValueError("A fold's implementations must score the same cases.")
        for name, scores in by_arm.items():
            additions = arms[name]["source_scores"]
            if scores.keys() & additions.keys():
                raise ValueError("Paired study holdouts must be disjoint.")
            scores.update(additions)

    summary = {}
    for name, scores in by_arm.items():
        regions, foreground = _score_means(scores)
        pooled = {}
        for region in _REGIONS:
            counts = {
                key: sum(case[region][key] for case in scores.values())
                for key in ("reference_voxels", "predicted_voxels", "intersection_voxels")
            }
            correct = counts["intersection_voxels"]
            predicted = counts["predicted_voxels"]
            reference = counts["reference_voxels"]
            pooled[region] = {
                **counts,
                "false_positive_voxels": predicted - correct,
                "false_negative_voxels": reference - correct,
                "precision": correct / predicted if predicted else None,
                "recall": correct / reference if reference else None,
            }
        summary[name] = {
            "regional_mean": regions,
            "foreground_mean": foreground,
            "pooled_region_counts": pooled,
        }
    deltas = {}
    for case, reference in by_arm["upstream"].items():
        target = by_arm["medicai"][case]
        deltas[case] = {
            region: (
                target[region]["Dice"] - reference[region]["Dice"]
                if target[region]["Dice"] is not None and reference[region]["Dice"] is not None
                else None
            )
            for region in _REGIONS
        }
    region_deltas = {}
    for region in _REGIONS:
        paired = [case[region] for case in deltas.values() if case[region] is not None]
        region_deltas[region] = {
            "comparable_cases": len(paired),
            "medicai_higher": sum(delta > 0 for delta in paired),
            "medicai_lower": sum(delta < 0 for delta in paired),
            "tied": sum(delta == 0 for delta in paired),
            "median_dice_delta": median(paired) if paired else None,
        }
    return {
        "case_ids": sorted(by_arm["upstream"]),
        "arms": summary,
        "medicai_minus_upstream_dice_by_case": deltas,
        "paired_regional_dice": region_deltas,
        "same_optimizer_updates_on_all_folds": all(
            comparison["same_optimizer_updates"] for comparison in folds.values()
        ),
    }


def _run_study(args: argparse.Namespace, root: Path, cases: dict, splits: list[dict]) -> None:
    import sys

    root.mkdir(parents=True)
    cache = root / "jax-cache"
    cache.mkdir(mode=0o700)
    output = args.output or root / "paired_brats_study.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    folds = {}
    result = {
        "folds": folds,
        "settings": {
            "case_count": len(cases),
            "folds": list(args.study_folds),
            "holdout_count": sum(len(splits[fold]["val"]) for fold in args.study_folds),
            "patch_size": args.patch_size,
            "seed": args.seed,
            "scheduled_updates_per_fit": args.epochs * args.train_steps,
        },
        "scope": "Short, matched-geometry comparison, not matched research recipes or convergence.",
    }
    for fold in args.study_folds:
        work = root / f"fold_{fold}"
        for name in ("upstream", "medicai"):
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
            if name == "medicai":
                env.update(
                    KERAS_BACKEND="jax",
                    XLA_PYTHON_CLIENT_PREALLOCATE="false",
                    JAX_ENABLE_COMPILATION_CACHE="true",
                    JAX_COMPILATION_CACHE_DIR=str(cache),
                    JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="1",
                )
            command = [
                sys.executable,
                "-m",
                "benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats",
                name,
                "--dataset-root",
                str(args.dataset_root),
                "--work-dir",
                str(work),
                "--fold",
                str(fold),
                "--cases",
                str(args.cases),
                "--epochs",
                str(args.epochs),
                "--train-steps",
                str(args.train_steps),
                "--val-steps",
                str(args.val_steps),
                "--batch-size",
                str(args.batch_size),
                "--seed",
                str(args.seed),
                "--patch-size",
                *map(str, args.patch_size),
            ]
            if name == "medicai":
                command += ["--diagnose-jax-steps", "4"]
            log = output.parent / f"paired_fold_{fold}_{name}.log"
            print(f"Starting fold {fold}: {name}; see {log}", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                subprocess.run(
                    command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True
                )
        comparison = _compare(work, cases, splits[fold], fold=fold)
        if not all(
            arm["architecture_audit"]["matches_model_count"] for arm in comparison["arms"].values()
        ):
            raise RuntimeError(f"Architecture audit did not match the model count in fold {fold}.")
        folds[str(fold)] = comparison
        result["summary"] = _summarize_study(folds)
        _write_json(output, result)


def main() -> None:
    """Run each arm in a fresh GPU process, then compare their source-space outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("upstream", "medicai", "compare", "study"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--patch-size", type=int, nargs=3, metavar=("D", "H", "W"))
    parser.add_argument("--train-steps", type=int, default=32)
    parser.add_argument("--val-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--fold", type=int, choices=range(4), default=0)
    parser.add_argument("--study-folds", nargs="+", type=int, choices=range(4), default=[0, 1])
    parser.add_argument("--diagnose-jax-steps", type=int, default=0)
    parser.add_argument("--trace-jax-fit", action="store_true")
    parser.add_argument("--full-grid-reference", action="store_true")
    parser.add_argument("--shared-neighbor-vote", action="store_true")
    parser.add_argument(
        "--loader-stages", choices=("async", "sync", "aug_async", "aug_ready", "aug_substages")
    )
    parser.add_argument("--audit-initial-weights", action="store_true")
    parser.add_argument(
        "--train-reader-threads",
        type=int,
        choices=(2, 4),
        help="Set only the training Grain reader count for the benchmark.",
    )
    parser.add_argument(
        "--train-prefetch-buffer",
        type=int,
        choices=(16, 500),
        help="Set only the training Grain prefetch buffer size for the benchmark.",
    )
    parser.add_argument(
        "--profile-warm-every",
        type=int,
        default=0,
        help="Synchronously time every Nth JAX training batch after epoch one.",
    )
    parser.add_argument(
        "--trace-warm-loader",
        action="store_true",
        help="Attribute later JAX training batches to loader stages without added device fences.",
    )
    parser.add_argument(
        "--warm-augmentation-readiness",
        choices=("exit", "chains"),
        help="Wait for CPU augmentation at its exit or after each chain in a warm loader trace.",
    )
    parser.add_argument(
        "--audit-validation-cache",
        action="store_true",
        help="Log the first JAX patch-validation executable.",
    )
    parser.add_argument(
        "--audit-first-batch",
        action="store_true",
        help="Hash the first batch consumed by the JAX step probe.",
    )
    parser.add_argument(
        "--training-only", action="store_true", help="Skip full-volume holdout inference after fit."
    )
    decoder = parser.add_mutually_exclusive_group()
    decoder.add_argument(
        "--medicai-jax-padding", action="store_true", help="Opt in to padded JAX decoder training."
    )
    decoder.add_argument(
        "--medicai-jax-shuffle",
        action="store_true",
        help="Use the benchmark-only JAX decoder projection and shuffle.",
    )
    decoder.add_argument(
        "--medicai-jax-shuffle-all",
        action="store_true",
        help="Include the highest-resolution stage in benchmark-only shuffle.",
    )
    parser.add_argument(
        "--upstream-mode",
        choices=("legacy_eager", "cuda_eager", "cuda_default"),
        default="legacy_eager",
        help="Opt into the upstream CLI's CUDA settings for this benchmark.",
    )
    args = parser.parse_args()
    if args.training_only and args.stage not in ("upstream", "medicai"):
        parser.error("--training-only requires a single training stage.")
    decoder_override = (
        "shuffle_all"
        if args.medicai_jax_shuffle_all
        else (
            "shuffle"
            if args.medicai_jax_shuffle
            else "padded" if args.medicai_jax_padding else None
        )
    )
    if decoder_override and args.stage != "medicai":
        parser.error("JAX decoder overrides only apply to the medicai stage.")
    if args.medicai_jax_shuffle_all and not args.training_only:
        parser.error("All-stage shuffle requires --training-only.")
    if args.audit_validation_cache and args.stage != "medicai":
        parser.error("--audit-validation-cache only applies to the medicai stage.")
    if args.shared_neighbor_vote and (
        args.stage != "medicai" or not args.training_only or args.full_grid_reference
    ):
        parser.error("--shared-neighbor-vote requires live center-output MedicAI training.")
    if (args.train_reader_threads is not None or args.train_prefetch_buffer is not None) and (
        args.stage != "medicai" or not args.training_only
    ):
        parser.error("Grain reader overrides require the medicai stage and --training-only.")
    if args.stage != "upstream" and args.upstream_mode != "legacy_eager":
        parser.error("--upstream-mode only applies to the upstream stage.")
    if args.cases < 4 or min(args.epochs, args.batch_size, args.train_steps, args.val_steps) < 1:
        parser.error("Use at least four cases and a positive training budget.")
    if args.diagnose_jax_steps < 0:
        parser.error("--diagnose-jax-steps must be nonnegative.")
    if args.loader_stages:
        args.trace_jax_fit = True
    if (args.trace_jax_fit or args.full_grid_reference) and args.stage != "medicai":
        parser.error("JAX traces and the full-grid reference require MedicAI.")
    if args.stage == "study" and (
        args.patch_size is None or len(args.study_folds) != len(set(args.study_folds))
    ):
        parser.error("A study requires explicit matched geometry and distinct folds.")
    if args.trace_jax_fit:
        args.diagnose_jax_steps = args.epochs * args.train_steps
    if args.profile_warm_every and (
        args.stage != "medicai"
        or args.trace_jax_fit
        or args.epochs < 2
        or not 1 <= args.profile_warm_every <= args.train_steps
        or args.diagnose_jax_steps > 1
    ):
        parser.error(
            "Warm profiling requires a MedicAI fit with later epochs and no full-step trace."
        )
    if args.trace_warm_loader and (
        args.stage != "medicai"
        or args.trace_jax_fit
        or args.profile_warm_every
        or args.epochs < 2
        or args.diagnose_jax_steps > 1
    ):
        parser.error("Warm loader tracing requires a MedicAI fit and no other warm step probe.")
    if args.warm_augmentation_readiness and not args.trace_warm_loader:
        parser.error("--warm-augmentation-readiness requires --trace-warm-loader.")
    if args.audit_first_batch and (args.stage != "medicai" or not args.diagnose_jax_steps):
        parser.error("--audit-first-batch requires the MedicAI JAX training-step probe.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    cases = _find_cases(args.dataset_root.resolve(), args.cases)
    splits = _folds(list(cases))
    root = args.work_dir.resolve()
    if args.stage == "compare":
        _write_json(
            args.output or root / "paired_brats.json",
            _compare(root, cases, splits[args.fold], fold=args.fold),
        )
        return
    if args.stage == "study":
        _run_study(args, root, cases, splits)
        return
    work = root / args.stage
    work.mkdir(parents=True)
    report = {
        "fold": args.fold,
        "split": splits[args.fold],
        "configuration": _CONFIG,
        "precision": "mixed_float16",
        "mirroring": False,
        "requested_patch_size": args.patch_size,
        **{key: getattr(args, key) for key in _CONTROLS[3:]},
    }
    if args.stage == "upstream":
        _run_upstream(args, work, cases, splits, report)
    elif decoder_override:
        import keras

        from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_padded_fit import (
            _decoder_implementation,
            _recipe,
        )

        if keras.config.backend() != "jax":
            parser.error("JAX decoder overrides require KERAS_BACKEND=jax.")
        report["decoder_operator"] = decoder_override
        with _decoder_implementation(decoder_override):
            _run_medicai(
                args,
                work,
                cases,
                splits,
                report,
                trainer=_recipe(True, include_highest=decoder_override == "shuffle_all"),
            )
    else:
        report["decoder_operator"] = "native"
        _run_medicai(args, work, cases, splits, report)
    _write_json(work / "fit.json", report)


if __name__ == "__main__":
    main()
