"""Compare upstream CUDA with MedicAI JAX and Torch workflow timing on BraTS."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_loader_stages import (
    summarize_loader_steps,
    summarize_producers,
)
from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_compile_comparison import (
    _arm_env,
    _producer_key,
    _reused_executable,
    _staged_producers,
    _step_log,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _CONTROLS,
    _find_cases,
    _read_json,
    _score_case,
    _score_means,
    _write_json,
)

_ARMS = ("jax_seed", "upstream_compiled", "jax_reused", "upstream_eager", "jax_cold")
_LONG_ARMS = (
    "upstream_compiled",
    "upstream_eager",
    "medicai_torch",
    "jax_seed",
    "jax_reused",
    "jax_padded_seed",
    "jax_padded_reused",
)
_DECODER_PAIRS = {
    "native": ("jax_seed", "jax_reused"),
    "padded": ("jax_padded_seed", "jax_padded_reused"),
    "shuffle": ("jax_shuffle_seed", "jax_shuffle_reused"),
    "shuffle_all": ("jax_shuffle_all_seed", "jax_shuffle_all_reused"),
}
_DECODER_LIVE_OPERATORS = ("native", "padded", "shuffle")
_HIGHEST_LIVE_OPERATORS = ("shuffle", "shuffle_all")
_DECODER_LIVE_ARMS = tuple(
    arm for operator in _DECODER_LIVE_OPERATORS for arm in _DECODER_PAIRS[operator]
)
_HIGHEST_LIVE_ARMS = (
    *(arm for operator in _HIGHEST_LIVE_OPERATORS for arm in _DECODER_PAIRS[operator]),
    "upstream_compiled",
)
_SEEDS = {seed for seed, _ in _DECODER_PAIRS.values()}
_TORCH_TRAINING_ARMS = ("medicai_torch", "upstream_eager", "upstream_compiled")
_PROFILE_TARGETS = {operator: f"jax_{operator}_profiled" for operator in _HIGHEST_LIVE_OPERATORS}
_WARM_PROFILE_EVERY = 4
_PROFILE_LIVE_ARMS = (
    "jax_shuffle_seed",
    "jax_shuffle_all_seed",
    "jax_shuffle_reused",
    "jax_shuffle_all_reused",
    "jax_shuffle_all_profiled",
    "jax_shuffle_profiled",
)
_LOADER_TARGETS = {operator: f"jax_{operator}_loader_trace" for operator in _HIGHEST_LIVE_OPERATORS}
_LOADER_LIVE_ARMS = (
    *_PROFILE_LIVE_ARMS[:4],
    "jax_shuffle_all_loader_trace",
    "jax_shuffle_loader_trace",
)
_READER_SEED = _DECODER_PAIRS["shuffle_all"][0]
_READER_CONTROLS = {
    "4": (_READER_SEED, "jax_shuffle_all_reused"),
    "2": (_READER_SEED, "jax_shuffle_all_threads2"),
}
_READER_TRACES = {"4": _LOADER_TARGETS["shuffle_all"], "2": "jax_shuffle_all_threads2_trace"}
_READER_ARMS = (
    _READER_SEED,
    _READER_CONTROLS["4"][1],
    _READER_CONTROLS["2"][1],
    _READER_TRACES["2"],
    _READER_TRACES["4"],
)
_PREFETCH_CONTROLS = {
    "500": _READER_CONTROLS["4"],
    "16": (_READER_SEED, "jax_shuffle_all_prefetch16"),
}
_PREFETCH_TRACES = {"500": _READER_TRACES["4"], "16": "jax_shuffle_all_prefetch16_trace"}
_PREFETCH_ARMS = (
    _READER_SEED,
    _PREFETCH_CONTROLS["500"][1],
    _PREFETCH_CONTROLS["16"][1],
    _PREFETCH_TRACES["16"],
    _PREFETCH_TRACES["500"],
)
_PRODUCER_TARGETS = {
    "async": _LOADER_TARGETS["shuffle_all"],
    "exit": "jax_shuffle_all_augmentation_exit",
    "chains": "jax_shuffle_all_augmentation_chains",
}
_PRODUCER_ARMS = (*_DECODER_PAIRS["shuffle_all"], *_PRODUCER_TARGETS.values())
_PRODUCER_WAITS = {_PRODUCER_TARGETS[mode]: mode for mode in ("exit", "chains")}


def _run_arm(
    name: str,
    dataset: Path,
    work: Path,
    output: Path,
    cases: dict,
    *,
    epochs: int = 3,
    training_only: bool = False,
    audit_first_batch: bool = False,
    audit_validation_cache: bool = False,
    profile_warm_every: int = 0,
    trace_warm_loader: bool = False,
    train_reader_threads: int | None = None,
    train_prefetch_buffer: int | None = None,
    warm_augmentation_readiness: str | None = None,
    shared_neighbor_vote: bool = False,
) -> dict:
    upstream = name.startswith("upstream_")
    jax = name.startswith("jax_")
    padded = name.startswith("jax_padded_")
    shuffle = name.startswith("jax_shuffle_")
    shuffle_all = name.startswith("jax_shuffle_all_")
    engine = "upstream" if upstream else "medicai"
    fold = 0 if name in _SEEDS else 1
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONHASHSEED": "0"}
    with TemporaryDirectory(prefix=f"{name}-", dir=work) as scratch:
        root = Path(scratch)
        command = [
            sys.executable,
            "-m",
            "benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats",
            engine,
            "--work-dir",
            str(root),
            "--dataset-root",
            str(dataset),
            "--fold",
            str(fold),
            "--cases",
            "12",
            "--seed",
            "19",
            "--epochs",
            str(epochs),
            "--train-steps",
            "32",
            "--val-steps",
            "4",
            "--batch-size",
            "2",
            "--patch-size",
            "128",
            "128",
            "128",
        ]
        if upstream:
            env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor")
            mode = "cuda_default" if name == "upstream_compiled" else "cuda_eager"
            command += ["--upstream-mode", mode]
        elif jax:
            if shuffle_all:
                cache_name = "shuffle-all-cache"
            else:
                cache_name = (
                    "shuffle-cache" if shuffle else "padded-cache" if padded else "shared-cache"
                )
            cache = work / ("cold-cache" if name == "jax_cold" else cache_name)
            cache_arm = "seed_fold0" if name in _SEEDS else "cached_fold1"
            env = _arm_env(env, "cold_fold1" if name == "jax_cold" else cache_arm, cache)
            command += ["--audit-initial-weights", "--diagnose-jax-steps", "1"]
            if padded:
                command.append("--medicai-jax-padding")
            if shuffle_all:
                command.append("--medicai-jax-shuffle-all")
            elif shuffle:
                command.append("--medicai-jax-shuffle")
            if audit_first_batch:
                command.append("--audit-first-batch")
            if audit_validation_cache:
                command.append("--audit-validation-cache")
            if profile_warm_every:
                command += ["--profile-warm-every", str(profile_warm_every)]
            if trace_warm_loader:
                command.append("--trace-warm-loader")
            if warm_augmentation_readiness is not None:
                command += ["--warm-augmentation-readiness", warm_augmentation_readiness]
            if shared_neighbor_vote:
                command.append("--shared-neighbor-vote")
            if train_reader_threads is not None:
                command += ["--train-reader-threads", str(train_reader_threads)]
            if train_prefetch_buffer is not None:
                command += ["--train-prefetch-buffer", str(train_prefetch_buffer)]
        else:
            env["KERAS_BACKEND"] = "torch"
        if training_only:
            command.append("--training-only")

        logfile = output / f"{name}.log"
        print(f"Starting {name}, fold {fold}", flush=True)
        start = perf_counter()
        with logfile.open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        report = {"returncode": proc.returncode, "process_seconds": perf_counter() - start}
        path = root / engine / "fit.json"
        if path.exists():
            report["fit"] = _read_json(path)
        if jax:
            text = logfile.read_text(encoding="utf-8", errors="replace")
            report["train_cache"] = _step_log(text, "train_step")
            if audit_validation_cache:
                report["validation_cache"] = _step_log(text, "test_step")
        if proc.returncode == 0 and not training_only:
            predictions = path.parent / "predictions"
            scores = {
                case: _score_case(
                    cases[case]["label"], predictions / f"{case}.nii.gz", upstream=upstream
                )
                for case in report["fit"]["split"]["val"]
            }
            report["region_mean"], report["foreground_mean"] = _score_means(scores)
        return report


def _summarize(arms: dict) -> dict:
    target = {
        name: arm for name, arm in arms.items() if name not in _SEEDS and arm["returncode"] == 0
    }
    if not target:
        return {"timings": {}, "cross_fold_cache_reuse_verified": False}
    baseline = next(iter(target.values()))["fit"]
    timings = {}
    for name, arm in target.items():
        fit = arm["fit"]
        for key in (*_CONTROLS, "precision", "effective_geometry", "mirroring"):
            if fit[key] != baseline[key]:
                raise ValueError(f"Unmatched {key}: {name}.")
        for key in ("name", "total_bytes"):
            if fit["gpu"][key] != baseline["gpu"][key]:
                raise ValueError(f"Unmatched GPU {key}: {name}.")
        if not 0 < fit["optimizer_updates"] <= fit["epochs"] * fit["train_steps"]:
            raise ValueError(f"Invalid update count: {name}.")
        phases = fit["fit_phases"]
        epochs = phases["training_epoch_batches"]
        if len(epochs) != fit["epochs"] or any(e["count"] != fit["train_steps"] for e in epochs):
            raise ValueError(f"Unmatched training batch schedule: {name}.")
        if phases["validation_batch_interval"]["count"] != fit["epochs"] * fit["val_steps"]:
            raise ValueError(f"Unmatched validation batch schedule: {name}.")
        timings[name] = {
            "preparation_seconds": fit["preparation_seconds"],
            "before_first_epoch_seconds": phases["before_first_epoch"]["total_seconds"],
            "first_training_batch_seconds": phases["training_batch_interval"]["first_seconds"],
            "training_epochs": epochs,
            "patch_validation_seconds": phases["validation_epoch"]["total_seconds"],
            "fit_seconds": fit["fit_seconds"],
            "process_seconds": arm["process_seconds"],
            "optimizer_updates": fit["optimizer_updates"],
        }
        if "prediction_seconds" in fit:
            timings[name]["holdout_prediction_export_seconds"] = fit["prediction_seconds"]
        if "prediction_phases" in fit:
            timings[name]["prediction_phases"] = fit["prediction_phases"]
            timings[name]["prediction_other_seconds"] = fit["prediction_other_seconds"]
        if name == "medicai_torch" and (fit["backend"] != "torch" or fit["jit_compile"]):
            raise ValueError("The MedicAI Torch arm must use the eager Torch backend.")
        if "padded_decoder_stages" in fit and bool(fit["padded_decoder_stages"]) != (
            name
            in (
                "jax_padded_reused",
                "jax_shuffle_reused",
                "jax_shuffle_all_reused",
                *_PROFILE_TARGETS.values(),
                *_LOADER_TARGETS.values(),
                *_READER_ARMS[1:],
                *_PREFETCH_ARMS[1:],
                *_PRODUCER_ARMS[1:],
                "jax_shuffle_all_shared_vote",
                "jax_shuffle_all_shared_vote_trace",
            )
        ):
            raise ValueError(f"Unexpected decoder path: {name}.")
    if {"jax_cold", "jax_reused"} <= target.keys():
        if (
            target["jax_cold"]["fit"]["initial_weights_sha256"]
            != target["jax_reused"]["fit"]["initial_weights_sha256"]
        ):
            raise ValueError("Cold and reused target fits must start with the same weights.")

    def verified(seed_name, target_name, cache="train_cache"):
        seed, reused = arms.get(seed_name), target.get(target_name)
        return bool(
            seed
            and reused
            and seed["returncode"] == 0
            and seed["fit"]["fold"] != reused["fit"]["fold"]
            and cache in seed
            and cache in reused
            and _reused_executable(seed[cache], reused[cache])
        )

    summary = {
        "timings": timings,
        "cross_fold_cache_reuse_verified": verified("jax_seed", "jax_reused"),
    }
    for operator, (seed, target_name) in _DECODER_PAIRS.items():
        if operator != "native" and target_name in arms:
            summary[f"{operator}_cache_reuse_verified"] = verified(seed, target_name)
        if "validation_cache" in arms.get(target_name, {}):
            summary.setdefault("validation_cache_reuse_verified", {})[operator] = verified(
                seed, target_name, "validation_cache"
            )
    if {"jax_reused", "jax_padded_reused"} <= target.keys():
        if (
            target["jax_reused"]["fit"]["initial_weights_sha256"]
            != target["jax_padded_reused"]["fit"]["initial_weights_sha256"]
        ):
            raise ValueError("Native and padded JAX fits must start with the same weights.")
    return summary


def _validate_decoder_live(arms: dict, summary: dict, *, operators=_DECODER_LIVE_OPERATORS) -> None:
    baseline = arms[_DECODER_PAIRS[operators[0]][1]]["fit"]
    shared = (
        "initial_weights_sha256",
        "first_training_batch_digests",
        "model_parameters",
        "backend_version",
        "keras_version",
    )
    for operator in operators:
        _, target = _DECODER_PAIRS[operator]
        flag = (
            "cross_fold_cache_reuse_verified"
            if operator == "native"
            else f"{operator}_cache_reuse_verified"
        )
        if not summary[flag]:
            raise ValueError(f"Training cache reuse was not verified for {operator}.")
        fit = arms[target]["fit"]
        if fit["decoder_operator"] != operator or fit["backend"] != "jax" or not fit["jit_compile"]:
            raise ValueError(f"Unexpected training implementation for {operator}.")
        if not fit["center_output_enabled"] or "prediction_seconds" in fit:
            raise ValueError(f"Expected normal live augmentation and training only for {operator}.")
        for key in shared:
            if not baseline.get(key) or fit.get(key) != baseline[key]:
                raise ValueError(f"Unmatched {key}: {operator}.")
    lower = arms["jax_shuffle_reused"]["fit"]
    stages = lower["padded_decoder_stages"]
    if "shuffle_all" in operators:
        for operator in operators:
            if not summary.get("validation_cache_reuse_verified", {}).get(operator):
                raise ValueError(f"Patch-validation cache reuse was not verified for {operator}.")
        all_stages = arms["jax_shuffle_all_reused"]["fit"]
        highest = lower["highest_decoder_stage"]
        if (
            not stages
            or highest in stages
            or all_stages["highest_decoder_stage"] != highest
            or all_stages["padded_decoder_stages"] != [*stages, highest]
        ):
            raise ValueError("All-stage shuffle must add exactly the highest decoder stage.")
    elif not stages or stages != arms["jax_padded_reused"]["fit"]["padded_decoder_stages"]:
        raise ValueError("Padding and shuffle must operate on the same decoder stages.")


def _validate_warm_target(seed: dict, control: dict, traced: dict, name: str) -> None:
    for cache in ("train_cache", "validation_cache"):
        if not _reused_executable(seed[cache], traced[cache]):
            raise ValueError(f"{name} did not reuse {cache}.")
    fit = traced["fit"]
    for field in (
        "decoder_operator",
        "initial_weights_sha256",
        "first_training_batch_digests",
        "padded_decoder_stages",
        "center_output_enabled",
        "jit_compile",
        "backend_version",
        "keras_version",
    ):
        if fit[field] != control["fit"][field]:
            raise ValueError(f"Unmatched {field} for {name}.")
    if "prediction_seconds" in fit or not fit["center_output_enabled"]:
        raise ValueError(f"Expected training only with live augmentation: {name}.")


def _matched_warm_rows(
    arms: dict, pair: tuple[str, str], name: str, key: str, stride: int
) -> list[dict]:
    seed, control = (arms[arm] for arm in pair)
    _validate_warm_target(seed, control, arms[name], name)
    fit = arms[name]["fit"]
    rows = fit[key]
    expected = [
        (epoch, batch, 1)
        for epoch in range(2, fit["epochs"] + 1)
        for batch in range(stride, fit["train_steps"] + 1, stride)
    ]
    if [(r["epoch"], r["batch"], r["batches_read"]) for r in rows] != expected:
        raise ValueError(f"The warm step samples don't match the schedule for {name}.")
    return rows


def _summarize_warm_profiles(arms: dict, *, stride: int = _WARM_PROFILE_EVERY) -> dict:
    result = {}
    for operator, name in _PROFILE_TARGETS.items():
        rows = _matched_warm_rows(
            arms, _DECODER_PAIRS[operator], name, "jax_warm_step_probe", stride
        )
        durations = {
            "input_wait_seconds": [r["input_wait_seconds"] for r in rows],
            "step_excluding_input_seconds": [
                r["step_wall_seconds"] - r["input_wait_seconds"] for r in rows
            ],
            "step_wall_seconds": [r["step_wall_seconds"] for r in rows],
            "preceding_wait_seconds": [r["preceding_wait_seconds"] for r in rows],
        }
        result[operator] = {
            "sample_count": len(rows),
            "durations": {
                phase: {"mean": mean(values), "median": median(values), "max": max(values)}
                for phase, values in durations.items()
            },
        }
    return result


def _summarize_warm_loader(
    arms: dict, *, slow_seconds: float = 0.25, targets=_LOADER_TARGETS, controls=_DECODER_PAIRS
) -> dict:
    result = {}
    baseline_keys = None
    for operator, name in targets.items():
        rows = _matched_warm_rows(arms, controls[operator], name, "jax_warm_loader_probe", 1)
        keys = []
        fetched = []
        for row in rows:
            reads = row.get("loader_reads", ())
            if len(reads) != 1 or "preceding_wait_seconds" in row:
                raise ValueError(f"Expected one asynchronous input read per step for {name}.")
            read = reads[0]
            adapters = read["adapter_reads"]
            staging = read["device_staging_calls"]
            # Keras JAX can drain its one-batch-ahead buffer on the final step.
            if row is rows[-1] and not adapters and not staging:
                continue
            if len(adapters) != len(staging) or len(adapters) != 1 or "producer" not in adapters[0]:
                raise ValueError(f"Loader trace did not match each fetch for {name}.")
            producer = adapters[0]["producer"]
            if (
                len(producer["patches"]) != arms[name]["fit"]["batch_size"]
                or "readiness_wait_seconds" in staging[0]
            ):
                raise ValueError(f"Expected a full asynchronous loader trace for {name}.")
            keys.append((producer["batch_index"], producer["seed"]))
            fetched.append(row)
        if not fetched:
            raise ValueError(f"No matched warm loader fetches for {name}.")
        if baseline_keys is not None and keys != baseline_keys:
            raise ValueError(f"Different fetched sampler keys for {name}.")
        baseline_keys = keys
        waits = [row["input_wait_seconds"] for row in fetched]
        slow = [row for row in fetched if row["input_wait_seconds"] >= slow_seconds]
        result[operator] = {
            "consumed_batches": len(rows),
            "matched_fetches": len(fetched),
            "buffered_final_batch": len(fetched) != len(rows),
            "input_wait_seconds": {"mean": mean(waits), "median": median(waits), "max": max(waits)},
            "slow_read_threshold_seconds": slow_seconds,
            "slow_read_wait_seconds": sum(row["input_wait_seconds"] for row in slow),
            "slow_read_stages": summarize_loader_steps(slow),
            "other_read_stages": summarize_loader_steps(
                [row for row in fetched if row["input_wait_seconds"] < slow_seconds]
            ),
        }
    return result


def _reader_count(name: str) -> int:
    return 2 if name in (_READER_CONTROLS["2"][1], _READER_TRACES["2"]) else 4


def _summarize_grain_comparison(
    arms: dict, timings: dict, *, controls: dict, traces: dict, option: str
) -> dict:
    reference = arms[next(iter(controls.values()))[1]]
    reference_fit = reference["fit"]
    if reference_fit["decoder_operator"] != "shuffle_all" or reference_fit["backend"] != "jax":
        raise ValueError("The reader comparison requires the all-stage JAX shuffle decoder.")
    if not reference_fit["jit_compile"]:
        raise ValueError("The reader comparison requires JAX JIT compilation.")
    ref_options = reference_fit["grain_read_options"]
    if option == "prefetch_buffer_size" and ref_options["train"]["num_threads"] != 4:
        raise ValueError("The prefetch comparison requires four training readers.")
    for setting, (seed, control) in controls.items():
        for name in (control, traces[setting]):
            arm = arms[name]
            _validate_warm_target(arms[seed], reference, arm, name)
            fit = arm["fit"]
            options = fit["grain_read_options"]
            if options["validation"] != ref_options["validation"] or options["train"] != {
                **ref_options["train"],
                option: int(setting),
            }:
                raise ValueError(
                    f"Grain prefetch or reader settings did not match the protocol: {name}."
                )
            if (
                fit["backend"] != "jax"
                or fit["model_parameters"] != reference_fit["model_parameters"]
            ):
                raise ValueError(f"Unmatched backend or model parameter count: {name}.")
    loader = _summarize_warm_loader(arms, targets=traces, controls=controls)
    result = {}
    for setting, (_, control) in controls.items():
        result[setting] = {"loader": loader[setting]}
        for label, name in (("untraced", control), ("traced", traces[setting])):
            fit = arms[name]["fit"]
            epochs = timings[name]["training_epochs"][1:]
            result[setting][label] = {
                "warm_seconds_per_batch": sum(e["total_seconds"] for e in epochs)
                / sum(e["count"] for e in epochs),
                "peak_host_rss_bytes": fit["host_memory"]["peak_sampled_rss_bytes"],
                "peak_gpu_bytes": fit["gpu"]["peak_sampled_device_bytes"],
            }
    return result


def _summarize_reader_threads(arms: dict, timings: dict) -> dict:
    return _summarize_grain_comparison(
        arms, timings, controls=_READER_CONTROLS, traces=_READER_TRACES, option="num_threads"
    )


def _summarize_producer_readiness(arms: dict, *, slow_seconds: float = 0.25) -> dict:
    seed, control = _DECODER_PAIRS["shuffle_all"]
    control_fit = arms[control]["fit"]
    options = control_fit["grain_read_options"]
    if (
        control_fit["decoder_operator"] != "shuffle_all"
        or control_fit["backend"] != "jax"
        or not control_fit["jit_compile"]
        or options["train"]["num_threads"] != 4
    ):
        raise ValueError("Producer attribution requires cached all-stage JAX and four readers.")
    _validate_warm_target(arms[seed], arms[control], arms[control], control)
    if "jax_warm_loader_probe" in control_fit:
        raise ValueError("Producer attribution requires an untraced throughput control.")

    loader = _summarize_warm_loader(
        arms,
        slow_seconds=slow_seconds,
        targets=_PRODUCER_TARGETS,
        controls=dict.fromkeys(_PRODUCER_TARGETS, (seed, control)),
    )
    ready_fields = {
        "augmentation_readiness_seconds",
        "spatial_chain_readiness_seconds",
        "image_and_flip_chain_readiness_seconds",
    }
    expected = {"async": set(), "exit": {"augmentation_readiness_seconds"}, "chains": ready_fields}
    async_rows = arms[_PRODUCER_TARGETS["async"]]["fit"]["jax_warm_loader_probe"]
    slow_keys = {
        _producer_key(producer)
        for producer in _staged_producers(
            [row for row in async_rows if row["input_wait_seconds"] >= slow_seconds]
        )
    }
    aligned = {}
    for mode, name in _PRODUCER_TARGETS.items():
        fit = arms[name]["fit"]
        if (
            fit["backend"] != "jax"
            or fit["warm_augmentation_readiness"] != mode
            or fit["grain_read_options"] != options
        ):
            raise ValueError(f"Unmatched producer attribution settings for {name}.")
        producers = _staged_producers(fit["jax_warm_loader_probe"])
        for producer in producers:
            for patch in producer["patches"]:
                if (
                    ready_fields.intersection(patch) != expected[mode]
                    or patch.get("numpy_conversion_calls") != 2
                    or "numpy_conversion_seconds" not in patch
                    or "after_augmentation_seconds" not in patch
                    or "spatial_chain_call_seconds" not in patch
                    or "image_and_flip_chain_call_seconds" not in patch
                ):
                    raise ValueError(f"Incomplete augmentation and materialization trace: {name}.")
        aligned[mode] = summarize_producers(
            [producer for producer in producers if _producer_key(producer) in slow_keys]
        )
    return {
        "loader": loader,
        "async_slow_producer_keys": sorted(slow_keys),
        "aligned_async_slow_producers": aligned,
    }


def main() -> None:
    """Run fresh processes and save each arm before comparing speed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--long-warm",
        action="store_true",
        help="Compare six-epoch CUDA/Torch and warm native/padded JAX fits.",
    )
    modes.add_argument(
        "--torch-training",
        action="store_true",
        help="Compare the three Torch fits without running holdout inference.",
    )
    modes.add_argument(
        "--jax-decoder-live",
        action="store_true",
        help="Compare live, cached native, padded, and shuffle JAX fits without inference.",
    )
    modes.add_argument(
        "--jax-highest-live",
        action="store_true",
        help="Compare cached lower- and all-stage JAX shuffle and upstream CUDA training.",
    )
    modes.add_argument(
        "--jax-profile-live",
        action="store_true",
        help="Compare uninstrumented and sampled cached JAX shuffle fits.",
    )
    modes.add_argument(
        "--jax-trace-live-loader",
        action="store_true",
        help="Compare live cached JAX shuffle fits with and without warm loader tracing.",
    )
    modes.add_argument(
        "--jax-compare-reader-threads",
        action="store_true",
        help="Compare two and four live Grain training readers with the same cached JAX decoder.",
    )
    modes.add_argument(
        "--jax-compare-prefetch-buffer",
        action="store_true",
        help="Compare prefetch depths of 16 and 500 on the same cached JAX decoder.",
    )
    modes.add_argument(
        "--jax-profile-producer",
        action="store_true",
        help="Separate CPU augmentation readiness from NumPy conversion during warm training.",
    )
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = _find_cases(args.dataset_root, 12)
    arms = {}
    output = args.output_dir / "workflow_timing.json"
    if args.torch_training:
        names, epochs = _TORCH_TRAINING_ARMS, 6
    elif args.jax_decoder_live:
        names, epochs = _DECODER_LIVE_ARMS, 4
    elif args.jax_highest_live:
        names, epochs = _HIGHEST_LIVE_ARMS, 4
    elif args.jax_profile_live:
        names, epochs = _PROFILE_LIVE_ARMS, 4
    elif args.jax_trace_live_loader:
        names, epochs = _LOADER_LIVE_ARMS, 4
    elif args.jax_compare_reader_threads:
        names, epochs = _READER_ARMS, 4
    elif args.jax_compare_prefetch_buffer:
        names, epochs = _PREFETCH_ARMS, 4
    elif args.jax_profile_producer:
        names, epochs = _PRODUCER_ARMS, 4
    else:
        names, epochs = (_LONG_ARMS, 6) if args.long_warm else (_ARMS, 3)
    highest_live = args.jax_highest_live or args.jax_profile_live or args.jax_trace_live_loader
    audit_grain = (
        args.jax_compare_reader_threads
        or args.jax_compare_prefetch_buffer
        or args.jax_profile_producer
    )
    decoder_live = args.jax_decoder_live or highest_live or audit_grain
    loader_targets = _LOADER_TARGETS
    if args.jax_compare_reader_threads:
        loader_targets = _READER_TRACES
    elif args.jax_compare_prefetch_buffer:
        loader_targets = _PREFETCH_TRACES
    elif args.jax_profile_producer:
        loader_targets = _PRODUCER_TARGETS
    for name in names:
        jax_arm = name.startswith("jax_")
        prefetch_buffer = None
        if args.jax_compare_prefetch_buffer:
            bounded = name in (_PREFETCH_CONTROLS["16"][1], _PREFETCH_TRACES["16"])
            prefetch_buffer = 16 if bounded else 500
        arms[name] = _run_arm(
            name,
            args.dataset_root,
            args.work_dir,
            args.output_dir,
            cases,
            epochs=epochs,
            training_only=args.torch_training or decoder_live,
            audit_first_batch=decoder_live and jax_arm and name not in _SEEDS,
            audit_validation_cache=(highest_live or audit_grain) and jax_arm,
            profile_warm_every=_WARM_PROFILE_EVERY if name in _PROFILE_TARGETS.values() else 0,
            trace_warm_loader=name in loader_targets.values(),
            train_reader_threads=_reader_count(name) if audit_grain else None,
            train_prefetch_buffer=prefetch_buffer,
            warm_augmentation_readiness=_PRODUCER_WAITS.get(name),
        )
        _write_json(output, {"arms": arms})
    summary = _summarize(arms)
    _write_json(output, {"arms": arms, **summary})
    if failures := [name for name, arm in arms.items() if arm["returncode"]]:
        raise RuntimeError(f"Timing arms failed: {failures}. See {output} and the per-arm logs.")
    if args.jax_decoder_live:
        _validate_decoder_live(arms, summary)
    if highest_live:
        _validate_decoder_live(arms, summary, operators=_HIGHEST_LIVE_OPERATORS)
    if args.jax_profile_live:
        _write_json(
            output, {"arms": arms, **summary, "warm_profiles": _summarize_warm_profiles(arms)}
        )
    if args.jax_trace_live_loader:
        _write_json(output, {"arms": arms, **summary, "warm_loader": _summarize_warm_loader(arms)})
    if args.jax_compare_reader_threads:
        reader_threads = _summarize_reader_threads(arms, summary["timings"])
        _write_json(output, {"arms": arms, **summary, "reader_threads": reader_threads})
    if args.jax_compare_prefetch_buffer:
        prefetch = _summarize_grain_comparison(
            arms,
            summary["timings"],
            controls=_PREFETCH_CONTROLS,
            traces=_PREFETCH_TRACES,
            option="prefetch_buffer_size",
        )
        _write_json(output, {"arms": arms, **summary, "prefetch_buffer": prefetch})
    if args.jax_profile_producer:
        producer = _summarize_producer_readiness(arms)
        _write_json(output, {"arms": arms, **summary, "producer_readiness": producer})


if __name__ == "__main__":
    main()
