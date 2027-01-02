"""Compare the reference and shared-neighbor votes on live BraTS patch streams."""

import argparse
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import mean, median
from threading import Event, Thread
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_kernels import (
    _SLOW_INDICES,
)
from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_categorical_vote import (
    live_shared_neighbor_vote,
)
from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_loader_stages import LoaderStageProbe
from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import (
    _array_digest,
    _batch_arrays,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import (
    _find_cases,
    _folds,
    _prepare_medicai,
    _read_json,
    _write_json,
)

_SEED = 19
_FOLD = 1
_STEPS = 32
_EPOCHS = 4
_READERS = 4
_MATRIX_DECODERS = ("native", "shuffle_all")


@contextmanager
def _sample_rss():
    import psutil

    process = psutil.Process()
    baseline = process.memory_info().rss
    samples = [baseline]
    stop = Event()

    def monitor():
        while not stop.wait(0.2):
            samples.append(process.memory_info().rss)

    stats = {}
    thread = Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield stats
    finally:
        stop.set()
        thread.join()
        samples.append(process.memory_info().rss)
        stats.update(baseline_rss_bytes=baseline, peak_sampled_rss_bytes=max(samples))


def _consume(
    stream, probe, *, steps: int, epochs: int, pace: float, clock=perf_counter, wait=sleep
):
    iterator = probe._adapter(lambda: iter(stream))()
    rows = []
    try:
        for _ in range(steps * epochs):
            started = clock()
            with probe.input_read() as read:
                batch = next(iterator)
            input_wait = clock() - started
            reads = read["adapter_reads"]
            if len(reads) != 1 or "producer" not in reads[0]:
                raise RuntimeError("Did not match the delivered loader batch to a sampler key.")
            producer = reads[0]["producer"]
            del batch
            if pace:
                wait(pace)
            rows.append(
                {
                    "sampler_key": [producer["seed"], producer["batch_index"]],
                    "input_wait_seconds": input_wait,
                    "interval_seconds": clock() - started,
                }
            )
    finally:
        iterator.close()
    warm = rows[steps:]
    waits = [row["input_wait_seconds"] for row in warm]
    return {
        "batches": len(rows),
        "pace_seconds": pace,
        "warm_seconds_per_batch": mean(row["interval_seconds"] for row in warm),
        "warm_median_input_wait_seconds": median(waits),
        "warm_mean_input_wait_seconds": mean(waits),
        "warm_slow_reads": sum(value >= 0.25 for value in waits),
        "rows": rows,
    }


def _profile_loader(work: Path, *, candidate: bool, pace: float) -> dict:
    import jax
    import keras
    from grain.python import ReadOptions

    from medicai.trainers.nnunet import CrossValidationConfig, DatasetManifest, nnUNetPipeline
    from medicai.trainers.nnunet import pipeline as pipeline_module

    if keras.config.backend() != "jax" or jax.default_backend() != "cpu":
        raise ValueError(
            "The loader-only benchmark requires KERAS_BACKEND=jax and JAX_PLATFORMS=cpu."
        )
    keras.utils.set_random_seed(_SEED)
    keras.mixed_precision.set_global_policy("mixed_float16")
    pipeline = nnUNetPipeline(work)
    cases = DatasetManifest.from_json(pipeline.manifest_file).cases
    cv = CrossValidationConfig(splits=_folds([case.id for case in cases]))
    build = pipeline_module.build_pygrain_dataset
    capture = {}

    def repeat_training(sampler, **kwargs):
        capture["sampler"] = sampler
        return build(sampler, **{**kwargs, "num_epochs": _EPOCHS})

    vote_context = (
        live_shared_neighbor_vote() if candidate else nullcontext({"shared_vote_traced": False})
    )
    with vote_context as proof:
        with patch.multiple(
            pipeline_module, _DEFAULT_STEPS_PER_EPOCH=_STEPS, build_pygrain_dataset=repeat_training
        ):
            stream = pipeline.dataset(
                fold=_FOLD, cross_validation=cv, seed=_SEED, num_threads=_READERS
            )
        sampler = capture["sampler"]
        if not sampler.augmentor._uses_center_output:
            raise RuntimeError("Expected the live center-output loader.")
        probe = LoaderStageProbe()
        with _sample_rss() as memory, probe.install():
            report = _consume(stream, probe, steps=_STEPS, epochs=_EPOCHS, pace=pace)
        if proof["shared_vote_traced"] != candidate:
            raise RuntimeError(
                "The requested categorical vote path was not traced by the live stream."
            )
        digests = {
            str(index): {
                name: _array_digest(array)
                for name, array in _batch_arrays(sampler._sample_batch(index, seed=_SEED)).items()
            }
            for index in (0, *_SLOW_INDICES)
        }
    return {
        **report,
        **proof,
        "backend": f"jax-cpu {jax.__version__}",
        "variant": "shared" if candidate else "reference",
        "fold": _FOLD,
        "reader_threads": _READERS,
        "prefetch_buffer_size": ReadOptions(num_threads=_READERS).prefetch_buffer_size,
        "audit_digests": digests,
        "host_memory": memory,
    }


def _match_loader_arms(reference: dict, candidate: dict) -> None:
    for key in (
        "backend",
        "batches",
        "pace_seconds",
        "fold",
        "reader_threads",
        "prefetch_buffer_size",
    ):
        if reference[key] != candidate[key]:
            raise ValueError(f"Unmatched loader setting: {key}.")
    if reference["shared_vote_traced"] or not candidate["shared_vote_traced"]:
        raise ValueError("Expected both categorical vote paths in the loader comparison.")
    if reference["audit_digests"] != candidate["audit_digests"]:
        raise ValueError("The seeded image or target digests differed between votes.")
    if [r["sampler_key"] for r in reference["rows"]] != [
        r["sampler_key"] for r in candidate["rows"]
    ]:
        raise ValueError("The live Grain sampler order differed between votes.")


def _run_loader_study(dataset: Path, work: Path, output: Path) -> None:
    env = {**os.environ, "KERAS_BACKEND": "jax", "JAX_PLATFORMS": "cpu", "PYTHONHASHSEED": "0"}
    base = [
        sys.executable,
        "-m",
        "benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_vote_live",
        "--work-dir",
        str(work),
        "--output-dir",
        str(output),
        "--dataset-root",
        str(dataset),
    ]
    subprocess.run([*base, "prepare"], env=env, check=True)
    pairs = {}
    for mode, variants in (
        ("saturated", ("reference", "shared")),
        ("paced", ("shared", "reference")),
    ):
        path = output / "vote_loader_timing.json"
        pairs[mode] = {}
        for variant in variants:
            subprocess.run(
                [*base, "worker", "--variant", variant, "--pace", mode], env=env, check=True
            )
            pairs[mode][variant] = _read_json(output / f"vote_loader_{mode}_{variant}.json")
            _write_json(path, {"pairs": pairs})
        _match_loader_arms(pairs[mode]["reference"], pairs[mode]["shared"])
    _write_json(path, {"pairs": pairs, "matched_sampler_order_and_audit": True})


def _fit_arms(decoder: str) -> tuple[str, str, str, dict[str, str]]:
    from benchmarks.trainer_benchmark.nnunet.workflows import nnunet_workflow_timing as timing

    seed, control = timing._DECODER_PAIRS[decoder]
    prefix = f"jax_{decoder}"
    candidate = f"{prefix}_shared_vote"
    traces = {"reference": f"{prefix}_loader_trace", "shared": f"{candidate}_trace"}
    return seed, control, candidate, traces


def _fit_schedule(decoder: str | None) -> list[tuple[str, str | None, bool, bool]]:
    """Return ordered arms as (name, decoder, shared_vote, trace_loader)."""
    if decoder is not None:
        seed, reference, candidate, traces = _fit_arms(decoder)
        return [
            (seed, decoder, False, False),
            (reference, decoder, False, False),
            (candidate, decoder, True, False),
            (traces["shared"], decoder, True, True),
            (traces["reference"], decoder, False, True),
        ]
    base_seed, base_ref, base_shared, _ = _fit_arms("native")
    fast_seed, fast_ref, fast_shared, _ = _fit_arms("shuffle_all")
    return [
        (base_seed, "native", False, False),
        (fast_seed, "shuffle_all", False, False),
        (base_ref, "native", False, False),
        (fast_ref, "shuffle_all", False, False),
        (fast_shared, "shuffle_all", True, False),
        (base_shared, "native", True, False),
        ("upstream_compiled", None, False, False),
    ]


def _validate_vote_fits(arms: dict, schedule: list, decoders: tuple[str, ...]) -> None:
    from benchmarks.trainer_benchmark.nnunet.workflows import nnunet_workflow_timing as timing

    for decoder in decoders:
        seed, reference, _, _ = _fit_arms(decoder)
        control = arms[reference]
        control_fit = control["fit"]
        if control_fit["backend"] != "jax" or not control_fit["jit_compile"]:
            raise ValueError(f"Expected a compiled JAX target fit: {reference}.")
        for name, selected, shared, _ in schedule:
            if selected != decoder or name == seed:
                continue
            arm = arms[name]
            timing._validate_warm_target(arms[seed], control, arm, name)
            fit = arm["fit"]
            if (
                fit["shared_vote_traced"] != shared
                or fit["grain_read_options"] != control_fit["grain_read_options"]
                or fit["optimizer_updates"] != control_fit["optimizer_updates"]
                or fit["model_parameters"] != control_fit["model_parameters"]
            ):
                raise ValueError(f"Unmatched vote path, Grain settings, model, or updates: {name}.")


def _summarize_fit_matrix(arms: dict, timings: dict) -> dict:
    references = {decoder: arms[_fit_arms(decoder)[1]]["fit"] for decoder in _MATRIX_DECODERS}
    base = references["native"]
    fast = references["shuffle_all"]
    for field in (
        "initial_weights_sha256",
        "first_training_batch_digests",
        "grain_read_options",
        "model_parameters",
        "optimizer_updates",
        "keras_version",
        "backend_version",
        "highest_decoder_stage",
    ):
        if base[field] != fast[field]:
            raise ValueError(f"Unmatched {field} across JAX decoders.")
    if not base["initial_weights_sha256"] or not base["first_training_batch_digests"]:
        raise ValueError("The decoder matrix requires weight and batch digests.")
    if base["padded_decoder_stages"] or fast["padded_decoder_stages"] != list(
        range(fast["highest_decoder_stage"] + 1)
    ):
        raise ValueError("Expected native and all-stage shuffle decoder paths.")

    def metrics(name):
        fit = arms[name]["fit"]
        epochs = timings[name]["training_epochs"][1:]
        result = {
            "warm_seconds_per_batch": sum(e["total_seconds"] for e in epochs)
            / sum(e["count"] for e in epochs),
            "fit_seconds": fit["fit_seconds"],
            "peak_sampled_device_bytes": fit["gpu"]["peak_sampled_device_bytes"],
        }
        if "host_memory" in fit:
            result["peak_sampled_rss_bytes"] = fit["host_memory"]["peak_sampled_rss_bytes"]
        return result

    seeds, targets = {}, {}
    for decoder in _MATRIX_DECODERS:
        seed, reference, candidate, _ = _fit_arms(decoder)
        seeds[decoder] = arms[seed]["fit"]["gpu"]["peak_sampled_device_bytes"]
        targets[decoder] = {"reference": metrics(reference), "shared": metrics(candidate)}
    upstream = arms["upstream_compiled"]["fit"]
    if (
        upstream["jit_compile"] is not True
        or upstream["optimizer_updates"] != base["optimizer_updates"]
        or "prediction_seconds" in upstream
    ):
        raise ValueError("The compiled upstream reference did not match the training budget.")
    return {
        "cold_seed_peak_sampled_device_bytes": seeds,
        "targets": targets,
        "upstream_compiled": metrics("upstream_compiled"),
    }


def _run_fit_study(dataset: Path, work: Path, output: Path, *, decoder: str | None) -> None:
    from benchmarks.trainer_benchmark.nnunet.workflows import nnunet_workflow_timing as timing

    cases = _find_cases(dataset, 12)
    decoders = _MATRIX_DECODERS if decoder is None else (decoder,)
    schedule = _fit_schedule(decoder)
    arms = {}
    path = output / ("vote_decoder_matrix.json" if decoder is None else "vote_fit_timing.json")
    for name, selected, shared, trace in schedule:
        is_jax = selected is not None
        arms[name] = timing._run_arm(
            name,
            dataset,
            work,
            output,
            cases,
            epochs=_EPOCHS,
            training_only=True,
            audit_first_batch=is_jax and name not in timing._SEEDS,
            audit_validation_cache=is_jax,
            trace_warm_loader=trace,
            train_reader_threads=_READERS if is_jax else None,
            shared_neighbor_vote=shared,
        )
        _write_json(path, {"decoder": decoder, "arms": arms})
        if arms[name]["returncode"]:
            raise RuntimeError(f"The fit failed: {name}. See its per-process log.")
        if is_jax and arms[name]["fit"]["decoder_operator"] != selected:
            raise ValueError(f"Expected the {selected} decoder: {name}.")
    summary = timing._summarize(arms)
    _validate_vote_fits(arms, schedule, decoders)
    if decoder is None:
        _write_json(
            path,
            {"arms": arms, **summary, "matrix": _summarize_fit_matrix(arms, summary["timings"])},
        )
        return
    seed, reference, candidate, traces = _fit_arms(decoder)
    loader = timing._summarize_warm_loader(
        arms,
        targets=traces,
        controls={"reference": (seed, reference), "shared": (seed, candidate)},
    )
    _write_json(path, {"decoder": decoder, "arms": arms, **summary, "warm_loader": loader})


def main() -> None:
    """Run a CPU loader comparison or the GPU training-only comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("loader", "fit", "matrix", "prepare", "worker"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--decoder",
        choices=("native", "shuffle_all"),
        default="native",
        help="Decoder for the GPU fit. Use shuffle_all to repeat the experimental baseline.",
    )
    parser.add_argument("--variant", choices=("reference", "shared"), default="reference")
    parser.add_argument("--pace", choices=("paced", "saturated"), default="saturated")
    args = parser.parse_args()
    work, output = args.work_dir.resolve(), args.output_dir.resolve()
    dataset = args.dataset_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        work.mkdir(parents=True)
        cases = _find_cases(dataset, 12)
        report = {}
        _prepare_medicai(SimpleNamespace(patch_size=[128] * 3, batch_size=2), work, cases, report)
        if tuple(report["effective_geometry"]["patch_size"]) != (128, 128, 128):
            raise ValueError("The loader benchmark requires 128-cubed patches.")
    elif args.stage == "worker":
        report = _profile_loader(
            work, candidate=args.variant == "shared", pace=0.75 if args.pace == "paced" else 0.0
        )
        _write_json(output / f"vote_loader_{args.pace}_{args.variant}.json", report)
    elif args.stage in ("fit", "matrix"):
        work.mkdir(parents=True)
        _run_fit_study(
            dataset, work, output, decoder=None if args.stage == "matrix" else args.decoder
        )
    else:
        _run_loader_study(dataset, work, output)


if __name__ == "__main__":
    main()
