from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.trainer_benchmark.nnunet.workflows import nnunet_workflow_timing as timing

pytestmark = pytest.mark.unit


def _fit():
    return {
        "fold": 1,
        "split": {"train": ["a"], "val": ["b"]},
        "configuration": "3d_fullres",
        "batch_size": 2,
        "epochs": 2,
        "train_steps": 2,
        "val_steps": 1,
        "seed": 19,
        "precision": "mixed_float16",
        "effective_geometry": {"patch_size": [128] * 3},
        "mirroring": False,
        "gpu": {"name": "T4", "total_bytes": 16000},
        "optimizer_updates": 4,
        "initial_weights_sha256": "same",
        "preparation_seconds": 10,
        "fit_seconds": 120,
        "prediction_seconds": 20,
        "fit_phases": {
            "before_first_epoch": {"total_seconds": 5},
            "training_batch_interval": {"first_seconds": 25},
            "validation_batch_interval": {"count": 2},
            "validation_epoch": {"total_seconds": 10},
            "training_epoch_batches": [
                {"count": 2, "total_seconds": 30, "median_seconds": 15},
                {"count": 2, "total_seconds": 10, "median_seconds": 5},
            ],
        },
    }


def test_timing_reports_startup_separately_and_verifies_cache_keys():
    arm = {"fit": _fit(), "returncode": 0, "process_seconds": 160}
    seed = {**deepcopy(arm), "train_cache": {"persistent_cache_misses": ["key"]}}
    seed["fit"]["fold"] = 0
    reused = {**deepcopy(arm), "train_cache": {"persistent_cache_hits": ["key"]}}
    result = timing._summarize({"jax_seed": seed, "jax_reused": reused, "jax_cold": arm})
    assert "jax_seed" not in result["timings"]
    assert result["cross_fold_cache_reuse_verified"]
    assert result["timings"]["jax_cold"]["first_training_batch_seconds"] == 25
    assert result["timings"]["jax_cold"]["training_epochs"][1]["median_seconds"] == 5
    reused["train_cache"]["persistent_cache_hits"] = ["unrelated"]
    assert not timing._summarize({"jax_seed": seed, "jax_reused": reused})[
        "cross_fold_cache_reuse_verified"
    ]


def test_timing_refuses_unmatched_target_folds():
    arm = {"fit": _fit(), "returncode": 0, "process_seconds": 160}
    other = deepcopy(arm)
    other["fit"]["split"] = {"train": ["b"], "val": ["a"]}
    with pytest.raises(ValueError, match="Unmatched split"):
        timing._summarize({"upstream_compiled": arm, "jax_reused": other})


def test_arm_commands_use_fresh_processes_and_separate_cold_cache(tmp_path, monkeypatch):
    calls = []

    def run(command, *, env, stdout, stderr, check):
        calls.append((command, env))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(timing.subprocess, "run", run)
    for name in timing._ARMS:
        timing._run_arm(name, tmp_path, tmp_path, tmp_path, {})

    seed, compiled, reused, eager, cold = calls
    assert compiled[0][-2:] == ["--upstream-mode", "cuda_default"]
    assert eager[0][-2:] == ["--upstream-mode", "cuda_eager"]
    assert "--fold" in seed[0] and seed[0][seed[0].index("--fold") + 1] == "0"
    flag = "JAX_COMPILATION_CACHE_DIR"
    assert seed[1][flag] == reused[1][flag] != cold[1][flag]


def test_long_protocol_keeps_padded_cache_and_torch_backend_separate(tmp_path, monkeypatch):
    calls = {}

    def run(command, *, env, stdout, stderr, check):
        name = Path(stdout.name).stem
        calls[name] = (command, env)
        assert command[command.index("--epochs") + 1] == "6"
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(timing.subprocess, "run", run)
    for name in timing._LONG_ARMS:
        timing._run_arm(name, tmp_path, tmp_path, tmp_path, {}, epochs=6)

    flag = "JAX_COMPILATION_CACHE_DIR"
    assert calls["jax_padded_seed"][1][flag] == calls["jax_padded_reused"][1][flag]
    assert calls["jax_padded_seed"][1][flag] != calls["jax_seed"][1][flag]
    assert "--medicai-jax-padding" in calls["jax_padded_reused"][0]
    assert "--medicai-jax-padding" not in calls["jax_reused"][0]
    command, env = calls["medicai_torch"]
    assert env["KERAS_BACKEND"] == "torch"
    assert "--diagnose-jax-steps" not in command


def test_long_summary_audits_padded_cache_and_prediction_stages():
    reused = {"fit": _fit(), "returncode": 0, "process_seconds": 160}
    padded = deepcopy(reused)
    padded["fit"].update(
        padded_decoder_stages=[0],
        prediction_phases={"checkpoint_load": {"total_seconds": 2}},
        prediction_other_seconds=18,
    )
    padded["train_cache"] = {"persistent_cache_hits": ["padded"]}
    seed = deepcopy(padded)
    seed["fit"]["fold"] = 0
    seed["train_cache"] = {"persistent_cache_misses": ["padded"]}
    arms = {"jax_reused": reused, "jax_padded_seed": seed, "jax_padded_reused": padded}
    result = timing._summarize(arms)
    assert result["padded_cache_reuse_verified"]
    assert "jax_padded_seed" not in result["timings"]
    assert result["timings"]["jax_padded_reused"]["prediction_other_seconds"] == 18
    padded["fit"]["padded_decoder_stages"] = []
    with pytest.raises(ValueError, match="Unexpected decoder path"):
        timing._summarize(arms)


def test_training_only_does_not_require_holdout_predictions(tmp_path, monkeypatch):
    fit = _fit()
    del fit["prediction_seconds"]
    fit.update(backend="torch", jit_compile=False)

    def run(command, *, env, stdout, stderr, check):
        assert "--training-only" in command
        root = Path(command[command.index("--work-dir") + 1])
        timing._write_json(root / "medicai" / "fit.json", fit)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(timing.subprocess, "run", run)
    arm = timing._run_arm("medicai_torch", tmp_path, tmp_path, tmp_path, {}, training_only=True)
    assert "foreground_mean" not in arm
    phases = timing._summarize({"medicai_torch": arm})["timings"]["medicai_torch"]
    assert phases["patch_validation_seconds"] == 10
    assert "holdout_prediction_export_seconds" not in phases


def test_live_decoder_arms_keep_separate_seed_caches(tmp_path, monkeypatch):
    commands = {}

    def run(command, *, env, stdout, stderr, check):
        commands[Path(stdout.name).stem] = (command, env["JAX_COMPILATION_CACHE_DIR"])
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(timing.subprocess, "run", run)
    for name in timing._DECODER_LIVE_ARMS:
        timing._run_arm(
            name,
            tmp_path,
            tmp_path,
            tmp_path,
            {},
            training_only=True,
            audit_first_batch=name not in timing._SEEDS,
        )

    dirs = set()
    for operator in timing._DECODER_LIVE_OPERATORS:
        seed, target = timing._DECODER_PAIRS[operator]
        seed_args, seed_cache = commands[seed]
        target_args, target_cache = commands[target]
        assert seed_cache == target_cache
        dirs.add(target_cache)
        assert "--training-only" in seed_args and "--training-only" in target_args
        assert "--audit-first-batch" not in seed_args and "--audit-first-batch" in target_args
    assert len(dirs) == 3
    assert "--medicai-jax-shuffle" in commands["jax_shuffle_reused"][0]
    assert "--medicai-jax-padding" not in commands["jax_shuffle_reused"][0]


def test_live_decoder_comparison_requires_matching_first_batch_and_warm_cache():
    arms = {}
    for index, operator in enumerate(timing._DECODER_LIVE_OPERATORS):
        seed, target = timing._DECODER_PAIRS[operator]
        fit = _fit()
        del fit["prediction_seconds"]
        fit.update(
            decoder_operator=operator,
            backend="jax",
            jit_compile=True,
            center_output_enabled=True,
            padded_decoder_stages=[] if operator == "native" else [0, 1],
            model_parameters=100,
            first_training_batch_digests={"image": "same", "target_final": "same"},
            backend_version="same",
            keras_version="same",
        )
        cache = f"operator-{index}"
        arms[seed] = {
            "fit": {**fit, "fold": 0},
            "returncode": 0,
            "train_cache": {"persistent_cache_misses": [cache]},
        }
        arms[target] = {
            "fit": fit,
            "returncode": 0,
            "process_seconds": 160,
            "train_cache": {"persistent_cache_hits": [cache]},
        }

    summary = timing._summarize(arms)
    timing._validate_decoder_live(arms, summary)
    with pytest.raises(ValueError, match="cache reuse was not verified for shuffle"):
        timing._validate_decoder_live(arms, {**summary, "shuffle_cache_reuse_verified": False})
    arms["jax_shuffle_reused"]["fit"]["first_training_batch_digests"] = {"image": "different"}
    with pytest.raises(ValueError, match="Unmatched first_training_batch_digests"):
        timing._validate_decoder_live(arms, summary)


def test_all_stage_arm_uses_a_separate_cache_and_probes_validation(tmp_path, monkeypatch):
    observed = {}

    def run(command, *, env, stdout, stderr, check):
        observed[Path(stdout.name).stem] = (command, env["JAX_COMPILATION_CACHE_DIR"])
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(timing.subprocess, "run", run)
    for operator in timing._HIGHEST_LIVE_OPERATORS:
        for arm in timing._DECODER_PAIRS[operator]:
            timing._run_arm(
                arm,
                tmp_path,
                tmp_path,
                tmp_path,
                {},
                training_only=True,
                audit_validation_cache=True,
            )

    lower, all_stages = (observed[f"jax_{name}_reused"] for name in timing._HIGHEST_LIVE_OPERATORS)
    assert lower[1] != all_stages[1] == observed["jax_shuffle_all_seed"][1]
    assert "--medicai-jax-shuffle" in lower[0]
    assert "--medicai-jax-shuffle-all" in all_stages[0]
    assert "--audit-validation-cache" in all_stages[0]


def _highest_live_arms():
    arms = {}
    for operator in timing._HIGHEST_LIVE_OPERATORS:
        seed, target = timing._DECODER_PAIRS[operator]
        fit = _fit()
        del fit["prediction_seconds"]
        fit.update(
            decoder_operator=operator,
            backend="jax",
            jit_compile=True,
            center_output_enabled=True,
            highest_decoder_stage=2,
            padded_decoder_stages=[0, 1] if operator == "shuffle" else [0, 1, 2],
            model_parameters=100,
            first_training_batch_digests={"image": "same"},
            backend_version="same",
            keras_version="same",
        )
        arms[seed] = {
            "fit": {**fit, "fold": 0},
            "returncode": 0,
            "train_cache": {"persistent_cache_misses": [f"{operator}-train"]},
            "validation_cache": {"persistent_cache_misses": [f"{operator}-val"]},
        }
        arms[target] = {
            "fit": fit,
            "returncode": 0,
            "process_seconds": 160,
            "train_cache": {"persistent_cache_hits": [f"{operator}-train"]},
            "validation_cache": {"persistent_cache_hits": [f"{operator}-val"]},
        }
    return arms


def test_all_stage_live_checks_validation_cache_and_only_adds_highest_stage():
    arms = _highest_live_arms()
    selected = arms["jax_shuffle_all_reused"]
    summary = timing._summarize(arms)
    timing._validate_decoder_live(arms, summary, operators=timing._HIGHEST_LIVE_OPERATORS)
    selected["fit"]["padded_decoder_stages"] = [0, 2]
    with pytest.raises(ValueError, match="exactly the highest decoder stage"):
        timing._validate_decoder_live(arms, summary, operators=timing._HIGHEST_LIVE_OPERATORS)
    selected["validation_cache"]["persistent_cache_hits"] = ["unrelated"]
    with pytest.raises(
        ValueError, match="Patch-validation cache reuse was not verified for shuffle_all"
    ):
        timing._validate_decoder_live(
            arms, timing._summarize(arms), operators=timing._HIGHEST_LIVE_OPERATORS
        )


def test_warm_profiles_compare_synchronized_samples_to_matched_controls():
    arms = _highest_live_arms()
    for operator, name in timing._PROFILE_TARGETS.items():
        _, baseline = timing._DECODER_PAIRS[operator]
        arms[name] = deepcopy(arms[baseline])
        arms[name]["fit"]["jax_warm_step_probe"] = [
            {
                "epoch": 2,
                "batch": 2,
                "batches_read": 1,
                "input_wait_seconds": 0.25,
                "step_wall_seconds": 1.25,
                "preceding_wait_seconds": 0.5,
            }
        ]
    profiles = timing._summarize_warm_profiles(arms, stride=2)
    assert profiles["shuffle"]["sample_count"] == 1
    assert profiles["shuffle"]["durations"]["step_excluding_input_seconds"]["mean"] == 1.0
    assert profiles["shuffle"]["durations"]["preceding_wait_seconds"]["mean"] == 0.5
    arms["jax_shuffle_all_profiled"]["fit"]["jax_warm_step_probe"][0]["batch"] = 1
    with pytest.raises(ValueError, match="samples don't match the schedule"):
        timing._summarize_warm_profiles(arms, stride=2)


def _warm_loader_arms():
    arms = _highest_live_arms()
    for operator, name in timing._LOADER_TARGETS.items():
        _, baseline = timing._DECODER_PAIRS[operator]
        arms[name] = deepcopy(arms[baseline])
        arms[name]["fit"]["jax_warm_loader_probe"] = [
            {
                "epoch": 2,
                "batch": batch,
                "batches_read": 1,
                "input_wait_seconds": wait,
                "loader_reads": [
                    {
                        "adapter_reads": [
                            {
                                "adapter_next_seconds": wait - 0.01,
                                "producer": {
                                    "batch_index": batch + 2,
                                    "seed": 10 + batch,
                                    "patches": [{"case_load_seconds": 0.04}, {}],
                                    "producer_seconds": 0.1,
                                    "batch_assembly_seconds": 0.01,
                                },
                            }
                        ],
                        "device_staging_calls": [{"submission_seconds": 0.01}],
                    }
                ],
            }
            for batch, wait in enumerate((0.02, 0.4), start=1)
        ]
    return arms


def test_warm_loader_matches_sampler_order_and_summarizes_tail_reads():
    arms = _warm_loader_arms()
    timing._summarize(arms)
    report = timing._summarize_warm_loader(arms)["shuffle"]
    assert report["slow_read_wait_seconds"] == 0.4
    assert report["slow_read_stages"]["matched_producers"] == 1
    assert report["slow_read_stages"]["case_load_seconds"] == 0.04
    assert report["other_read_stages"]["matched_producers"] == 1
    row = arms["jax_shuffle_all_loader_trace"]["fit"]["jax_warm_loader_probe"][0]
    adapter = row["loader_reads"][0]["adapter_reads"][0]
    adapter["producer"]["seed"] = -1
    with pytest.raises(ValueError, match="Different fetched sampler keys"):
        timing._summarize_warm_loader(arms)
    del adapter["producer"]
    with pytest.raises(ValueError, match="did not match each fetch"):
        timing._summarize_warm_loader(arms)


def test_warm_loader_counts_the_buffered_final_batch_without_a_fetch():
    arms = _warm_loader_arms()
    for name in timing._LOADER_TARGETS.values():
        final_row = arms[name]["fit"]["jax_warm_loader_probe"][-1]
        final_row["loader_reads"] = [{"adapter_reads": [], "device_staging_calls": []}]

    report = timing._summarize_warm_loader(arms)["shuffle"]
    assert report["consumed_batches"] == 2
    assert report["matched_fetches"] == 1
    assert report["buffered_final_batch"]
    assert report["input_wait_seconds"]["max"] == 0.02
    assert report["slow_read_stages"]["matched_producers"] == 0


@pytest.mark.parametrize("batch", [0, 1], ids=["early", "final"])
def test_warm_loader_rejects_missing_staging_for_an_observed_adapter_read(batch):
    arms = _warm_loader_arms()
    rows = arms["jax_shuffle_loader_trace"]["fit"]["jax_warm_loader_probe"]
    rows[batch]["loader_reads"][0]["device_staging_calls"].clear()
    with pytest.raises(ValueError, match="did not match each fetch"):
        timing._summarize_warm_loader(arms)


def test_warm_loader_rejects_a_missing_fetch_before_the_final_batch():
    arms = _warm_loader_arms()
    first = arms["jax_shuffle_loader_trace"]["fit"]["jax_warm_loader_probe"][0]
    first["loader_reads"] = [{"adapter_reads": [], "device_staging_calls": []}]
    with pytest.raises(ValueError, match="did not match each fetch"):
        timing._summarize_warm_loader(arms)


@pytest.mark.parametrize("mode", ["reader-threads", "prefetch-buffer", "producer"])
def test_grain_protocol_shares_one_cache_and_only_traces_the_trace_arms(
    tmp_path, monkeypatch, mode
):
    calls = {}

    def run(command, *, env, stdout, stderr, check):
        calls[Path(stdout.name).stem] = (command, env["JAX_COMPILATION_CACHE_DIR"])
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(timing.subprocess, "run", run)
    monkeypatch.setattr(timing, "_find_cases", lambda *_: {})
    monkeypatch.setattr(
        timing.sys,
        "argv",
        [
            "timing",
            "--dataset-root",
            str(tmp_path),
            "--output-dir",
            str(tmp_path),
            "--work-dir",
            str(tmp_path / "work"),
            "--jax-profile-producer" if mode == "producer" else f"--jax-compare-{mode}",
        ],
    )
    with pytest.raises(RuntimeError, match="Timing arms failed"):
        timing.main()

    is_prefetch = mode == "prefetch-buffer"
    traces = timing._PREFETCH_TRACES if is_prefetch else timing._READER_TRACES
    if mode == "producer":
        traces = timing._PRODUCER_TARGETS
    assert len(calls) == 5
    assert len({cache for _, cache in calls.values()}) == 1
    for name, (command, _) in calls.items():
        assert "--medicai-jax-shuffle-all" in command
        assert "--training-only" in command
        assert "--audit-validation-cache" in command
        assert ("--trace-warm-loader" in command) == (name in traces.values())
        assert command[command.index("--train-reader-threads") + 1] == (
            "2" if "threads2" in name else "4"
        )
        if is_prefetch:
            assert command[command.index("--train-prefetch-buffer") + 1] == (
                "16" if "prefetch16" in name else "500"
            )
        else:
            assert "--train-prefetch-buffer" not in command
        if name in timing._PRODUCER_WAITS:
            flag = command.index("--warm-augmentation-readiness")
            assert command[flag + 1] == timing._PRODUCER_WAITS[name]
        else:
            assert "--warm-augmentation-readiness" not in command
        assert "--loader-stages" not in command and "--trace-jax-fit" not in command


@pytest.mark.parametrize("option", ["num_threads", "prefetch_buffer_size"])
def test_grain_comparison_checks_fixed_settings_and_reports_timing_and_memory(option):
    existing = _warm_loader_arms()
    seed, reference = timing._DECODER_PAIRS["shuffle_all"]
    arms = {seed: existing[seed]}
    is_prefetch = option == "prefetch_buffer_size"
    controls = timing._PREFETCH_CONTROLS if is_prefetch else timing._READER_CONTROLS
    traces = timing._PREFETCH_TRACES if is_prefetch else timing._READER_TRACES
    for setting, (_, control) in controls.items():
        trace = traces[setting]
        arms[control] = deepcopy(existing[reference])
        arms[trace] = deepcopy(existing[timing._LOADER_TARGETS["shuffle_all"]])
        for name in (control, trace):
            fit = arms[name]["fit"]
            fit["grain_read_options"] = {
                "train": {"num_threads": 4, "prefetch_buffer_size": 500, option: int(setting)},
                "validation": {"num_threads": 4, "prefetch_buffer_size": 500},
            }
            fit["host_memory"] = {"peak_sampled_rss_bytes": 12800}
            fit["gpu"]["peak_sampled_device_bytes"] = 9000
    summary = timing._summarize(arms)

    def report():
        return timing._summarize_grain_comparison(
            arms, summary["timings"], controls=controls, traces=traces, option=option
        )

    baseline, compared = controls
    assert report()[compared]["untraced"] == {
        "warm_seconds_per_batch": 5,
        "peak_host_rss_bytes": 12800,
        "peak_gpu_bytes": 9000,
    }
    assert report()[baseline]["loader"]["matched_fetches"] == 2
    fit = arms[traces[compared]]["fit"]
    fixed = "num_threads" if is_prefetch else "prefetch_buffer_size"
    fit["grain_read_options"]["train"][fixed] = 8
    with pytest.raises(ValueError, match="Grain prefetch or reader settings"):
        report()


def test_producer_report_aligns_to_the_async_slow_keys_and_checks_cpu_readiness():
    existing = _warm_loader_arms()
    seed, control = timing._DECODER_PAIRS["shuffle_all"]
    arms = {seed: existing[seed], control: existing[control]}
    options = {
        split: {"num_threads": 4, "prefetch_buffer_size": 500} for split in ("train", "validation")
    }
    arms[control]["fit"]["grain_read_options"] = options
    for mode, name in timing._PRODUCER_TARGETS.items():
        arms[name] = deepcopy(existing[timing._LOADER_TARGETS["shuffle_all"]])
        fit = arms[name]["fit"]
        fit.update(warm_augmentation_readiness=mode, grain_read_options=options)
        for row in fit["jax_warm_loader_probe"]:
            producer = row["loader_reads"][0]["adapter_reads"][0]["producer"]
            if mode != "async":
                row["input_wait_seconds"] = 0.03
            for patch in producer["patches"]:
                patch.update(
                    spatial_chain_call_seconds=0.01,
                    image_and_flip_chain_call_seconds=0.01,
                    numpy_conversion_calls=2,
                    numpy_conversion_seconds=0.02,
                    after_augmentation_seconds=0.03,
                )
                if mode != "async":
                    patch["augmentation_readiness_seconds"] = 0.1
                if mode == "chains":
                    patch["spatial_chain_readiness_seconds"] = 0.2
                    patch["image_and_flip_chain_readiness_seconds"] = 0.1
    timing._summarize(arms)
    report = timing._summarize_producer_readiness(arms)
    assert report["async_slow_producer_keys"] == [(12, 4)]
    assert report["loader"]["chains"]["slow_read_stages"]["matched_producers"] == 0
    assert report["aligned_async_slow_producers"]["chains"]["matched_producers"] == 1
    assert (
        report["aligned_async_slow_producers"]["chains"]["spatial_chain_readiness_seconds"] == 0.4
    )
    fit = arms[timing._PRODUCER_TARGETS["chains"]]["fit"]
    producer = fit["jax_warm_loader_probe"][0]["loader_reads"][0]["adapter_reads"][0]["producer"]
    del producer["patches"][0]["spatial_chain_readiness_seconds"]
    with pytest.raises(ValueError, match="Incomplete augmentation and materialization trace"):
        timing._summarize_producer_readiness(arms)
