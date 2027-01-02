from copy import deepcopy
from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.augmentation import (
    nnunet_categorical_vote as categorical_vote,
)
from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_categorical_vote import (
    live_shared_neighbor_vote,
)
from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_loader_stages import LoaderStageProbe
from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_vote_live import (
    _consume,
    _fit_arms,
    _match_loader_arms,
    _run_fit_study,
    _summarize_fit_matrix,
)
from benchmarks.trainer_benchmark.nnunet.workflows import nnunet_workflow_timing as timing
from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.transforms.random.random_affine import LabelAwareAffine

pytestmark = pytest.mark.unit


def test_live_vote_scope_matches_seeded_augmentation_and_restores_reference():
    if keras.config.backend() != "jax":
        pytest.skip("The benchmark vote requires JAX CPU.")
    import jax

    def build():
        return AugmentationPipeline(
            AugmentationConfig(intensity_augmentation=True, label_fill_value=-1),
            patch_size=(4, 6, 8),
            seed=19,
            label_ids=(0, 1, 2, 4),
            center_output=True,
        )

    original = LabelAwareAffine._apply_tensor
    with jax.default_device(jax.devices("cpu")[0]):
        baseline = build()
        shape = baseline.initial_patch_size
        rng = np.random.default_rng(19)
        images = rng.standard_normal((*shape, 2), dtype=np.float32)
        labels = rng.choice([-1, 0, 1, 2, 4], size=shape).astype(np.float32)
        key = (19, 36, 0)
        expected = baseline(images, labels, patch_key=key)
        with live_shared_neighbor_vote() as proof:
            assert not proof["shared_vote_traced"]
            actual = build()(images, labels, patch_key=key)
            assert proof["shared_vote_traced"]
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(value, reference)
    assert LabelAwareAffine._apply_tensor is original


@pytest.mark.parametrize(
    ("patch_size", "center_output", "key"),
    [((6, 8), True, "label"), ((4, 6, 8), False, "label"), ((4, 6, 8), True, "image")],
    ids=["2d-label", "full-grid-3d-label", "center-output-image"],
)
def test_live_vote_leaves_noneligible_warps_on_the_reference_path(
    monkeypatch, patch_size, center_output, key
):
    if keras.config.backend() != "jax":
        pytest.skip("The benchmark vote requires JAX CPU.")
    import jax

    def unexpected_vote(*args, **kwargs):
        pytest.fail("The shared vote should only run on 3D center-output labels.")

    monkeypatch.setattr(categorical_vote, "shared_neighbor_vote", unexpected_vote)
    with keras.device("cpu"), jax.default_device(jax.devices("cpu")[0]):
        augmentor = AugmentationPipeline(
            AugmentationConfig(intensity_augmentation=True, label_fill_value=-1),
            patch_size=patch_size,
            seed=19,
            label_ids=(0, 1, 2, 4),
            center_output=center_output,
        )
        affine = augmentor.transform.transforms[0].transforms[-1]
        rng = np.random.default_rng(19)
        values = jax.device_put(
            rng.choice([-1, 0, 1, 2, 4], size=(*augmentor.initial_patch_size, 1)).astype(np.float32)
        )
        matrix = np.eye(len(patch_size) + 1, dtype=np.float32)[None]
        matrix[0, 0, -1] = -0.5
        matrix = jax.device_put(matrix)
        reference = affine._apply_tensor(values, key, matrix)
        with live_shared_neighbor_vote() as proof:
            actual = affine._apply_tensor(values, key, matrix)
            assert not proof["shared_vote_traced"]
        np.testing.assert_array_equal(actual, reference)


def test_loader_study_measures_pacing_and_matches_grain_order():
    grain = pytest.importorskip("grain.python")
    now = 0.0

    def wait(delay):
        nonlocal now
        now += delay

    probe = LoaderStageProbe(clock=lambda: now)
    producer = probe._producer(lambda _, index, *, seed: (np.array([index]), None))
    stream = grain.MapDataset.range(4).map(lambda index: producer(None, index, seed=19))
    report = _consume(
        stream.to_iter_dataset(read_options=grain.ReadOptions(num_threads=2)),
        probe,
        steps=2,
        epochs=2,
        pace=0.75,
        clock=lambda: now,
        wait=wait,
    )
    assert report["warm_seconds_per_batch"] == 0.75
    assert report["warm_slow_reads"] == 0
    assert [row["sampler_key"] for row in report["rows"]] == [[19, index] for index in range(4)]
    base = {
        **report,
        "backend": "jax-cpu",
        "fold": 1,
        "reader_threads": 4,
        "prefetch_buffer_size": 500,
        "audit_digests": {"0": {"target": "same"}},
        "shared_vote_traced": False,
    }
    candidate = deepcopy(base)
    candidate["shared_vote_traced"] = True
    _match_loader_arms(base, candidate)
    candidate["rows"].reverse()
    with pytest.raises(ValueError, match="sampler order"):
        _match_loader_arms(base, candidate)
    candidate["audit_digests"]["0"]["target"] = "different"
    with pytest.raises(ValueError, match="digests differed"):
        _match_loader_arms(base, candidate)


@pytest.mark.parametrize("decoder", ["native", "shuffle_all"])
def test_live_fit_vote_override_applies_only_to_candidate(tmp_path, monkeypatch, decoder):
    calls = []

    def run(command, *, env, stdout, stderr, check):
        calls.append((command, env["JAX_COMPILATION_CACHE_DIR"]))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(timing.subprocess, "run", run)
    seed, reference, candidate, traces = _fit_arms(decoder)
    for name in (seed, reference, candidate, traces["shared"], traces["reference"]):
        timing._run_arm(
            name,
            tmp_path,
            tmp_path,
            tmp_path,
            {},
            training_only=True,
            shared_neighbor_vote=name in (candidate, traces["shared"]),
        )
    assert len({cache for _, cache in calls}) == 1
    for index, (command, _) in enumerate(calls):
        assert command[command.index("--fold") + 1] == ("0" if index == 0 else "1")
        assert ("--shared-neighbor-vote" in command) == (index in (2, 3))
        assert ("--medicai-jax-shuffle-all" in command) == (decoder == "shuffle_all")
        if decoder == "native":
            assert "--medicai-jax-padding" not in command
            assert "--medicai-jax-shuffle" not in command


def test_native_vote_study_stops_if_an_arm_uses_the_wrong_decoder(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_vote_live._find_cases",
        lambda *_: {},
    )
    calls = []

    def run(name, *_args, **_kwargs):
        calls.append(name)
        return {"returncode": 0, "fit": {"decoder_operator": "shuffle_all"}}

    monkeypatch.setattr(timing, "_run_arm", run)
    with pytest.raises(ValueError, match="Expected the native decoder: jax_seed"):
        _run_fit_study(tmp_path, tmp_path, tmp_path, decoder="native")
    assert calls == ["jax_seed"]


def test_decoder_vote_matrix_schedules_four_untraced_fits_and_one_upstream(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_vote_live._find_cases",
        lambda *_: {},
    )
    calls = []

    def run(name, *_args, **kwargs):
        calls.append((name, kwargs))
        return {
            "returncode": 0,
            "fit": {"decoder_operator": "shuffle_all" if "shuffle_all" in name else "native"},
        }

    monkeypatch.setattr(timing, "_run_arm", run)
    monkeypatch.setattr(timing, "_summarize", lambda _: {"timings": {}})
    monkeypatch.setattr(
        "benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_vote_live._validate_vote_fits",
        lambda *_: None,
    )
    monkeypatch.setattr(
        "benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_vote_live._summarize_fit_matrix",
        lambda *_: {},
    )
    _run_fit_study(tmp_path, tmp_path, tmp_path, decoder=None)

    assert [name for name, _ in calls] == [
        "jax_seed",
        "jax_shuffle_all_seed",
        "jax_reused",
        "jax_shuffle_all_reused",
        "jax_shuffle_all_shared_vote",
        "jax_native_shared_vote",
        "upstream_compiled",
    ]
    for i, (_, kwargs) in enumerate(calls):
        assert kwargs["epochs"] == 4 and kwargs["training_only"]
        assert not kwargs["trace_warm_loader"]
        assert kwargs["audit_first_batch"] == (2 <= i <= 5)
        assert kwargs["audit_validation_cache"] == (i < 6)
        assert kwargs["train_reader_threads"] == (4 if i < 6 else None)
        assert kwargs["shared_neighbor_vote"] == (i in (4, 5))


def test_decoder_vote_matrix_separates_seed_memory_and_checks_matched_inputs():
    fields = {
        "initial_weights_sha256": "weights",
        "first_training_batch_digests": {"target_final": "batch"},
        "grain_read_options": {"train": {"num_threads": 4}},
        "model_parameters": 10,
        "optimizer_updates": 128,
        "keras_version": "keras",
        "backend_version": "jax",
        "highest_decoder_stage": 1,
        "fit_seconds": 25,
        "jit_compile": True,
        "gpu": {"peak_sampled_device_bytes": 40},
    }
    arms = {"upstream_compiled": {"fit": deepcopy(fields)}}
    for decoder in ("native", "shuffle_all"):
        seed, reference, candidate, _ = _fit_arms(decoder)
        stages = [] if decoder == "native" else [0, 1]
        seed_peak = 100 if decoder == "native" else 125
        arms[seed] = {"fit": {"gpu": {"peak_sampled_device_bytes": seed_peak}}}
        for name in (reference, candidate):
            arms[name] = {"fit": {**deepcopy(fields), "padded_decoder_stages": stages}}
    timings = {
        name: {
            "training_epochs": [
                {"total_seconds": 100, "count": 2},
                {"total_seconds": 6, "count": 2},
            ]
        }
        for name in arms
    }
    summary = _summarize_fit_matrix(arms, timings)
    assert summary["cold_seed_peak_sampled_device_bytes"] == {"native": 100, "shuffle_all": 125}
    assert summary["targets"]["native"]["shared"]["warm_seconds_per_batch"] == 3
    assert summary["upstream_compiled"]["peak_sampled_device_bytes"] == 40

    arms["jax_shuffle_all_reused"]["fit"]["first_training_batch_digests"] = {
        "target_final": "different"
    }
    with pytest.raises(ValueError, match="Unmatched first_training_batch_digests"):
        _summarize_fit_matrix(arms, timings)
