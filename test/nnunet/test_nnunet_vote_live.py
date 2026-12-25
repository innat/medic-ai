from copy import deepcopy
from types import SimpleNamespace

import keras
import numpy as np
import pytest

from benchmarks import nnunet_workflow_timing as timing
from benchmarks.nnunet_categorical_vote import live_shared_neighbor_vote
from benchmarks.nnunet_loader_stages import LoaderStageProbe
from benchmarks.nnunet_vote_live import _consume, _match_loader_arms
from medicai.trainers.nnunet.data.augmentation.spatial import _LabelAwareAffine
from medicai.trainers.nnunet.data.augmentation.transforms import (
    AugmentationConfig,
    AugmentationPipeline,
)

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

    original = _LabelAwareAffine._apply_tensor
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
    assert _LabelAwareAffine._apply_tensor is original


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


def test_live_fit_vote_override_applies_only_to_candidate(tmp_path, monkeypatch):
    calls = []

    def run(command, *, env, stdout, stderr, check):
        calls.append((command, env["JAX_COMPILATION_CACHE_DIR"]))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(timing.subprocess, "run", run)
    for candidate in (False, True):
        timing._run_arm(
            "jax_shuffle_all_shared_vote" if candidate else "jax_shuffle_all_reused",
            tmp_path,
            tmp_path,
            tmp_path,
            {},
            training_only=True,
            shared_neighbor_vote=candidate,
        )
    assert calls[0][1] == calls[1][1]
    assert "--shared-neighbor-vote" not in calls[0][0]
    assert "--shared-neighbor-vote" in calls[1][0]
    assert all("--medicai-jax-shuffle-all" in command for command, _ in calls)
