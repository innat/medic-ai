from argparse import Namespace

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_frozen_fit import weight_digest
from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_head_swap import (
    group_digests,
    keras_head_initialization,
    load_initialization,
    mix_initial_weights,
    summarize_initializer_seed,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_paired_acdc import checksum, write_json


@pytest.mark.unit
def test_head_swap_preserves_decoder_and_replaces_every_head():
    keys = (
        "encoder.0.0.conv.kernel",
        "up.0.kernel",
        "decoder.0.0.conv.bias",
        "head.0.kernel",
        "head.1.bias",
    )
    v4 = {key: np.full((2,), i, dtype=np.float32) for i, key in enumerate(keys)}
    v5 = {key: value + 1 for key, value in v4.items()}

    hybrid = mix_initial_weights(v4, v5)
    for key in keys:
        expected = v5 if key.startswith("head.") else v4
        np.testing.assert_array_equal(hybrid[key], expected[key])
    assert group_digests(hybrid) == {
        "body": group_digests(v4)["body"],
        "heads": group_digests(v5)["heads"],
    }


@pytest.mark.unit
def test_head_swap_rejects_incomplete_and_mismatched_archives():
    body = {"encoder.0.kernel": np.zeros(2), "head.0.kernel": np.zeros(3)}
    with pytest.raises(ValueError, match="same network"):
        mix_initial_weights(body, {"head.0.kernel": np.zeros(3)})
    with pytest.raises(ValueError, match="tensor contracts"):
        mix_initial_weights(body, {**body, "head.0.kernel": np.zeros(2)})
    with pytest.raises(ValueError, match="Both body"):
        mix_initial_weights({"head.0.kernel": np.zeros(3)}, {"head.0.kernel": np.zeros(3)})


@pytest.mark.unit
def test_seeded_native_initialization_leaves_existing_model_weights_alone():
    assert load_initialization(Namespace(initializer="medicai")) is None


@pytest.mark.unit
@pytest.mark.parametrize("mismatch", [None, "seed", "fixture_sha256", "initial_digest"])
def test_seeded_upstream_archive_checks_provenance(tmp_path, mismatch):
    fixture = tmp_path / "fixture.json"
    write_json(fixture, {"fold": 0})
    arrays = {"head.0.kernel": np.ones(3, dtype=np.float32)}
    stem = tmp_path / "upstream_initial_1235"
    receipt = {
        "seed": 1235,
        "fixture_sha256": checksum(fixture),
        "initial_digest": weight_digest(arrays.values()),
    }
    if mismatch:
        receipt[mismatch] = "wrong"
    write_json(stem.with_suffix(".json"), receipt)
    np.savez(stem.with_suffix(".npz"), **arrays)
    args = Namespace(initializer="upstream", seed=1235, work=tmp_path, fixture=fixture)
    if mismatch:
        expected = "source archive changed" if mismatch == "initial_digest" else "seed or fixture"
        with pytest.raises(ValueError, match=expected):
            load_initialization(args)
    else:
        loaded = load_initialization(args)
        np.testing.assert_array_equal(loaded["head.0.kernel"], arrays["head.0.kernel"])


@pytest.mark.unit
def test_keras_head_initializer_is_seeded_and_leaves_body_untouched():
    native = {"body.kernel": np.ones(2, dtype=np.float32)}
    for i in range(2):
        native[f"head.{i}.kernel"] = np.ones((1, 1, 1, 256, 8), dtype=np.float32)
        native[f"head.{i}.bias"] = np.ones(8, dtype=np.float32)

    weights = keras_head_initialization(native, 1234)
    assert group_digests(weights)["body"] == group_digests(native)["body"]
    assert group_digests(weights) == group_digests(keras_head_initialization(native, 1234))
    assert (
        group_digests(weights)["heads"]
        != group_digests(keras_head_initialization(native, 1236))["heads"]
    )
    assert not np.array_equal(weights["head.0.kernel"], weights["head.1.kernel"])
    for i in range(2):
        kernel = weights[f"head.{i}.kernel"]
        assert kernel.shape == native[f"head.{i}.kernel"].shape
        assert kernel.dtype == np.float32
        assert kernel.std() == pytest.approx(np.sqrt(2 / (256 * (1 + 0.01**2))), rel=0.1)
        np.testing.assert_array_equal(weights[f"head.{i}.bias"], np.zeros(8))


@pytest.mark.unit
def test_initializer_summary_rejects_an_unintended_body_change():
    groups = {
        "medicai": ("native_body", "native_heads", 0.1),
        "upstream_heads": ("native_body", "upstream_heads", 0.6),
        "keras_heads": ("native_body", "keras_heads", 0.5),
        "upstream": ("upstream_body", "upstream_heads", 0.7),
    }
    arms = {
        name: {
            "initial_groups": {"body": body, "heads": heads},
            "held_out": {"mean_by_class": {"RV": score}, "mean_fg": score},
            "epochs": [{"optimizer_updates": 512}],
        }
        for name, (body, heads, score) in groups.items()
    }
    result = summarize_initializer_seed(arms)
    assert result["delta_vs_medicai"]["upstream_heads"]["RV"] == pytest.approx(0.5)
    assert result["delta_vs_medicai"]["keras_heads"]["RV"] == pytest.approx(0.4)
    arms["keras_heads"]["initial_groups"]["body"] = "upstream_body"
    with pytest.raises(ValueError, match="change only the heads"):
        summarize_initializer_seed(arms)
