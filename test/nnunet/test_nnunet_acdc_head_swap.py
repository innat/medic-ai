from argparse import Namespace

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_frozen_fit import weight_digest
from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_head_swap import (
    group_digests,
    load_initialization,
    mix_initial_weights,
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
