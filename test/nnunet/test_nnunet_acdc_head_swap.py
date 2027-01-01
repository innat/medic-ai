import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_head_swap import (
    group_digests,
    mix_initial_weights,
)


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
