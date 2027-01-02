import json

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_shared_brats_artifacts import (
    capture_logits,
    partition_validation,
)


def test_partition_reserves_replay_before_fitting_cleanup():
    assert partition_validation({"train": ["d"], "val": ["a", "b", "c"]}) == (["a", "b"], "c")
    with pytest.raises(ValueError, match="outside the training fold"):
        partition_validation({"train": ["c"], "val": ["a", "b", "c"]})


def test_capture_saves_raw_logits_and_geometry_before_export(tmp_path):
    class Logits:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return values

    values = np.array([[[[-1.25, 2.5]]]], dtype=np.float16)
    properties = {"spacing": np.array([3.0, 1.0, 1.0]), "original_affine": np.eye(4)}

    def export(logits, properties, configuration, plans, dataset, prefix, save_probabilities):
        assert (tmp_path / "case.npz").is_file()
        assert save_probabilities is False
        logits.numpy()[...] = 0
        return prefix

    prefix = str(tmp_path / "case")
    wrapped = capture_logits(export, tmp_path)
    assert wrapped(Logits(), properties, None, None, None, prefix, False) == prefix
    with np.load(tmp_path / "case.npz", allow_pickle=False) as artifact:
        assert artifact["logits"].dtype == np.float16
        np.testing.assert_array_equal(artifact["logits"], [[[[-1.25, 2.5]]]])
        assert json.loads(artifact["properties"].item())["spacing"] == [3.0, 1.0, 1.0]
