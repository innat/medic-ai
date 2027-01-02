import pytest

from benchmarks.trainer_benchmark.nnunet.inference.nnunet_postprocessing_parity import (
    _fixture,
    compare_postprocessing,
)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("task", "expected_rules"),
    [("binary", [[1]]), ("multiclass", [[1], [2]]), ("regions", [[1, 2, 4]])],
)
def test_shared_masks_match_upstream_fit_and_replay(tmp_path, task, expected_rules):
    pytest.importorskip("nnunetv2")
    inputs = _fixture(tmp_path / "inputs", task)
    result = compare_postprocessing(*inputs, {"image_reader_writer": "NibabelIO"}, tmp_path / "run")
    assert result["upstream_rules"] == result["medicai_rules"] == expected_rules
    assert result["metrics"]["before"]["matches"]
    assert result["metrics"]["after"]["matches"]
    assert result["cases"]["held_out"]["holdout.nii.gz"]["different_voxels"] == 0
    assert result["matches"]


@pytest.mark.integration
def test_shared_mask_replay_rejects_fit_cases(tmp_path):
    pytest.importorskip("nnunetv2")
    predictions, references, _, dataset = _fixture(tmp_path / "inputs", "binary")
    with pytest.raises(ValueError, match="disjoint"):
        compare_postprocessing(
            predictions,
            references,
            predictions,
            dataset,
            {"image_reader_writer": "NibabelIO"},
            tmp_path / "run",
        )
