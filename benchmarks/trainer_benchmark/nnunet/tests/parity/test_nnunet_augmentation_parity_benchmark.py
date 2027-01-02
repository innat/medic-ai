import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_parity import (
    compare_tensor,
    run,
)


@pytest.mark.unit
def test_augmentation_report_distinguishes_dtypes_roundoff_and_shapes():
    integer = np.array([0, 1, 2], dtype=np.int32)
    assert compare_tensor(integer, integer.astype(np.int16))["match"]
    assert compare_tensor(integer, integer + 0.000001, tolerance=1e-5)["match"]
    report = compare_tensor(integer, np.array([0, 2, 2]))
    assert not report["match"] and report["different_elements"] == 1
    assert compare_tensor(integer, integer[:2]) == {"match": False, "shapes": [[3], [2]]}


@pytest.mark.integration
def test_fixed_augmentation_matches_upstream_on_synthetic_crops():
    pytest.importorskip("torch")
    pytest.importorskip("nnunetv2")
    pytest.importorskip("batchgeneratorsv2")
    cases = run(jit_compile=False)["cases"]
    for name in ("native_2d", "native_3d", "dummy_2d"):
        for mode, outputs in cases[name]["modes"].items():
            assert all(tensor["match"] for tensor in outputs.values()), (name, mode, outputs)
    # Mixed odd/even crops are covered here without affine perturbations.
    report = cases["mixed_parity_2d"]["modes"]["disabled"]
    assert all(tensor["match"] for tensor in report.values()), report
