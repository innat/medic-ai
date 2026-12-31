import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_augmentation_parity import (
    LabelContract,
    target_contract,
)
from benchmarks.trainer_benchmark.nnunet.nnunet_real_patch_parity import compare_patch, crop_patch
from benchmarks.trainer_benchmark.nnunet.nnunet_update_parity import compare_rows, frozen_inputs

pytestmark = pytest.mark.unit


def test_real_patch_crop_preserves_source_ignore_separately_from_padding():
    label = np.arange(35).reshape(5, 7) % 3
    image, mask, lower = crop_patch(label[..., None], label, (4, 4), (2, 2), padded=True)
    assert image.shape == (4, 4, 1)
    assert mask.shape == (4, 4)
    assert lower[-1] == -1
    assert np.all(mask[:, 0] == -1)
    assert np.any(mask[:, 1:] == 2)


def test_fixed_patch_audit_uses_production_mirror_order_and_region_targets():
    pytest.importorskip("nnunetv2")
    pytest.importorskip("batchgeneratorsv2")
    pytest.importorskip("torch")
    image = (np.arange(10 * 12) / 10).astype(np.float32).reshape(10, 12, 1)
    label = (image[..., 0] // 2).astype(np.int32) % 4
    label[:, 0] = -1
    contract = LabelContract((-1, 0, 1, 2, 3), "region_based", ((1, 2), (2,)), 3)
    comparisons = compare_patch(
        image, label, (8, 9), (1, 1), contract, dummy=False, jit_compile=False
    )
    assert target_contract((8, 9), False)[0] == [(2, 2), (2, 2)]
    for mode in ("disabled", "flip", "brightness"):
        assert all(
            comparisons[mode][output]["match"]
            for output in ("image", "raw_label", "final", "aux_0", "aux_1")
        )


def test_update_inputs_use_the_same_ignore_ids_and_auxiliary_targets():
    med, up = frozen_inputs("binary", 2, 2)
    for (x, targets), (y, reference) in zip(med, up, strict=True):
        np.testing.assert_array_equal(x, y)
        for actual, expected in zip(targets.values(), reference, strict=True):
            np.testing.assert_array_equal(actual, np.moveaxis(expected, 1, -1))
    assert np.any(med[0][1]["final"] == 2)


def test_update_audit_keeps_early_optimizer_drift_visible():
    first = {
        "step": 1,
        "weight": [np.zeros(1)],
        "momentum": [np.ones(1)],
        "loss": 1.0,
        "dice": 0.5,
        "lr": 0.01,
        "reference_gradient_norm": 14,
    }
    second = {**first, "step": 2, "reference_gradient_norm": 2}
    report = compare_rows([{**first, "momentum": [np.zeros(1)]}, second], [first, second])
    assert not report["all_steps_match"]
    assert report["updates"][0]["mismatches"] == ["momentum"]
    assert report["updates"][1]["mismatches"] == []
    assert report["reference_clipped_steps"] == 1
