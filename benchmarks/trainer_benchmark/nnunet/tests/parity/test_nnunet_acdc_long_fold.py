import pytest

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_long_fold import (
    verify_epoch_updates,
)


def test_acdc_fold_checks_every_epoch_even_if_the_final_update_count_matches():
    rows = [{"epoch": index, "optimizer_updates": (index + 1) * 64} for index in range(8)]
    verify_epoch_updates(rows, epochs=8, steps=64)

    rows[2]["optimizer_updates"] -= 1
    with pytest.raises(RuntimeError, match="requested optimizer updates"):
        verify_epoch_updates(rows, epochs=8, steps=64)


def test_epoch_probe_accepts_skipped_updates_but_not_an_extra_update():
    rows = [{"epoch": 0, "optimizer_updates": 63}, {"epoch": 1, "optimizer_updates": 127}]
    verify_epoch_updates(rows, epochs=2, steps=64, allow_skipped=True)
    rows[1]["optimizer_updates"] = 128
    with pytest.raises(RuntimeError, match="budget"):
        verify_epoch_updates(rows, epochs=2, steps=64, allow_skipped=True)
