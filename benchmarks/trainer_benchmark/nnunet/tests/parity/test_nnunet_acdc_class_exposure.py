import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_class_exposure import Exposure


@pytest.mark.unit
class TestACDCClassExposure:
    def test_distinguishes_crop_augmentation_and_auxiliary_loss(self):
        exposure = Exposure((2, 2, 2))
        expanded = np.zeros((4, 2, 2), dtype=np.int16)
        expanded[0, 0, :2] = (-1, 3)
        expanded[1, 0, :2] = (1, 2)
        final = np.zeros((2, 2, 2, 1), dtype=np.int32)
        final[0, 0, :2, 0] = (2, 3)
        coarse = np.full((1, 1, 1, 1), 2, dtype=np.int32)

        exposure.record(
            "patient001", True, exposure.crop(expanded), {"final": final, "aux_0": coarse}
        )

        result = exposure.summary({"patient001"}, 1)["by_foreground_slot"]["forced"]
        assert result["expanded"]["padding"] == 1
        assert result["expanded"]["present"]["LV"] == 1
        assert result["center"]["present"]["LV"] == 0
        assert result["final"]["losses"] == {"RV": 1, "MYO": 0, "LV": 0}
        assert result["final"]["gains"] == {"RV": 0, "MYO": 0, "LV": 1}
        assert result["aux_0"]["losses"] == {"RV": 0, "MYO": 0, "LV": 1}

    def test_rejects_invalid_labels_and_wrong_sample_count(self):
        with pytest.raises(ValueError, match="label ID"):
            Exposure.count(np.array([4], dtype=np.int32))
        with pytest.raises(ValueError, match="sample budget"):
            Exposure((2, 2, 2)).summary({"patient001"}, 1)
