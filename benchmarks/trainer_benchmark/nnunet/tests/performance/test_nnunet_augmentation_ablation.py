import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_augmentation_ablation import (
    center_patch,
    common_patch_shape,
)


@pytest.mark.unit
def test_shared_crop_fits_both_policies_without_shifting_the_target_center():
    shape = common_patch_shape((4, 7, 8), (4, 13, 10), (4, 12, 13))
    assert shape == (4, 13, 14)
    image = np.arange(np.prod(shape), dtype=np.float32).reshape((*shape, 1))
    expected = image[:, 3:10, 3:11, :]
    np.testing.assert_array_equal(center_patch(image, (4, 7, 8)), expected)
    with pytest.raises(ValueError, match="central patch"):
        center_patch(image, (4, 15, 8))
