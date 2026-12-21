import numpy as np
import pytest

from medicai.trainers.nnunet.data.sampling.dataset import nnUNetDataset
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig


def _loader(tmp_path, patch, strides, task_type="multi_class", ignore_class_ids=()):
    return nnUNetDataset(
        [tmp_path / "case.npz"],
        2,
        patch,
        None,
        TrainingConfig(),
        NetworkConfig(
            spatial_dims=len(patch),
            patch_size=patch,
            n_pooling=len(strides),
            pool_op_kernel_sizes=strides,
        ),
        task_type=task_type,
        ignore_class_ids=ignore_class_ids,
        regions=((1, 4), (4,)) if task_type == "region_based" else (),
    )


@pytest.mark.parametrize("task_type", ["binary", "multi_class"])
def test_categorical_targets_sample_voxel_centers_directly_from_final(tmp_path, task_type):
    strides = [(2, 2)] * 3
    loader = _loader(tmp_path, (8, 8), strides, task_type, ignore_class_ids=(9,))
    rows, columns = np.indices((8, 8))
    foreground = (rows + columns) % 3 == 0
    if task_type == "multi_class":
        mapped = np.where(foreground, 4, rows % 2)
    else:
        mapped = foreground.astype(np.int32)
    mapped[2, 6] = 9
    mapped[3, 7] = 9
    labels = np.stack((mapped, mapped[::-1]), axis=0)[..., None].astype(np.int32)
    targets = loader._make_deep_supervision_targets(labels)

    assert targets["final"] is labels
    assert list(targets) == ["final", "aux_0", "aux_1"]
    np.testing.assert_array_equal(targets["aux_0"], labels[:, 1::2, 1::2])
    np.testing.assert_array_equal(targets["aux_1"], labels[:, 2::4, 2::4])
    assert targets["aux_0"][0, 1, 3, 0] == targets["aux_1"][0, 0, 1, 0] == 9
    assert all(target.dtype == np.int32 for target in targets.values())


def test_anisotropic_region_targets_keep_membership_and_validity_aligned(tmp_path):
    strides = [(1, 2, 2), (2, 2, 2), (2, 2, 2)]
    loader = _loader(tmp_path, (4, 8, 8), strides, "region_based", ignore_class_ids=(9,))
    z, y, x = np.indices((4, 8, 8))
    valid = (z + y + x) % 3 != 0
    core = (y + x) % 3 == 1
    whole = core | (z % 2 == 0)
    region_targets = np.stack((whole & valid, core & valid, valid), axis=-1)
    labels = np.stack((region_targets, region_targets[::-1]), axis=0).astype(np.float32)
    targets = loader._make_deep_supervision_targets(labels)

    np.testing.assert_array_equal(targets["aux_0"], labels[:, :, 1::2, 1::2, :])
    np.testing.assert_array_equal(targets["aux_1"], labels[:, 1::2, 2::4, 2::4, :])
    assert targets["aux_0"].shape == (2, 4, 4, 4, 3)
    assert targets["aux_1"].shape == (2, 2, 2, 2, 3)
    assert all(target.dtype == np.float32 for target in targets.values())


def test_odd_target_shapes_use_rounded_size_and_center_coordinates(tmp_path):
    loader = _loader(tmp_path, (9, 11), [(2, 2), (2, 2)])
    labels = np.arange(9 * 11, dtype=np.int32).reshape((1, 9, 11, 1))
    targets = loader._make_deep_supervision_targets(labels)

    assert targets["aux_0"].shape == (1, 4, 6, 1)
    np.testing.assert_array_equal(targets["aux_0"], labels[:, 1::2, ::2, :])
