import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_heart_forward_parity import (
    compare_plain_forward,
)
from medicai.trainers.nnunet.models.unet import UNet


@pytest.mark.parametrize(
    "shape,kernel,strides",
    [
        ((8, 12), (3, 3), ((2, 2), (2, 2))),
        ((6, 8, 12), (1, 3, 3), ((1, 2, 2), (2, 2, 2))),
    ],
    ids=("even_2d", "anisotropic_3d"),
)
def test_plain_forward_matches_upstream_with_shared_weights(shape, kernel, strides):
    pytest.importorskip("torch")
    pytest.importorskip("dynamic_network_architectures")
    model = UNet(
        spatial_dims=len(shape),
        n_pooling=2,
        base_filters=2,
        max_filters=8,
        pool_op_kernel_sizes=strides,
        conv_kernel_sizes=[kernel] * 3,
    )
    image = np.random.default_rng(34).normal(size=(1, *shape, 1)).astype(np.float32)
    report = compare_plain_forward(model, image)

    assert report["parameter_count"]["medicai"] == report["parameter_count"]["upstream"]
    assert report["first_difference"] is None, report["stages"]


def test_shared_gradient_control_matches_weights_and_momentum():
    pytest.importorskip("torch")
    pytest.importorskip("dynamic_network_architectures")
    pytest.importorskip("nnunetv2.training.loss.dice")
    model = UNet(spatial_dims=2, n_pooling=2, base_filters=2, max_filters=8)
    generator = np.random.default_rng(34)
    image = generator.normal(size=(1, 8, 12, 1)).astype(np.float32)
    target = generator.integers(0, 2, size=image.shape, dtype=np.int32)
    report = compare_plain_forward(model, image, target, steps=3, update_mode="shared_gradients")

    assert len(report["updates"]) == 3
    for row in report["updates"]:
        assert row["errors"]["active_weight"] <= 1e-6
        assert row["momentum_max_abs_error"] <= 1e-6
