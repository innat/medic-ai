import keras
import numpy as np
import pytest

from medicai.transforms import ShiftIntensity


@pytest.mark.unit
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Tests JAX CPU JIT boundaries.")
@pytest.mark.parametrize(
    "mode, expected_barriers",
    [("barrier_jit", [1]), ("no_barrier_jit", [0]), ("staged_jit", [0, 0])],
    ids=["barrier", "no-barrier", "staged"],
)
def test_benchmark_compilation_boundaries(mode, expected_barriers):
    from benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_jit import (
        _boundary_compose,
    )

    with keras.device("cpu"):
        compose = _boundary_compose(
            [ShiftIntensity("image", offset=1.0, input_layout="HWC") for _ in range(2)], mode
        )
        sample = {"image": keras.ops.zeros((4, 4, 1), dtype="float32")}
        modules = getattr(compose, "stages", (compose,))
        counts = [
            stage._get_compiled_forward()
            .lower(sample)
            .as_text()
            .count("stablehlo.optimization_barrier")
            for stage in modules
        ]
        assert counts == expected_barriers
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(compose(sample)["image"]), 2.0)
