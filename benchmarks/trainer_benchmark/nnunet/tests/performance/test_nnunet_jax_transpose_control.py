from dataclasses import replace

import keras
import pytest

from benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_transpose_control import _compare_case
from benchmarks.trainer_benchmark.nnunet.training.nnunet_operator_profile import _cases

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("policy", ["float32", "mixed_float16"])
def test_native_and_padded_transpose_match_keras_values_and_vjps(tmp_path, policy):
    if keras.config.backend() != "jax":
        pytest.skip("Requires the JAX backend.")
    jax = pytest.importorskip("jax")
    device = jax.devices("cpu")[0]
    previous = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy(policy)
    try:
        with keras.device("cpu"):
            case = replace(
                _cases(1, 4)[1],
                input_shape=(1, 2, 3, 4, 128),
                output_shape=(1, 4, 6, 8, 64),
            )
            report = _compare_case(
                case, device, tmp_path, warmup=1, steps=2, include_explicit_padding=True
            )
    finally:
        keras.mixed_precision.set_global_policy(previous)

    assert set(report["relative_l2"]) == {"output", "input", "kernel", "bias", "kernel_only"}
    assert max(report["relative_l2"].values()) <= 0.001
    assert set(report["explicit_padding_relative_l2"]) == set(report["relative_l2"])
    assert max(report["explicit_padding_relative_l2"].values()) <= 0.005
    assert report["passes"]
    assert report["controls"]["output_dtype"] == (
        "float16" if policy == "mixed_float16" else "float32"
    )
    for arm in ("native", "keras", "explicit_padding"):
        timing = report["arms"][arm]["kernel_backward"]
        assert timing["warmup_calls"] == 1 and timing["timed_calls"] == 2
        assert report["arms"][arm]["forward_backward"]["timed_calls"] == 2
        assert set(report["arms"][arm]["compiled_memory_bytes"]) == {
            "forward",
            "backward",
            "kernel_backward",
            "forward_backward",
        }
        assert "stablehlo.convolution" in (tmp_path / f"{arm}_kernel.stablehlo.mlir").read_text()
        assert (tmp_path / f"{arm}_kernel.optimized.hlo.txt").is_file()
