import keras
import pytest

from benchmarks.nnunet_jax_transpose_control import _compare_case
from benchmarks.nnunet_operator_profile import _cases

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("policy", ["float32", "mixed_float16"])
def test_native_transpose_matches_keras_values_and_vjps(tmp_path, policy):
    if keras.config.backend() != "jax":
        pytest.skip("Requires the JAX backend.")
    jax = pytest.importorskip("jax")
    device = jax.devices("cpu")[0]
    previous = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy(policy)
    try:
        with keras.device("cpu"):
            report = _compare_case(_cases(1, 4)[1], device, tmp_path, warmup=1, steps=2)
    finally:
        keras.mixed_precision.set_global_policy(previous)

    assert set(report["relative_l2"]) == {"output", "input", "kernel", "bias", "kernel_only"}
    assert max(report["relative_l2"].values()) <= 0.001
    assert report["controls"]["output_dtype"] == (
        "float16" if policy == "mixed_float16" else "float32"
    )
    for arm in ("native", "keras"):
        timing = report["arms"][arm]["kernel_backward"]
        assert timing["warmup_calls"] == 1 and timing["timed_calls"] == 2
        assert "stablehlo.convolution" in (tmp_path / f"{arm}_kernel.stablehlo.mlir").read_text()
        assert (tmp_path / f"{arm}_kernel.optimized.hlo.txt").is_file()
