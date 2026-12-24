"""Standalone Keras Conv3DTranspose backward reproducer (no MedicAI imports).

# Conv3DTranspose kernel gradient is much slower on JAX than Torch on a T4

## Environment

- Kaggle Linux, Python 3.13, one NVIDIA Tesla T4.
- Keras 3.16.0 and keras-nightly 3.17.0.dev2026122203, tested separately.
- Same runtimes across releases: JAX/jaxlib 0.12.1 (CUDA 12 plugin),
  PyTorch 2.11.0+cu130, and TensorFlow 2.21.0.

## How to reproduce

Run this script in separate processes on the same GPU, using Keras, NumPy,
and the matching GPU runtime. Use a separate environment for keras-nightly.

```sh
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=jax python repro_conv3d_transpose.py
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=torch python repro_conv3d_transpose.py
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow python repro_conv3d_transpose.py
```

The script uses `Conv3DTranspose(64, 2, strides=2, padding="same")` with bias
and `mixed_float16`. The channel-last input is `(2, 32, 32, 32, 128)` and the
output is `(2, 64, 64, 64, 64)`. Each backend gets the same seeded inputs,
weights, and output gradient. It records the forward state once, then times
the input, kernel, and bias gradients together. Results are medians of 16
synchronized calls after 4 warmups, with no optimizer or data loading.
JAX uses `jit`; Torch and TensorFlow use eager execution.

## Observed behavior

The standalone stable run measured **187.32 ms on JAX vs 12.92 ms on Torch**
for all gradients. A separate matched sweep isolated the kernel gradient:

| Keras release | JAX, kernel only | Torch, kernel only |
| --- | ---: | ---: |
| 3.16.0 | 175.31 ms | 11.17 ms |
| 3.17.0.dev2026122203 | 186.63 ms | 11.23 ms |

The v95 notebook contains both runs and the numerical audits:
https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/95

TensorFlow passed the numerical audit, but v95 did not wait for GPU completion
in its TensorFlow timer. This script now synchronizes explicitly. Corrected
TensorFlow GPU timings are not yet available.

## Expected behavior / question

Exact parity between backends is not expected, but the roughly 15x kernel
gradient gap persists after warmup and on nightly. Is this expected for this
shape and dtype, or is there a faster execution path? A matched native
`jax.lax.conv_transpose` VJP is still needed to distinguish a Keras-layer issue
from JAX/OpenXLA lowering or kernel selection.
"""

import os
from statistics import median
from time import perf_counter

import keras
import numpy as np


def main():
    backend = keras.config.backend()
    device = os.environ.get("DEVICE", "gpu")
    size = int(os.environ.get("SPATIAL", "32"))
    policy = "mixed_float16" if device == "gpu" else "float32"
    keras.mixed_precision.set_global_policy(policy)
    dtype = keras.mixed_precision.global_policy().compute_dtype
    rng = np.random.default_rng(19)
    x = rng.standard_normal((2, size, size, size, 128), dtype=np.float32).astype(dtype)
    dy = rng.standard_normal((2, 2 * size, 2 * size, 2 * size, 64), dtype=np.float32)
    dy = (dy * 0.125).astype(dtype)

    if backend == "tensorflow":
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        if device == "gpu" and not gpus:
            raise RuntimeError("No TensorFlow GPU is visible.")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        tf.config.experimental.set_synchronous_execution(True)

    with keras.device(f"{device}:0"):
        layer = keras.layers.Conv3DTranspose(64, 2, strides=2, padding="same")
        model = keras.Sequential([layer])
        model.build(x.shape)
        rng = np.random.default_rng(67)
        model.set_weights(
            [0.025 * rng.standard_normal(tuple(w.shape), dtype=np.float32) for w in model.weights]
        )
        weights = tuple(w.value for w in model.trainable_weights)
        if backend == "jax":
            import jax

            x, dy = jax.device_put((x, dy), jax.devices(device)[0])

            @jax.jit
            def forward(x, w):
                return model.stateless_call(w, (), x)[0]

            y, pullback = jax.vjp(forward, x, weights)
            vjp = jax.jit(lambda f, cotangent: f(cotangent))
            backward = lambda: jax.block_until_ready(vjp(pullback, dy))
            runtime = jax.__version__
        elif backend == "torch":
            import torch

            if device == "gpu" and not weights[0].is_cuda:
                raise RuntimeError("The layer is not on a Torch GPU.")
            x = torch.from_numpy(x).to(weights[0].device).requires_grad_(True)
            dy = torch.from_numpy(dy).to(x.device)
            y = model(x)

            def backward():
                torch.autograd.grad(y, (x, *weights), grad_outputs=dy, retain_graph=True)
                if device == "gpu":
                    torch.cuda.synchronize(x.device)

            runtime = torch.__version__
        elif backend == "tensorflow":
            x, dy = tf.convert_to_tensor(x), tf.convert_to_tensor(dy)
            with tf.GradientTape(persistent=True) as tape:
                tape.watch(x)
                y = model(x)
            tf.test.experimental.sync_devices()

            def backward():
                tape.gradient(y, (x, *weights), output_gradients=dy)
                tf.test.experimental.sync_devices()

            runtime = tf.__version__
        else:
            raise ValueError("Use KERAS_BACKEND=jax, torch, or tensorflow.")

        assert getattr(y.dtype, "name", str(y.dtype).split(".")[-1]) == dtype, y.dtype
        for _ in range(4):
            backward()
        samples = []
        for _ in range(16):
            start = perf_counter()
            backward()
            samples.append(1000 * (perf_counter() - start))
    print(f"keras={keras.__version__}, {backend}={runtime}, {device}, {policy}")
    print(
        f"Conv3DTranspose {tuple(x.shape)} -> {tuple(y.shape)}: {median(samples):.2f} ms backward"
    )


if __name__ == "__main__":
    main()
