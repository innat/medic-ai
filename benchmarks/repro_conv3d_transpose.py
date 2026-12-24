"""Conv3DTranspose backward is much slower on JAX in mixed float16.

## Reproduce

Run this script on a GPU with Keras nightly `3.17.0.dev2026122203` and each
backend in a separate process:

```sh
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=jax python repro_conv3d_transpose.py
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=torch python repro_conv3d_transpose.py
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow python repro_conv3d_transpose.py
```

The layer maps `(2, 32, 32, 32, 128)` to `(2, 64, 64, 64, 64)` using a
kernel size of 2, stride 2, `same` padding, and `mixed_float16`. The timings
are medians of 16 synchronized backward calls after 4 warmups. The forward
pass is excluded; each call computes input, kernel, and bias gradients.

## Results

| Backend | Runtime version | Median backward |
| --- | --- | ---: |
| JAX (JIT) | `0.11.1` | 177.00 ms |
| Torch (eager) | `2.11.0+cu130` | 2.02 ms |
| TensorFlow (eager) | `2.21.0` | 1.99 ms |

Is this JAX slowdown expected for this shape and precision?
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
