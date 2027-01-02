# nnU-Net Tests

| Folder | Coverage |
| --- | --- |
| `data/` | Manifests, fingerprints, preprocessing, and cache contracts |
| `planning/` | Configuration planning and cross-validation splits |
| `sampling/` | Patch selection, padding, targets, and deterministic data streams |
| `transforms/` | Training augmentation and cascade transforms |
| `models/` | Network architectures, model outputs, and decoder implementations |
| `training/` | Compile, objectives, metrics, fit, distribution, and resume |
| `inference/` | Sliding windows, TTA, export, evaluation, and postprocessing |
| `workflows/` | End-to-end 2D, 3D, and cascade workflows |
| `benchmarks/parity/` | Upstream comparisons, fixed-input replays, and parity tooling |
| `benchmarks/performance/` | Benchmark and profiling tooling |

From the repository root, run the entire suite or just the library tests:

```sh
python -m pytest test/nnunet
python -m pytest test/nnunet --ignore=test/nnunet/benchmarks
```

Set `KERAS_BACKEND` before running pytest. Tests that need an optional
dependency or multiple devices can skip when those requirements are not met.
