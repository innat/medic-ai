# nnU-Net Validation and Benchmarks

MedicAI aims for the upstream nnU-Net workflow, not the same CLI, file layout,
or random number stream. The evidence below covers the single-device
dataset-to-prediction workflow. It does not establish equivalent clinical
performance or guarantee the same speed on different datasets or hardware.

## What passed

| Area | Evidence and limits |
| --- | --- |
| Planning and preprocessing | Compared representative BraTS MRI, thick-slice prostate MRI, and variable-spacing Lung CT plans and caches. Checked spacing-aware geometry, CT/MRI normalization, cubic image resampling, and label handling. This does not certify every plan topology or ResEnc capacity. |
| Planner boundary capacity | Two larger, upstream-matching plain-planner configurations completed synthetic fits with Grain, default augmentation, and deep supervision on a 15 GiB T4. Sampled fit peaks were 9.56 GiB for slice-based 2D and 11.50 GiB for 3D. These are measured peaks on one setup, not planning guarantees; the production estimate is unchanged. |
| Real native 2D capacity | On DRIVE ResEnc M, upstream's `512 x 512`, batch-13 plan fit on a 15 GiB T4 at 12.08 GiB peak sampled device use. MedicAI JAX fit batch 12, but full `fit()` ran out of device memory at batch 13. Separate batch-13 loader and synchronized model-step probes completed, with a 10.60 GiB sampled peak for training followed by validation. Keep the production planning estimate. |
| Full workflow and recovery | Exercised train, checkpoint reload, and export for 2D/3D and real 3D CT cascade workflows. Interrupted NIfTI training recovered the epoch, optimizer state, and keyed sampler in the tested cases. These are workflow tests, not long-training quality comparisons. |
| Postprocessing and export | Shared synthetic binary, multiclass, and region-based fixtures passed. On a real region-based BraTS fold, selected cleanup and disjoint replay masks matched; replayed source-space masks matched and the largest probability error was about `1.2e-7`. Broader real anisotropic and class-wise replay is still open. |
| Sliding windows and TTA | On the same upstream network and held-out BraTS input, tile starts, padding, Gaussian weights, and FP32 stitched logits matched. On one held-out volume using MedicAI smoke-trained checkpoints, mirror and quarter-turn TTA and a two-fold mirror ensemble passed the comparison tolerance. `rot90` is a MedicAI extension and is not enabled by default. |
| Fixed-input training math | Twelve CPU cases compared upstream 2.8.1 and MedicAI on binary, multiclass, and overlapping-region logits in 2D/3D, with and without ignore voxels. Largest per-head loss difference after the constant offset was `2.4e-7`; largest gradient difference was `1.9e-9`. Foreground Dice matched exactly and the largest active-head SGD parameter difference after one update was `1.5e-8`. |
| Native 2D loading | On synthetic matched JAX T4 fits, batch augmentation lowered warm fit time by 57% for the spatial recipe and 29% for the full intensity recipe. Peak loader RSS increased. Real native 2D throughput still needs measurement. |

## What did not pass or improve

- Upstream's native CUDA FP16 window accumulation was not bit-identical to
  the matched FP32 reference. Compare the stitchers at matching precision
  before interpreting numerical differences as geometry bugs.
- The first separate-process one-tile stitch comparison did not reproduce
  the reference mask: 1,252 of 3.18 million voxels changed on one BraTS volume.
  A follow-up T4 run checked identical input tiles and got exact stitched scores
  with both frozen logits and live forwards in the same process. The
  separate-process drift was not reproduced by changing the stitcher alone.
- Four-tile batching improved warm inference only from 2.27 to 2.11 seconds
  on the measured T4 while increasing peak device usage from 4.56 to 11.48 GiB.
  It is not the default. Native upstream took 0.92 seconds in the same
  timing protocol, but used different weights. This is not a Dice comparison.
- A full 3D augmentation recipe fit on a T4 under the measured CT workload;
  local CPU augmentation can still exhaust host memory on larger plans.
  Measure host RSS independently of accelerator memory.

## Compiled Tile Prediction

The follow-up T4 benchmark used eight windows, one tile per call, mixed
precision, and no TTA. The three MedicAI arms used the same frozen weights;
upstream used its own checkpoint and serves as a timing reference only.

| Path | First volume | Warm median | Peak sampled device memory | Device memory after warm inference |
| --- | ---: | ---: | ---: | ---: |
| Upstream Torch | 8.06 s | 0.96 s | 2.28 GiB | 0.72 GiB |
| MedicAI JAX, direct forward | 31.25 s | 2.30 s | 4.56 GiB | 4.56 GiB |
| MedicAI JAX, compiled Keras prediction step | 39.00 s | 3.24 s | 4.56 GiB | 4.56 GiB |
| MedicAI JAX, compiled with diagnostic platform allocator | 51.70 s | 6.02 s | 2.95 GiB | 0.73 GiB |

Compiling the Keras prediction step did not accelerate this case. The default
JAX allocator reported about 0.13 GiB live after warm inference, with about
4.00 GiB retained in its pool and about 2.47 GiB peak live in the compiled arm.
The high post-inference device reading reflects retention in this run, not
evidence of a leak. The platform allocator released memory but increased latency.

An isolated follow-up on the same input measured 223 ms for a resident
direct JAX tile versus 100 ms for bare JAX JIT. Across the eight windows,
bare JIT took 1.23 s, direct JAX took 2.29 s, and the compiled Keras prediction
wrapper took 3.12 s. Upstream took 0.92 s with different weights. Tile
upload/download took about 9.5/22.5 ms in isolation, so transfers alone do
not explain the gap. Compiled mixed-precision logits were not bit-identical
to direct logits; accuracy with trained weights and exported masks was not
measured.

With two short-trained MedicAI folds, separate T4 timing runs confirmed bare
JAX JIT reduced the warm no-TTA window pass from 2.38 to 1.26 seconds versus
direct JAX, with about 4.56 GiB sampled peak device use in both. Two cases
narrowly missed the region agreement gate without TTA. On one case, the
mirrored, quarter-turn, and mirrored two-fold results passed; mirrored bare
JIT also matched the current Keras wrapper's source-space outputs exactly.
This did not measure the warm wrapper speed on trained weights.

The next T4 profile measured the production Keras wrapper at **1.20 s
without TTA** and **6.87 s with mirroring**, excluding preprocessing and
export. A bounded `predict()` alternative reduced API calls from eight to
two but took 1.22 s and increased host RSS from 2.86 to 5.03 GiB; both
sampled peaks were 4.56 GiB on the GPU. Same-process no-TTA exports were
identical. The two-step variants failed on an extra input dimension at the
first convolution, so no grouped speed conclusion is available.

Initializing the wrapper fixed the two-step benchmark. In the follow-up,
grouped prediction took 1.62 s against 1.27 s for the production no-TTA path;
mirrored times were essentially tied at 7.77 and 7.81 s. GPU memory was
similar, but grouped execution added 0.9--1.1 GiB of peak host RSS. The
grouped masks and probabilities matched the in-process production replay.

Mask-only export of fixed scores took about **0.24 s** on each of two cases.
Adding the probability archive raised export time to **2.60--2.68 s**;
compression and writing accounted for about **90%** of that time. The two
export modes produced identical masks.

A subsequent T4 run moved tiling and FP32 blending into one compiled Keras
call per BraTS volume. Same-process exported masks matched exactly. Frozen
tile blending (including transfers) improved from 0.25 s on CPU to 0.11 s
on GPU, but the full warm pass slowed from 1.20 to 3.48 s without TTA and
from 6.77 to 15.77 s with mirroring. Keep production per-tile prediction
and CPU stitching. In the production mirrored run, blending was about
0.26 s; most of the time was in the prediction calls.

Batching two mirror views within each tile took 7.30 s, versus 7.37 s for
production. Warm timings overlapped, sampled VRAM was essentially unchanged,
and the candidate passed the export tolerance but changed 14 mask voxels.
The resident-loop diagnostic showed little added cost from slicing or
blending with mirrors, but its statistics-only graph did not reproduce
production latency. Neither result supports a default change.

Through the same production predictor, pre-staged GPU tiles reduced the
warm window time from 1.16 to 1.14 s without TTA and 7.22 to 7.15 s with
mirroring. The alternating same-process mirror passes saved about 75 ms
inside Keras and returned identical stitched scores. Preloading cost was
excluded, and sampled GPU peaks did not change. Input staging is a small
part of the mirrored pass; the library keeps the existing path.

On the same trained BraTS case, an output-readback probe left the compiled
predictor unchanged and reproduced full tile scores exactly. On resident
tiles, time until scores were ready rose from **0.77 s without TTA** to
**6.42 s with eight mirror views**. Returning 192 MiB of full FP32 scores
to NumPy and the remaining Keras bookkeeping took about **0.11 s** with
mirrors. These timings exclude stitching and export; the slow part is
before readback, not the transfer of the averaged result.

On one T4 with the same preprocessed BraTS volume and tile grid, upstream
Torch took **0.95 s without TTA / 7.38 s with mirrors**. MedicAI JAX took
**1.24 s / 7.79 s**, and MedicAI Torch took **1.77 s / 11.04 s**. This is
warm window time, including native stitching, not preprocessing or export.
Mirroring added 6.43 s upstream and 6.54 s in MedicAI JAX. Peak sampled
device use was 2.28 GiB upstream versus 4.57 GiB for MedicAI JAX. Different
checkpoints, final downsampling strides, and accumulation policies limit
what this comparison can attribute to the backend.

Twelve additional warm pairs on the same BraTS fixture measured **7.92 s**
for MedicAI JAX and **7.71 s** for upstream with mirrors. Post-volume GPU
memory remained flat across all 24 observations for each engine (4.57 GiB
and 0.72 GiB, respectively). The isolated upstream no-TTA stitch replay
took about **54 ms**, including tile handling and result return, compared
with **0.95 s** for its native no-TTA pass.

On anisotropic ACDC MRI, both implementations chose the same recorded 2D
and 3D plan settings and scored all ten holdout frames per configuration
after the benchmark fixture reconciled contradictory NIfTI headers. This
was one short epoch; it verified the workflow, not segmentation quality.
In a separate CPU audit, both engines matched per-case spacing, cropped
shape, and retained fraction on all 30 frames. Foreground intensity
statistics were close, not exact; the native MRI sampling policies differ.

An eight-epoch paired follow-up on one T4 used the same 30-volume fixture,
patient split, `20 x 256 x 224` patch, and batch of two. Each epoch used
64 training and eight validation batches. MedicAI resumed in a fresh
process after epoch three, reused all 30 cached cases, and matched the
saved model and optimizer state exactly (187 updates at interruption,
507 at completion).

| Measurement | MedicAI JAX | Upstream nnU-Net |
| --- | ---: | ---: |
| Median warm epoch | 53.00 s | 29.88 s |
| Peak sampled VRAM | 8.57 GiB | 4.53 GiB |
| Held-out foreground Dice | 0.224 | 0.692 |
| Held-out RV / MYO / LV Dice | 0.000 / 0.000 / 0.671 | 0.590 / 0.674 / 0.813 |

This verifies recovery, not quality parity. MedicAI's final patch validation
Dice was also about 0.22, so the gap was already visible before source-space
export. The short run does not establish final model quality or identify
the cause; compare class exposure, matched training batches, and early
optimizer updates before drawing a conclusion. Epoch timings include
validation and use each engine's own timing boundary.

The follow-up frozen-batch benchmark uses two unaugmented training batches
with RV, myocardium, and LV present. Both engines repeat identical arrays
and deep-supervision targets at a fixed learning rate. Class overlaps,
prediction volumes, and optimizer updates are recorded from initialization
through 128 steps. This removes preprocessing and sampling differences
from the fit comparison, but keeps each engine's architecture,
initialization, and native mixed-precision training math.

A shared-logit ACDC replay produced identical source-space masks and
geometry for ten resampled volumes. Two individual probability values
exceeded the `1e-5` comparison tolerance, without changing any mask voxel.
Learned cleanup agreed on selecting no rules. Explicit class-wise cleanup
differed by two voxels on each of two held-out frames in the initial run.
MedicAI now retains all largest-component ties, as upstream does. A new
frozen fold matched all ten exported masks and all four explicit cleanup
masks. None of the replay masks contained a largest-component tie; local
regressions cover that case. The prior export resize had a maximum
probability error of `1.54e-5`. Production source-space export now uses
integer half-pixel coordinates and passes the `1e-5` tolerance on all ten
archived ACDC volumes with Keras JAX and Torch on CPU (maximum probability
error `3.58e-7`, identical masks and matching geometry). Torch also passed
synthetic binary, multiclass, region-based, and anisotropic export
fixtures. Preprocessing and cascade prior alignment use their existing grids.

## What to measure next

- If optimizing inference further, match model topology and report stitch
  precision separately. Input staging and output readback were not the
  main mirror costs, and the matched-grid JAX mirror time was already close
  to upstream on the measured BraTS case.
- Extend the fixed-logit evidence to matched model fits, update trajectories,
  and mixed-precision resume. The CPU audit did not compare model weights,
  inactive-head optimizer behavior, or independent augmentations. Recheck the
  default intensity recipe on real native 2D and thick-slice or cascade cases
  before declaring it universally equivalent in capacity or accuracy.
- Verify real anisotropic and class-wise replay, broader GPU TTA coverage,
  and longer matched workflows before release. For data parallelism,
  use [Keras `DataParallel`](https://keras.io/api/distribution/data_parallel/)
  as the JAX starting point. Still validate global batch and Dice reductions,
  Grain sharding, and checkpoint recovery on more than one device.

Runnable probes are under `benchmarks/trainer_benchmark/nnunet/`. Each report
should identify the revision, dataset and fold, configuration, precision,
TTA, backend, and cold versus warm timings. Preserve the first failing stage
and its tolerance instead of relying on one aggregate Dice score.
