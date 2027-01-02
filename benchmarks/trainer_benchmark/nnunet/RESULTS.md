# nnU-Net Experiment History

Historical protocols and results. Start with the [benchmark index](README.md) for runnable entry points.

## Paired Pre-fit Cohorts

The CPU audit compared MedicAI (Keras 3.16.0/JAX) and nnU-Net 2.8.1 on
67 cases across eight cohorts. All per-case cropped shapes and spacings
matched, and all 35 sampled case/configuration pairs had the same cache grid.
This does not require identical independently sampled intensity statistics.

| Cohort | Result on the sampled cases |
| --- | --- |
| BraTS, MSD Heart, DRIVE, ISIC, BUSI | Checked plan fields matched. Cached images were identical and labels matched after cleaning synthetic `-1` padding. The BUSI cache sample contained only benign cases. |
| MSD Spleen | Checked plan fields matched. Cache images were within `1e-5`; labels differed in four of six case/configuration pairs after padding cleanup. |
| BTCV | Low-res patch was `80 x 160 x 160` in MedicAI versus `96 x 160 x 160` upstream. Cache images were within `1e-5`; labels differed in all six pairs. |
| Vesuvius | Checked plan fields matched. CT mean from the fingerprint was `116.61` versus `107.26` upstream. Cache intensities differed in all six pairs (max absolute error `0.258`), and low-res labels differed in both pairs. |
| ACDC | Not compared in this run. The 10-frame staging request supplied one patient per diagnostic group; the reused split helper requires two. |

The separate deterministic training-math audit passed all 12 fixtures
(loss/gradient, pooled Dice, deep-supervision weights and one SGD update).
Disabled augmentation and fixed flip, zoom and rotation matched on three
same-parity fixtures with JAX JIT. A mixed odd/even 2D crop differed even
with augmentation disabled. These checks did not run a real-data fit or
verify export, quality or speed parity.

### Planner, Crop, and Preprocessing Replay

On the updated planner, all six real-data cohorts (BTCV, BraTS, Heart,
DRIVE, ISIC, BUSI) matched the checked plan fields. BTCV selected the
upstream `96 x 160 x 160` low-res patch. BraTS and Heart also passed the
sampled cache checks. All 69 plain and 67 ResEnc M sweep entries matched
upstream. A separate 15-case JAX JIT audit matched all checked image,
label and auxiliary outputs, including mixed-parity crops with the affine
disabled. Forced affine on mixed-parity patches and real borders remain open.

The preprocessing replay kept the baseline planner and pinned
nnU-Net 2.8.1, batchgenerators 0.25.6, and batchgeneratorsv2 0.3.10.
Using the same cropped label arrays and grids reproduced all 21 changes
on ACDC, 1,407 on Spleen, and 1,016 on BTCV across their sampled
case/configuration pairs. Of Vesuvius's 53 low-res changes, 27 remained on
identical inputs and 26 resulted from collapsing synthetic `-1` before
interpolation rather than afterward. This separates the resampling rule
from the padding convention; it is not a production label fix.

Shared upstream CT statistics closed the Vesuvius intensity gap: max error
fell from `0.258` to under `1.44e-6` at low resolution, and both full-res
and slice-wise `2d` matched exactly. Spleen and BTCV shared-statistics
controls also met the `1e-5` gate. The native fingerprint policy still needs
verification against shared voxels before declaring parity.

### Native Preprocessing Follow-up

With the final-head planner, largest-membership resampler, preserved
synthetic padding during interpolation, and positive-ID CT calibration,
all 87 fingerprint geometries and the checked plan fields across nine
cohorts matched. All 47 cache grids and images passed the `1e-5` image
gate, and 45 of 47 label pairs matched exactly after synthetic padding
cleanup. ACDC matched on all 12 pairs and BTCV on all six. BUSI's cache
sample included benign, malignant, and normal cases, all exact.

The strict label gate remains open for Spleen `case_spleen_12` in the
slice-wise `2d` configuration (1 of 41,832,168) and Vesuvius `1006462223`
at `3d_lowres` (20 of 8,364,820, all between background and foreground).
Vesuvius independently computed the same common CT statistics as upstream.
All six image comparisons passed without sharing statistics; the maximum
error was `1.43e-6` at low resolution. These are sampled pre-fit results only.

The targeted local label replay reproduced all 20 Vesuvius differences
on the shared cropped label map. At every changed coordinate, the exact
half-pixel memberships tie and both nearest-neighbor lookups choose the
same ID. Upstream FP64 memberships split the tie by at most `3.56e-14`.
For example, at `(61, 161, 141)` the exact background and foreground
scores are both `1/2`. Upstream scores them as `0.4999999999999858` and
`0.5000000000000142`, respectively. Spleen's lone voxel at `(124, 249, 99)`
also has exact scores of `1/2`; upstream assigns `0.4999999999999716` and
`0.5000000000000284` and also picks a different nearest ID there. Both
native label choices were reproduced on each shared crop. The strict
label gate is unchanged.

The Linux/JAX replay reproduced the complete local Windows/Torch score
traces at all 21 coordinates, including both nearest-label lookups and
native winners. The upstream scores also matched across the tested SciPy
versions (1.16.3 and 1.18.1). Neither replay found an unexplained label
change in these two cache grids.

### Fixed Training Inputs and Affine Center

The JAX JIT/PyTorch shared-projection replay matched all 144 updates
across 12 binary, multiclass, and region-based 2D/3D fixtures, including
ignore IDs and 12 reference gradient-clipping events. Pooled Dice was
exact; maximum errors were `4.77e-7` for weights, `6.20e-6` for momentum,
and `1.20e-6` for running loss. This check uses identical starting weights,
fixed batches, and the production MedicAI epoch schedule, not full U-Net fits.

Real-patch runs covered all nine cohorts, including a grayscale BUSI sample
with two source masks. Disabled augmentation, mirroring, brightness,
contrast, and gamma matched on the sampled patches. Forced zoom and
rotation differed on mixed-parity padded patches. On same-parity patches,
BraTS rotation and Spleen zoom exceeded the `1e-5` image threshold slightly
(maximum errors `1.12e-5` and `1.16e-5`); their labels and targets matched.

An A/B replay kept the same archived inputs from BraTS, ACDC, BTCV, DRIVE,
and Vesuvius and shifted only the active affine grid to the geometric
center. All 12 mixed-parity zoom/rotation comparisons then passed (images
within `1e-5`, exact raw labels). The half-voxel correction is benchmark-only;
it does not resolve the separate same-parity image residuals or certify
random augmentation, masked normalization, or native batch staging.

The expanded replay used 21 archived patches across all nine cohorts.
Windows/Torch and Linux/JAX JIT matched candidate labels and padding masks
in all 42 forced zoom and rotation cases. The same four image comparisons
missed the `1e-5` threshold on both. The largest miss was a padded Spleen
rotation (`1.46e-5` Torch, `1.24e-5` JAX). The candidate remains out of production.

### Fixed-Weight Heart U-Net

On `case_la_003`, a `32 x 64 x 64` audit patch retained the planned Heart
depth, kernels, and filter widths. Both networks used the same two-channel
head and weights (30,785,994 parameters each). Keras's implicit SAME pad
diverged at the first strided encoder stage (max error `5.60`), producing
`1.03` final-logit error. Explicit symmetric downsampling padding reduced
final-logit error to `6.32e-6`. All heads met their forward tolerances.

On Torch CPU, one of three frozen SGD updates met all gates. Loss, Dice, and
LR were inside tolerance on every step, but the active weights differed by
`1.995e-5` and `3.295e-5` on steps 2 and 3 against a `1e-5` gate. Linux/JAX
CPU also passed all forward checks (final error `4.89e-6`) and passed steps
1 and 2, then missed the weight gate (`1.79e-5`) at step 3. On both backends,
the last-step weight drift peaked in the first stem convolution; upstream
gradient norms were below the clipping threshold of 12 throughout. This is
not a long fit, a GPU capacity check, or a native binary-head comparison.

The controls reset both arms to the same upstream weights and momentum before
each step. With independently computed gradients, all three updates passed
on Windows/Torch and Linux/JAX CPU; maximum weight differences were `3.59e-6`
and `8.94e-7`, respectively. Feeding the same raw gradients reduced errors
to at most `7.45e-9` in weights and `3.73e-9` in momentum across both backends.
This points to accumulation along the independently computed trajectory, not
a different optimizer update. The uninterrupted trajectory still misses
its strict gate.

### Bounded Heart GPU Fold

Both arms used the same ten cases (eight training, two held out), the native
`80 x 192 x 160` patch and batch size 2, and one T4 at a time. Per-case
fingerprint geometry, plan spacing, patch, batch, kernels, strides, filter
widths, and normalization policy matched. Each arm completed four epochs
with 32 updates and eight validation steps per epoch. The final checkpoints
exported valid source-space NIfTI masks without TTA.

| Measure | MedicAI JAX | Upstream PyTorch |
| --- | ---: | ---: |
| Held-out Dice, `case_la_003` | 0.8502 | 0.8123 |
| Held-out Dice, `case_la_014` | 0.8074 | 0.8612 |
| Mean held-out Dice | 0.8288 | 0.8368 |
| Preprocessing wall time | 37.8 s | 20.2 s |
| Median warm epoch (epochs 2-4) | 47.1 s | 27.8 s |
| End-to-end prediction and export (two cases) | 85.5 s | 38.4 s |

The run uses independent initialization and augmentation draws, with native
sigmoid and two-class softmax heads respectively. Two held-out cases are not
enough to establish quality parity. The epoch totals do not separate loader,
model, and validation time, and export timings are not sliding-window-only.

### Heart Fit Phase Profile

The same native Heart fold ran on one T4 per arm, with one cold epoch and two
measured epochs (32 updates and eight validation batches each). Checkpoints
are excluded from the phase totals below.

| Warm median per epoch | Upstream PyTorch | MedicAI JAX, unfenced | MedicAI JAX, loss synchronized |
| --- | ---: | ---: | ---: |
| Training phase | 26.75 s | 42.19 s | 42.21 s |
| Training iterator wait | 0.001 s | 0.309 s | 0.129 s |
| Validation phase | 2.09 s | 2.29 s | 2.29 s |
| Train plus validation | 28.84 s | 44.49 s | 44.50 s |
| Checkpoint writes | 0.26 s | 0.58 s | 0.58 s |

About 15.4 s of the 15.6 s comparable warm gap fell in the training phase.
Visible loader waits, validation, and checkpoint writes cannot explain most
of it. Synchronizing the JAX loss did not materially change epoch time;
the synchronized post-read steps took 42.02 s in total. These timings include
transfers, loss, backward pass and optimizer work; they do not identify an
individual GPU kernel. The next control switches only the four eligible
stride-two decoder blocks to the existing JAX shuffle kernel. The deepest
anisotropic upsample and validation stay native.

The decoder A/B completed all 96 updates per arm on the same T4. Only stages
1-4 switched to shuffle. Median warm training fell from `41.17 s` to
`26.15 s` (36.5%); train plus validation fell from `43.41 s` to `28.34 s`.
The four-stage candidate nearly matched the separate upstream training
measurement (`26.75 s`). Training iterator wait stayed near `0.13 s`, and
validation stayed near `2.2 s`. Final sampled validation loss was `0.3202`
with native upsampling and `0.3174` with shuffle. This isolates a large
decoder cost on this plan, but sampled loss does not establish held-out
quality, so the production default is unchanged.

### Heart Decoder Held-Out Check

Both MedicAI arms completed six epochs and 288 updates on the same T4,
with the same case split, native plan, seed, and augmentation. Native
inference produced valid source-grid NIfTI masks for both held-out cases.

| Measure | Native decoder | Eligible-stage shuffle |
| --- | ---: | ---: |
| Dice, `case_la_003` | 0.8764 | 0.8527 |
| Dice, `case_la_014` | 0.8174 | 0.8650 |
| Mean held-out Dice | 0.8469 | 0.8589 |
| Median warm epoch, including validation | 65.32 s | 43.82 s |

Eligible-stage shuffle retained the speed benefit. The individual Dice
changes went in opposite directions; this bounded comparison does not
establish a general quality improvement or change the default.

### Corrected ACDC Fold

The paired rerun used 30 volumes, the same patient-grouped split, aligned
spacing, a `20 x 256 x 224` patch, and batch size 2. Both arms completed
eight epochs at 64 training updates and eight validation batches per epoch.
Held-out source-space scores were:

| Mean Dice | MedicAI JAX | Upstream PyTorch |
| --- | ---: | ---: |
| RV | 0.000 | 0.569 |
| Myocardium | 0.184 | 0.691 |
| LV | 0.676 | 0.809 |
| Foreground mean | 0.287 | 0.690 |

Myocardium was no longer zero, but the corrected plain U-Net did not close
the gap. Final patch validation Dice was 0.280 in MedicAI versus an upstream
per-class mean of 0.693. These patches were sampled independently, but the
gap is already visible before source-space export.

### ACDC Native Class Exposure

The CPU audit verified the corrected fold's 30 source volumes, reconciled
affines, and patient splits. Both engines had the same target spacing, final
patch grid, batch size, and deep-supervision grids. The 128 training and 48
validation patches per engine covered every volume in their respective splits.

| Target statistic | MedicAI JAX | Upstream PyTorch |
| --- | ---: | ---: |
| Train full-resolution patches containing all three classes | 128/128 | 128/128 |
| Validation full-resolution patches containing all three classes | 48/48 | 48/48 |
| RV present at the coarsest training target | 126/128 | 127/128 |
| Train full-resolution RV / MYO / LV voxel share | 1.00% / 0.95% / 0.89% | 0.82% / 1.02% / 0.91% |

No class disappeared between the unwarped center and the final target, in
either random or foreground-forced slots. Both engines lost RV only at the
coarsest training scale, in two vs. one foreground-forced patches. The enlarged
training crops differ (`20 x 360 x 314` vs. `20 x 301 x 301`) and draws were
independent. This rules out gross class starvation in the observed stream, not
spatial or intensity augmentation differences. The next diagnostic is a
full-network replay with shared initial weights and the same frozen real batches,
comparing logits, loss, gradients, and updates in FP32 before mixed precision.

A small CPU smoke test ran the full networks on a three-volume synthetic
fixture (`16 x 40 x 40`, batch 2). Over two FP32 updates, the maximum absolute
differences were `5.4e-5` for logits, `2.4e-7` for the offset-adjusted objective,
`8.5e-5` for raw gradients, and `1.7e-6` for active weights. Patch Dice was
identical. The zero-weight coarsest head had a zero Keras gradient but still
received weight decay; upstream skipped the parameter entirely. Its maximum
weight drift was `6.9e-7`. The real native-grid replay is a separate check.

### ACDC Full-Network FP32 Replay

On a single T4, both native networks completed two updates on the corrected
ACDC split (`20 x 256 x 224`, batch 2, augmentation off). The mapped initial
weights and both frozen batches agreed by SHA-256. All comparisons were finite.

| Comparison | Step 1 | Step 2 |
| --- | ---: | ---: |
| Maximum logit error across all heads | `5.48e-5` | `1.19e-2` |
| Offset-adjusted loss absolute error | `1.81e-4` | `9.52e-5` |
| Global raw-gradient relative L2 error | 0.54% | 0.66% |
| Maximum active-weight error after update | `1.35e-5` | `3.08e-5` |

The first forward pass nearly matched, but the gradient discrepancy was
already present before the first update. The next forward pass, with weights
no longer shared, differed by 0.063% relative L2 at the final head. Across
both steps, the maximum per-class patch Dice difference was `4.15e-5`. The
zero-loss head also repeated the small weight-decay mismatch. These two steps
do not establish the cause of the held-out Dice gap. Replay Dice, CE, and
their gradients on identical logits next; check how many true-class
probabilities hit MedicAI's CE floor before testing mixed precision.

The shared-logit diagnostic passed on the two synthetic smoke batches: no
true-class probability hit the CE floor, and the native deep-supervision
logit-gradient error was below `8e-8` relative L2. A deliberately saturated
test confirmed that the diagnostic catches the lost CE gradient and that the
logits-based control retains it.

### ACDC Shared-Logit Loss Replay

The T4 follow-up verified the same initialization and frozen batch checksums
as the native-grid replay. Both objectives saw identical upstream FP32 logits
and targets. Dice logit-gradient error was at most `5.1e-7` relative L2. Only
the full-resolution head hit the `1e-7` true-class probability floor: 405
voxels in the first batch and 326 in the second (726 background and 5 RV
occurrences in total). Every auxiliary head stayed above the floor.

| Deep-supervision-weighted compound loss | Step 1 | Step 2 |
| --- | ---: | ---: |
| Native logit-gradient relative L2 error | 0.720% | 0.655% |
| With only cross-entropy changed to logits | `7.75e-8` | `7.73e-8` |
| Native scalar absolute error | `1.81e-4` | `1.36e-4` |
| With only cross-entropy changed to logits | `9.14e-8` | `2.46e-7` |

This isolates the CE floor as the source of the shared-logit loss mismatch.
It does not establish the cause of the held-out Dice gap. Next, verify a
logits-based training objective in the full-network update replay, including
mixed precision, without changing prediction probabilities.

The local FP32 full-network control restored upstream weights and momentum
by checksum before the second update. On the two synthetic batches, the
logits-CE path completed both updates, preserved the native probability
output, and stayed within `7.6e-7` maximum active-weight error. Real-data
FP32 and mixed-precision results are separate from this smoke test.

### ACDC Shared-State Update Replay

The T4 run verified identical frozen batches and initial weights across both
precisions. Before the second update, each MedicAI arm restored the matching
upstream weights and momentum and verified their digest. Every update ran;
both AMP engines held the loss scale at `32768`.

| Raw gradient relative L2 error | Step 1, clipped to logits CE | Step 2, clipped to logits CE |
| --- | ---: | ---: |
| FP32 | 0.539% to 0.0734% | 0.400% to 0.0485% |
| Mixed float16 | 1.127% to 1.003% | 1.164% to 1.095% |

The maximum active-weight error across the FP32 steps dropped from `1.35e-5`
to `4.47e-7`. In AMP it dropped from `1.39e-5` to `8.43e-6`; MedicAI's
segmentation logits remain FP32 while upstream's are FP16 in this comparison.
The benchmark used a separate logits training output and verified that the
native probability output still matched its softmax. This validates the
candidate on two updates, not mixed-precision parity or held-out quality.
Next, wire stable CE into the built-in multiclass trainer without altering
custom loss or inference contracts, then run a controlled held-out A/B.

### ACDC Held-Out Cross-Entropy A/B

Both MedicAI JAX arms completed eight mixed-precision epochs and 512 updates
on the corrected ACDC fold. The starting model and optimizer digests,
learning-rate schedules, plans, and ten held-out cases matched. The clipped
arm reused all 30 preprocessed volumes without rebuilding any. Kaggle marked
the notebook as an error only after both arms saved their scores: the summary
treated a cache count as an iterable. The saved reports were checked locally.

| Held-out Dice | Clipped CE | Logits CE |
| --- | ---: | ---: |
| RV | 0.000 | 0.000 |
| Myocardium | 0.164 | 0.270 |
| LV | 0.673 | 0.697 |
| Mean foreground | 0.279 | 0.322 |

Myocardium improved in all ten held-out volumes; LV improved in eight.
Median warm epochs were 49.95 s and 49.92 s, respectively. The fix improved
this fold but did not close the gap to the earlier upstream result (0.690 mean
foreground, 0.569 RV). Next, inspect per-class prediction counts and recall,
especially for RV, under the same frozen validation inputs before another long
fit. Zero Dice alone does not distinguish no prediction from no overlap.

### ACDC Per-Epoch Validation Dice

The corrected native upstream log records foreground pseudo-Dice by ID
(`1=RV`, `2=MYO`, `3=LV`). MedicAI's corrected fold and the logits-CE arm
record only the foreground mean for their native per-epoch validation.
Figures below are percentages on sampled validation patches, not the final
held-out volume scores. Native validation patches were sampled independently.

| Epoch | Upstream RV / MYO / LV | Upstream mean | MedicAI corrected mean | MedicAI logits-CE mean |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.00 / 0.00 / 0.09 | 0.03 | 0.00 | 0.00 |
| 2 | 0.00 / 0.00 / 36.92 | 12.31 | 0.00 | 0.00 |
| 3 | 2.93 / 13.27 / 62.08 | 26.09 | 15.12 | 15.00 |
| 4 | 22.07 / 53.75 / 67.06 | 47.63 | 23.40 | 23.61 |
| 5 | 45.05 / 63.77 / 83.35 | 64.06 | 22.52 | 22.49 |
| 6 | 42.90 / 54.72 / 74.55 | 57.39 | 22.14 | 21.18 |
| 7 | 48.26 / 56.78 / 82.62 | 62.55 | 22.51 | 20.89 |
| 8 | 55.72 / 71.27 / 81.01 | 69.33 | 28.03 | 31.19 |

The earlier 30-volume audit already matched per-case fingerprint geometry,
spacing, patch size, batch size, kernels, strides, feature widths, axis order,
and unmasked MR z-score normalization. Foreground intensity summaries were
close, not exact, due to different sampling. Both use sparse exclusive labels
`0/1/2/3`, not regions. The older cache comparison matched all 30 grids;
raw cached labels were not identical, but their mean class Dice was
0.99976/0.99929/0.99942 and median voxel intensity MAE was `7.46e-8`.
Fixed label and deep-supervision targets matched in sampled controls; native
random augmentation was not a matched input.

The older fixed-batch replay *does* have both per-class curves. These are
from replaying the same 64 unaugmented batches each epoch and scoring the
same eight frozen validation batches. This is not the current native run:
architecture revisions, start weights, precision, and applied update counts
were not all equal between engines (507 vs. 512 applied updates at epoch 8).

| Epoch | MedicAI RV / MYO / LV (%) | Upstream RV / MYO / LV (%) |
| --- | ---: | ---: |
| 1 | 0.00 / 0.00 / 0.12 | 0.00 / 0.00 / 0.00 |
| 2 | 0.67 / 0.00 / 62.46 | 0.00 / 0.00 / 0.00 |
| 3 | 14.14 / 0.00 / 72.73 | 0.00 / 0.00 / 66.98 |
| 4 | 34.63 / 13.76 / 77.70 | 0.00 / 0.00 / 66.29 |
| 5 | 40.42 / 54.91 / 78.35 | 0.00 / 0.00 / 63.52 |
| 6 | 40.79 / 56.16 / 78.06 | 0.00 / 30.02 / 72.47 |
| 7 | 31.00 / 59.77 / 80.65 | 0.01 / 40.93 / 75.85 |
| 8 | 44.68 / 63.50 / 81.33 | 0.10 / 44.62 / 76.25 |

That reversal shows neither engine has a consistent lead across the tested
input streams. For the current models, log per-class predicted, target and
overlap voxel counts from the same fixed validation batches each epoch,
alongside the native metrics. Use the same initialized weights and fresh
training batches rather than reusing only 64 batches for the entire fit.

### ACDC Shared-Initialization Learning Curves

Both native fits completed all 512 updates. The mapped initial weights,
fixture, model grid, ten frozen validation batches, and LR schedule matched.
Each engine still drew its own fresh augmented training batches. Below is
Dice in percent on the shared validation patches, not on full volumes.

| Epoch | MedicAI RV / MYO / LV (%) | Upstream RV / MYO / LV (%) |
| ---: | ---: | ---: |
| 1 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| 2 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| 3 | 1.67 / 0.00 / 8.42 | 0.83 / 0.00 / 25.13 |
| 4 | 0.00 / 0.00 / 59.34 | 0.00 / 0.00 / 51.78 |
| 5 | 0.00 / 48.54 / 73.96 | 0.47 / 0.00 / 69.95 |
| 6 | 3.20 / 63.43 / 79.82 | 52.81 / 0.00 / 68.93 |
| 7 | 15.38 / 59.87 / 79.19 | 52.78 / 26.42 / 70.87 |
| 8 | 50.06 / 58.56 / 78.57 | 61.32 / 41.55 / 77.20 |

MedicAI predicted no RV voxels in epochs 4 and 5. By epoch 8 it correctly
identified 69,737 of 168,117 RV voxels (41.48% recall); upstream identified
95,180 (56.62%). MedicAI's largest RV error at that point was RV predicted
as background (66,254 voxels). Upstream did not predict myocardium through
epoch 6, whereas MedicAI reached 48.54% myocardium Dice by epoch 5.

| Final held-out Dice | MedicAI | Upstream |
| --- | ---: | ---: |
| RV | 0.512 | 0.633 |
| Myocardium | 0.626 | 0.429 |
| LV | 0.768 | 0.743 |
| Mean foreground | 0.635 | 0.601 |

MedicAI's earlier zero held-out RV did not reproduce, but upstream still
scored higher on RV in nine of ten volumes. This single initialization and
native-stream pair does not establish quality parity or isolate the cause
of the earlier collapse. Repeat with another shared initialization, ideally
the earlier MedicAI initialization, and hold the validation probe fixed.

### ACDC Historical-Start Control

The v6 capture matched the archived v4 MedicAI model and optimizer hashes
before the first update. Both native engines started with those exact mapped
weights, completed all 512 updates, and used the same ten validation batch
checksums as v5. The native training streams remained independent.

| Final held-out Dice | MedicAI v5 | MedicAI v6 | Upstream v5 | Upstream v6 |
| --- | ---: | ---: | ---: | ---: |
| RV | 0.512 | 0.000 | 0.633 | 0.000 |
| Myocardium | 0.626 | 0.277 | 0.429 | 0.194 |
| LV | 0.768 | 0.720 | 0.743 | 0.696 |
| Mean foreground | 0.635 | 0.332 | 0.601 | 0.297 |

Neither engine predicted any RV on the common validation patches in any of
the eight v6 epochs, despite 168,117 positive RV voxels in the fixed set.
At epoch 8 MedicAI assigned 125,270 of those voxels to background, versus
129,737 upstream. Myocardium was also absent from both predictions until
epoch 8, when patch Dice reached 26.80% MedicAI and 19.20% upstream. LV
started recovering in epoch 3. The MedicAI held-out result was close to
v4 (0.332 vs. 0.322 mean), with zero RV in both.

The collapse follows the tested initialization across engines, rather than
being unique to MedicAI. This bounded comparison cannot rank initialization
schemes or rule out interactions with native augmentation. A controlled next
test is to hold batch order and the backbone fixed and swap only the
segmentation head initialization between the two verified starts.

### ACDC Segmentation Head Swap

[Replay v7](https://www.kaggle.com/code/ipythonx/medicai-acdc-full-network-replay/versions/7)
trained all four starts in MedicAI JAX with mixed precision. Each arm used
the same 512 captured augmented batches in order, ten fixed validation
batches, and ten held-out volumes. All initialization and input controls
passed, and all 512 optimizer updates were applied in each arm. The body
includes both the encoder and the decoder; the swap includes every
segmentation head.

| Initial body | Initial heads | Held-out RV | Myocardium | LV | Mean foreground |
| --- | --- | ---: | ---: | ---: | ---: |
| MedicAI v4 | MedicAI v4 | 0.000 | 0.298 | 0.718 | 0.339 |
| Upstream v5 | Upstream v5 | 0.496 | 0.652 | 0.787 | 0.645 |
| MedicAI v4 | Upstream v5 | 0.618 | 0.646 | 0.811 | 0.692 |
| Upstream v5 | MedicAI v4 | 0.231 | 0.671 | 0.815 | 0.572 |

With the v4 body fixed, the v5 heads restored held-out RV Dice from 0 to
0.618. The v5 heads also improved RV on the v5 body, from 0.231 to 0.496.
Swapping the body alone also recovered some RV. The head swap made the
larger difference in this replay, but the result depended on the
combination. On fixed validation patches, the v4 control never predicted
RV; the v4 body with v5 heads reached 0.572 RV Dice by epoch 8.

This isolates sensitivity to the specific starting weights, not the effect
of either initialization scheme across seeds. Compare the current MedicAI
and upstream-style initialization across multiple seeds before changing
defaults.

### ACDC Initializer Seed Pairs

[Replay v8](https://www.kaggle.com/code/ipythonx/medicai-acdc-full-network-replay/versions/8)
compared three native MedicAI starts with three native upstream starts.
Every arm trained in MedicAI JAX mixed precision on the same 512 batches
in the same order, with the v7 batch checksums, ten fixed validation
batches, and ten held-out volumes. All six starts were distinct, weight
mapping checks passed, and all 512 updates per arm were applied.

| Seed | MedicAI RV | MedicAI MYO | MedicAI LV | MedicAI mean | Upstream RV | Upstream MYO | Upstream LV | Upstream mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1234 | 0.597 | 0.661 | 0.800 | 0.686 | 0.559 | 0.621 | 0.775 | 0.652 |
| 1235 | 0.591 | 0.659 | 0.813 | 0.688 | 0.613 | 0.622 | 0.788 | 0.674 |
| 1236 | 0.120 | 0.595 | 0.792 | 0.502 | 0.637 | 0.651 | 0.812 | 0.700 |
| Seed average | 0.436 | 0.638 | 0.802 | 0.625 | 0.603 | 0.631 | 0.792 | 0.675 |

The upstream starts gained 0.167 RV and 0.050 mean foreground Dice on
average, driven by seed 1236. In that pair, the native start scored below
0.20 RV Dice in nine of ten held-out volumes, and the late fixed-patch RV
Dice also lagged (0.115 vs. 0.593). The native starts had higher mean
foreground Dice on the other two seeds. The upstream seed 1234 matched
the v7 upstream weight checksum but scored 0.559 held-out RV Dice versus
0.496 in v7. The scores were not identical across jobs.

This was evidence of a poor native start on one short ACDC fold, not a
general mean-quality win for upstream initialization. The two-fold matrix
below tests whether the head-only candidate generalizes.

### ACDC Final Initializer Matrix

[Fold 0 v9](https://www.kaggle.com/code/ipythonx/medicai-acdc-full-network-replay/versions/9)
and [fold 1 v1](https://www.kaggle.com/code/ipythonx/medicai-acdc-initializer-fold-1/versions/1)
completed all 24 arms. Each trained in MedicAI JAX on 512 distinct captured
batches per fold, with ten fixed validation batches and ten source-space
held-out volumes. The held-out patient groups were disjoint across folds.
Each matched seed and method started from identical weights across folds.
Within each fold, both head-only arms preserved all native encoder and
decoder weights, all input checks passed, and all 512 updates were applied
per arm. Fold 0 reused the exact v7 training batch bytes; fold 1 had its
own capture.

Each cell is held-out RV Dice / mean foreground Dice:

| Fold | Seed | Native MedicAI | Imported upstream heads | Keras-native heads | Full upstream |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1234 | 0.625 / 0.685 | 0.645 / 0.705 | 0.384 / 0.581 | 0.512 / 0.638 |
| 0 | 1236 | 0.066 / 0.473 | 0.172 / 0.552 | 0.461 / 0.631 | 0.620 / 0.703 |
| 0 | 1237 | 0.554 / 0.655 | 0.000 / 0.441 | 0.673 / 0.714 | 0.612 / 0.699 |
| 1 | 1234 | 0.588 / 0.656 | 0.000 / 0.373 | 0.004 / 0.414 | 0.000 / 0.219 |
| 1 | 1236 | 0.107 / 0.455 | 0.000 / 0.173 | 0.094 / 0.475 | 0.000 / 0.420 |
| 1 | 1237 | 0.170 / 0.499 | 0.019 / 0.380 | 0.610 / 0.672 | 0.651 / 0.686 |
| Both | Mean | 0.352 / 0.571 | 0.139 / 0.437 | 0.371 / 0.581 | 0.399 / 0.561 |

Keras-native heads gained 0.091 RV Dice and 0.038 mean Dice on fold 0,
but lost 0.053 RV Dice and 0.017 mean Dice on fold 1. Across both folds
RV Dice was below 0.20 in two of six Keras-head runs versus three of six
native runs. The candidate rescued fold 0 seed 1236 but introduced a
near-total RV failure on fold 1 seed 1234, where the native start scored
0.588. That drop was also visible on the fixed validation patches
(0.626 to 0.006). Full upstream weights improved pooled mean RV Dice
but lowered pooled mean myocardium Dice from 0.593 to 0.516; importing
only upstream heads performed worst overall.

Keep the current production initializer and close this experiment.
The head-only change moved the failure between starts rather than
consistently preventing it. These are short ACDC fits, not a ranking
of final model quality or a claim about other datasets.

### Full BraTS Cache

The CPU-only run saved all 369 labeled `3d_fullres` cases. The cache and
per-case properties occupied 5,256,726,982 bytes (5.26 GB), below the
20 GB output budget with the 2 GB checkpoint reserve. This verifies
storage, not reuse or training on TPU.

## nnU-Net Cascade Verification

`nnunet_cascade.py` is a workflow check rather than a transform benchmark.
Point it at the parent of the BraTS2020 training cases (or a directory that
contains that parent):

```bash
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=jax XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_cascade --dataset-root /data/brats2020 --work-dir /tmp/cascade-run
```

The script runs one normal epoch for each of the three low-resolution folds,
prepares the out-of-fold inputs, and runs one cascade fold. It checks the
held-out export and a four-modality prediction for case 004, which is outside
the training manifest. If the planner does not select a cascade naturally,
the runner enables that configuration for this check without changing patch
or batch sizing. Use `--device cpu --smoke` for a two-training-batch,
one-validation-batch functional check instead. Supply an empty work directory;
the script writes `cascade_verification.json` as stages complete.

### Native Lung CT Cascade

Use the MedicAI output directory from the [ten-case CT plan audit](nnunet_plan_parity.md#ct-normalization-and-cascade).
This smoke run requires a naturally planned cascade rather than forcing one:

```bash
export KERAS_BACKEND=jax JAX_PLATFORMS=cpu
python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_ct_cascade train \
  --manifest path/to/lung/manifest.json --audit-dir path/to/audit/medicai \
  --work-dir path/to/empty_cascade_workspace
python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_ct_cascade predict --work-dir path/to/empty_cascade_workspace
```

The probe reuses the audited CT calibration and resolution grids. It trains
narrower networks with `48 x 96 x 96` patches on the first two whole volumes,
with one update and one validation batch per fold. It checks both out-of-fold
priors and trains one cascade fold on the recorded split. Prediction starts
in a separate process and workspace without a preprocessed cache. It
reconstructs the low-resolution prior for the third scan, then checks the
exported NIfTI geometry and agreement between the probability and hard-label
outputs. The third scan is not used for
fitting weights, but it was included in planning and calibration, so this is not
an independent quality evaluation.

The initial run kept the native `80 x 192 x 160` patch and failed before
the first optimizer update: JAX CPU could not allocate about 4.8 GB while
sampling an augmented patch. The native low-resolution augmentation window
was `232 x 346 x 330`; the bounded version uses `126 x 184 x 184`. The smaller
smoke patch does not change CT spacing, crop, or normalization. Pass
`--cache-from` to the `train` command to reuse another workspace's compatible
full- and low-resolution caches. The probe copies them into the new workspace
and lets preprocessing validate them.

The bounded Windows/JAX CPU run passed. Fold 0 produced the prior for
`lung_057` and fold 1 produced the prior for `lung_043`, each from the
checkpoint that did not train on that case. The full-resolution cascade
consumed the CT and prior channels and saved a checkpoint linked to both
low-resolution checkpoints. A fresh process predicted `lung_042` without a
cache, restored its `512 x 512 x 125` NIfTI grid and affine, and produced a
hard mask exactly matching thresholding of the exported foreground
probabilities. This verifies the handoff and export, not native-patch training
capacity or model quality.

For a native-patch check, run `prepare --native-patch` with the same manifest
and audit options, then run `probe`, `fit`, and `predict` in that workspace.
`probe` draws one real augmented low-resolution training batch without building
a model. `fit` only starts if the probe succeeded. The native run keeps the
audited patch size but still uses the narrower networks and one-update budget.

The v1 Kaggle runner ran these four stages in separate processes and recorded
peak observed process RSS, available host RAM, and the container memory limit
when it was visible. The private input bundle contains the exact MedicAI wheel,
the saved audit files and case identities, and byte ranges
and checksums for the required public MSD Lung files. The notebook downloads
the scans into a temporary directory and leaves the stage logs and reported
checks in its outputs. A failed probe does not queue the remaining stages.

[Kaggle v1](https://www.kaggle.com/code/ipythonx/medicai-nnunet-native-ct-cascade-memory-probe/versions/1)
passed the native-patch smoke check at `80 x 192 x 160`. The low-resolution
loader probe and combined fit process peaked at 6.39 and 10.51 GiB of observed
RSS respectively on a 30 GiB container. This does not resolve the local CPU OOM.

The capacity run uses `prepare --planned`, keeping the audited patch, topology,
network width, and batch size. It runs `probe`, `fit-lowres`, `handoff`,
`probe-cascade`, `fit-cascade`, and `predict` in separate processes. Each fit
requires an augmented batch from its actual loader first. The two low-resolution
folds and one cascade fold use mixed float16, three short epochs each (four
training batches and one validation batch per epoch), and report epoch wall
time separately from preparation. The Kaggle runner samples GPU 0 total memory
usage and host RSS per stage. The run checks capacity, not peak allocator
memory, production throughput, or segmentation quality.

[Kaggle v2](https://www.kaggle.com/code/ipythonx/medicai-nnunet-native-ct-cascade-memory-probe/versions/2)
passed all seven stages with `80 x 192 x 160` patches, batch size 2,
32-320 filters, and spatial-only augmentation. It used one T4 and a 30 GiB
host container. The loader-only processes peaked at 6.87 GiB RSS for low
resolution and 8.83 GiB for the cascade. The fit processes peaked at 14.46
and 14.65 GiB RSS respectively, with about 9.14 GiB sampled total GPU memory
use in both. Cache-free prediction restored the source NIfTI shape and affine.
The local CPU OOM remains separate from Kaggle capacity.

To test full-intensity capacity on the same plan, add
`--intensity-augmentation` to `prepare --planned`. The loader probes and both
fits use the saved setting. Each fit checks that its training provenance
contains all seven image-only stages in order before reporting success. The
Kaggle entry point accepts the corresponding `intensity_augmentation=True`
keyword; changing this option does not change preprocessing or inference.

[Kaggle v3](https://www.kaggle.com/code/ipythonx/medicai-nnunet-native-ct-cascade-memory-probe/versions/3)
passed all seven stages with the full recipe on the same native plan. Loader-only
RSS peaked at 7.13 GiB for low resolution and 9.11 GiB for the cascade. Fit peak
RSS was 14.72 GiB, and sampled total GPU memory peaked at 9.12 GiB. All three
fits recorded the intended recipe and cache-free export restored the source
geometry. This confirms capacity for the short protocol, not throughput parity
or a fix for the local OOM.

### Shared-Mask Postprocessing Parity

Install MedicAI and the upstream nnU-Net source in the same benchmark
environment. Run deterministic NIfTI masks through both packages on CPU:

```bash
KERAS_BACKEND=torch python -m benchmarks.trainer_benchmark.nnunet.inference.nnunet_postprocessing_parity \
  --output-dir /tmp/nnunet-postprocessing-parity
```

The synthetic binary, multiclass, and overlapping-region fixtures use disjoint
fit and replay cases. To compare artifacts from a real upstream run, pass
`--predictions` (raw out-of-fold masks before cleanup), `--references` (matching
ground truth), `--held-out` (raw prediction masks with disjoint case IDs), and
`--dataset-json`. Pass `--plans-json` to use the reader from the upstream plan;
without it, the benchmark uses `NibabelIO`. The report compares ordered rules,
before/after Dice and IoU, voxel differences, and source geometry. The runner
copies predictions to a scratch directory before upstream writes its fit
artifacts. This does not load either model or compare inference.

The local upstream 2.8.1 run matched binary, multiclass, and overlapping-region
fixtures on ordered rules, Dice, IoU, and source geometry, with zero voxel
differences across all six fit masks and three held-out replay masks. This is
synthetic method coverage for all three task types.

`benchmarks.trainer_benchmark.nnunet.inference.nnunet_shared_brats_artifacts` runs one bounded upstream 3D BraTS
fold on one GPU. It fits cleanup on two held-out-from-training masks and
replays it on a third validation case reserved before rule selection. The
output keeps the raw masks, both reference sets in separate directories,
upstream plans and dataset JSON, and the final checkpoint. It also saves the
channel-first logits and upstream case properties as `pre_export/*.npz` for
the subsequent export audit, without rerunning the network.

[Kaggle BraTS shared-artifact v1](https://www.kaggle.com/code/ipythonx/medicai-brats-shared-artifact-parity/versions/1)
completed one fold on a T4 with upstream 2.8.1 (nine training cases, three
validation cases, 64 updates). On shared out-of-fold masks, both implementations
selected the same largest-component rule for tumor core (label IDs 2 and 3)
using cases 001 and 005. They matched before/after Dice and IoU and produced
voxel-identical masks on both fit cases and on the separate replay case 009.
Mean foreground Dice on the two rule-fitting cases was 0.3583 before and
0.3746 after cleanup in both implementations. This is a parity check, not a
model-quality comparison.

To replay those artifacts through both source-space exporters:

```bash
KERAS_BACKEND=torch python -m benchmarks.trainer_benchmark.nnunet.inference.nnunet_export_parity \
  --artifacts /path/to/shared_artifacts --output-dir /tmp/nnunet-export-parity
```

The export audit casts the captured logits to float32 before activation or
resampling. It checks the source shape and affine, exact hard masks, and
probability error. It does not test preprocessing or sliding-window inference.
Local fixtures passed against upstream 2.8.1 for binary, multiclass,
overlapping regions, and anisotropic binary export. All restored the original
shape and affine after resampling, cropping, and axis permutation, with zero
hard-mask differences and absolute probability error at most `1e-5`.

The local CPU replay of the three v1 BraTS cases used the same frozen logits in
both exporters. All restored the `240 x 240 x 155` source grid and affine with
zero differing mask voxels. Maximum absolute probability error was `1.2e-7`
in every case. This verifies real isotropic region-based export separately
from model execution, sliding-window blending, and anisotropic resampling.

### Shared-Patch Sliding-Window Parity

Use the same upstream fold and preprocessing for both arms, with mirroring
disabled. The benchmark-only adapter invokes the upstream Torch network for
each MedicAI tile and returns raw logits, not already stitched predictions.
The replay verifies the recorded checkpoint hash and uses the reserved BraTS
case from the v1 run without retraining:

```bash
KERAS_BACKEND=torch nnUNet_compile=false python -m benchmarks.trainer_benchmark.nnunet.inference.nnunet_sliding_window_parity \
  --artifacts /path/to/shared_artifacts --dataset-root /path/to/BraTS2020 \
  --output /tmp/sliding_window_parity.json --device cuda
```

The audit compares actual tile starts, padded inputs, Gaussian weights, and
stitched logits against upstream's geometry and a matched float32 reference.
It also reports the difference from upstream's native inference (float16
accumulation and, on CUDA, autocast) separately from the `1e-5` parity gate.
The local two-head synthetic fixture passed with six overlapping tiles and
asymmetric padding. Mirroring, fold aggregation, and throughput are outside
this probe.

#### Batched Window Timing

`benchmarks.trainer_benchmark.nnunet.inference.nnunet_batched_sliding_window` times the existing one-tile path
and a dedicated CPU stitcher with one, two, or four tiles per JAX model call.
All arms use the same upstream-preprocessed held-out BraTS case, tile geometry,
Gaussian weights, and no mirroring. The JAX arms reload the same deterministic
full-width MedicAI weights (untrained); the upstream timing arm reuses the
trained upstream checkpoint. Only the JAX arms are a same-model speed and
logit comparison. The upstream timing is a reference, not a quality comparison.

Use a fresh process per arm. `upstream` prepares the shared tensor and times
native inference; `seed` saves the MedicAI weights; `baseline` writes reference
logits; `batch_1`, `batch_2`, and `batch_4` compare against them. Timed passes
report cold and warm times, sampled GPU/host memory, and available allocator
counters. `batch_1` also replays the baseline's recorded tile logits through
the dedicated stitcher, then compares live tile outputs in the same process.
Both runs check that the input tiles and order match. Replay parity isolates
blending from GPU execution, without requiring two processes to produce
bit-identical logits.

Run `baseline` again with `--jit-compile` to measure the compiled Keras tile
adapter against the eager logits. To distinguish memory retained by the JAX
pool from memory needed for execution, repeat that arm in a fresh process with
`XLA_PYTHON_CLIENT_ALLOCATOR=platform`. The platform allocator is a diagnostic,
not a throughput recommendation. MedicAI still uses one window position per
call and FP32 host blending; native upstream normally stages tiles through a
prefetch queue and blends in FP16 on the GPU, with CPU stitching as a fallback.

#### Resident Forward, Transfers, And GPU TTA

The T4 stage probe at `370100e` completed all five measurement arms on
`BraTS20_Training_009` (fold 0). It used the same upstream-preprocessed input
for every arm: four channels, an input grid of `144 x 170 x 130`, and eight
`128 x 128 x 128` windows. All MedicAI arms shared one frozen, untrained
network in mixed float16; upstream 2.8.1 used its own trained checkpoint.
The volume benchmark used one window per call without TTA. Warm medians
below are over five measurements.

| Path | Resident tile forward | Sliding window per volume |
| --- | ---: | ---: |
| Upstream Torch CUDA, native sliding window | 107.8 ms | 0.917 s |
| MedicAI JAX direct forward | 223.2 ms | 2.291 s |
| MedicAI bare JAX JIT, stateless tile forward | 100.3 ms | 1.230 s |
| MedicAI Keras compiled prediction wrapper | Not isolated | 3.116 s |

The isolated transfers were 9.5 ms host-to-device (32 MiB input) and 22.5 ms
device-to-host (24 MiB float32 logits) per tile. These timings are not an
additive wall-clock trace. Compiling just the model forward was 2.2x faster
on a resident tile and cut warm volume time by 46% versus direct JAX. The
Keras prediction wrapper was slower than direct forwarding; this comparison
does not isolate which work inside the wrapper costs the time.

The three MedicAI window paths ran in one process in the order shown.
Sampled device use stayed near 4.56 GiB, including retained allocator memory.
The JAX allocator reported about 0.13 GiB live afterward and 2.45 GiB peak
live across the sequence. These are not isolated per-path allocator peaks.

Direct GPU TTA matched an independent NumPy inverse/mean exactly on one
frozen tile: 8 mirror views, 4 quarter-turn views, and 16 combined views after
deduplication. The Keras-compiled quarter-turn arm passed the declared
mixed-precision tolerance, but was not exact. The two compiled no-TTA window
paths both differed from direct by up to 0.01048 in stitched logits, with
3,128 score elements changing sides of zero. This was not an accuracy
comparison and did not test complete exported masks or multi-fold TTA.
The follow-up tests trained weights, source-space exports, and ensembles
and measures isolated peaks in fresh processes.

The trained follow-up used `nnunet_trained_inference.py` at `2cdfc3b`.
Run `prepare` with
`--dataset-root` once, then run `direct`, `bare_jit`, `mirror`, `rot90`,
and `ensemble` in separate JAX processes with the same `--work` directory.
Pass a separate `--output` JSON path to each run. The two timing processes
measure the window pass before any reference replay, excluding preprocessing
and export. The candidate also runs a same-process direct replay and checks
the other direct result to distinguish compilation differences from drift.

The two folds are trained on four BraTS cases; neither evaluated case is
in that pool. The audit keeps production preprocessing, window placement,
aggregation and export, and changes only the tile adapter. Each comparison
reports stitched-logit differences, hard-mask voxel disagreements,
source-space probability error, and region Dice against both direct output
and ground truth. The diagnostic tolerances are maximum probability error
0.005, agreement Dice at least 0.999 per region, and absolute ground-truth
Dice change at most 0.001 per region. This is an execution check, not a
long-training quality benchmark or an upstream-weight comparison.

#### Trained Source-Space Inference

The follow-up completed all five arms on one T4. Two folds applied 24
updates each on the BraTS 001--004 training pool using a cubic 128 patch,
batch size 2, and mixed float16. Cases 009 and 010 were outside both folds.
Only case 009 was timed; the window timings exclude preprocessing, checkpoint
loading, and file export. No-TTA timing arms ran in fresh processes.

| No-TTA path | First window pass | Warm median | Peak sampled device use | Peak JAX live allocation |
| --- | ---: | ---: | ---: | ---: |
| Direct JAX | 34.56 s | 2.38 s | 4.56 GiB | 2.39 GiB |
| Bare JAX tile JIT | 39.19 s | 1.26 s | 4.56 GiB | 2.46 GiB |

| Comparison to same-process direct output | Changed hard-label voxels | Max probability difference | Min region agreement Dice | Probe gate |
| --- | ---: | ---: | ---: | --- |
| No TTA, case 009 | 187 | 0.001087 | 0.998960 | Miss |
| No TTA, case 010 | 236 | 0.000987 | 0.998834 | Miss |
| Mirror, case 009 | 13 | 0.000333 | 0.999319 | Pass |
| `rot90`, case 009 | 23 | 0.000432 | 0.999333 | Pass |
| Two-fold mirror ensemble, case 009 | 19 | 0.000272 | 0.999724 | Pass |

Both no-TTA cases missed only the region agreement threshold (enhancing
tumor on 009 and tumor core on 010), not the probability or ground-truth
Dice gates. The largest ground-truth Dice change across these comparisons
was about `3.1e-5`. A fresh direct run versus the in-process direct replay
also changed 127 and 160 labels, respectively. Bare JIT and the current
compiled Keras wrapper matched exported masks and probabilities exactly for
the one mirrored case tested. Fold averaging agreed with an independent
mean before export. The 47% warm speedup is relative to direct JAX, not the
current Keras default; there is no isolated warm wrapper timing on these
trained weights. Keep the bare JAX path as a diagnostic control and profile
the Keras wrapper itself on representative checkpoints.

#### Bounded Keras Prediction

[Keras issue #21642](https://github.com/keras-team/keras/issues/21642) reported
that `predict()` could outrun repeated `predict_on_batch()` calls in one
workload while using too much RAM to collect every result. The follow-up
reuses the trained BraTS fixture and compares `keras_batch`, `keras_predict`,
and `keras_grouped` without TTA, plus `keras_batch_mirror` and
`keras_grouped_mirror`. `predict()` collects up to four tile outputs per
call, with the actual model batch size still one. The grouped arm uses
`compile(jit_compile=True, steps_per_execution=2)`.

Each arm is a fresh process before any parity replay. The report separates
preprocessing, padding/grid setup, time inside the Keras API (including
input/output transfers), host stitching, and source-space export. Candidate
outputs are compared against both the fresh-process baseline and an
in-process replay. GPU and host memory are sampled during the cold and warm
window passes. No production execution path or backend import changes.

The trained T4 profile with Keras 3.16 completed three arms. All timings
below are for case 009's eight windows using the same trained checkpoint.
They exclude image preprocessing, checkpoint loading, and source-space export.

| Keras path | First window pass | Warm median | Calls per volume | Peak warm GPU use | Peak warm host RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production `predict_on_batch()`, no TTA | 37.09 s | 1.20 s | 8 | 4.56 GiB | 2.86 GiB |
| Bounded `predict()`, one step, no TTA | 37.11 s | 1.22 s | 2 | 4.56 GiB | 5.03 GiB |
| Production `predict_on_batch()`, mirror TTA | 46.68 s | 6.87 s | 8 | 4.57 GiB | 2.94 GiB |

For no TTA, the Keras bucket (forward, dispatch, and transfers together)
averaged 0.87 s with the production call and 0.95 s with bounded prediction;
stitching took about 0.27 s in either arm. Separate source-space export took
about 2.75 s, including the probability archive. Bounded prediction matched
the same-process production masks and probabilities exactly on cases 009
and 010. The fresh-process differences (115 and 174 labels) were reproduced
by replaying production alone. Reducing the number of API calls did not
improve warm time here and increased host RSS by 2.17 GiB.

Both two-step arms failed before timing on the first Conv3D: the model
received `(2, 1, 128, 128, 128, 4)` instead of a rank-five tile batch. The
aggregate notebook is therefore marked error, despite the three usable
reports. A small Keras-only CPU reproduction also failed for an unbuilt
wrapper with two steps. Calling the wrapper once on a normal rank-five batch
before grouped prediction allowed the CPU repro to complete. The warm-up
workaround has not been timed on GPU, so grouped throughput remains unknown.

The same standalone Keras reproduction failed on
`keras-nightly==3.17.0.dev2026122803` with the JAX backend on CPU. For the
follow-up, `keras_grouped` and `keras_grouped_mirror` initialize the wrapper
with one normal tile on its first call; the reported cold pass includes that
cost and records it separately. Compare against the matched no-TTA and
mirror production baselines in fresh processes. The active probe uses only
Keras prediction APIs and device scopes. For a default change, look for at
least a 10% repeatable warm improvement, within-tolerance exports, and no
material increase in sampled GPU memory or host RSS.

The `export_profile` arm captures production stitched scores once per case,
then alternates mask-only and mask-plus-probability exports using the same
scores. It compares masks exactly and reports restoration/activation,
decoding, NIfTI writing, probability compression/writing, and output sizes
separately. The export loop does not rerun preprocessing or the network.

The initialized follow-up completed all five arms on T4 using the same
trained weights. Warm timings are five passes through case 009 and exclude
preprocessing and export.

| Keras path | Warm window median | Peak warm GPU use | Peak warm host RSS |
| --- | ---: | ---: | ---: |
| Production per-tile, no TTA | 1.27 s | 4.56 GiB | 2.84 GiB |
| Grouped two-step, no TTA | 1.62 s | 4.56 GiB | 3.92 GiB |
| Production per-tile, mirror | 7.81 s | 4.57 GiB | 2.92 GiB |
| Grouped two-step, mirror | 7.77 s | 4.57 GiB | 3.86 GiB |

Grouped prediction was 28% slower without TTA and within 1% of production
with mirroring. It used about 0.9--1.1 GiB more host RSS. The bounded variants
matched production masks and probabilities exactly on same-process replay
(two no-TTA cases and one mirrored case). The mirrored fresh-process
comparison missed the agreement gate on 12 changed labels; the
production-versus-production replay reproduced the same difference.
Grouped execution does not meet the adoption criteria.

| Source-space export on fixed scores | Case 009 | Case 010 |
| --- | ---: | ---: |
| Mask only | 0.246 s | 0.243 s |
| Mask and probability archive | 2.679 s | 2.599 s |
| Probability archive compression and writing alone | 2.401 s | 2.323 s |

Geometry restoration and activation took 0.09--0.10 s, decoding about
0.02 s, and NIfTI writing 0.11--0.12 s. Both export policies produced
identical masks on both cases. Probability compression and writing accounted
for about 90% of the full export, yielding files of approximately 32 MiB
per volume. For window throughput, the next comparison is Keras-native
GPU stitching with the same tile order and float32 weights and accumulators,
not another per-call wrapper change.

#### Keras Device-Side Stitching

Run `keras_batch`, `keras_stitch`, `keras_batch_mirror`,
`keras_stitch_mirror`, and `stitch_replay` in separate processes with
`nnunet_trained_inference.py`. The first four arms use the same checkpoint,
volume, tiles, importance map, and scoring precision. The device-side path
passes the padded volume to one compiled Keras prediction call and returns
only the blended scores. Compare warm medians, peak GPU use and host RSS,
and same-process source-space export parity before considering a default.

The replay feeds identical seeded FP32 tile scores to the CPU and compiled
Keras stitchers on the held-out case's grid without running the network.
The Keras replay includes tile upload and blended-score readback, so it
measures observable stitch time, not just GPU kernel time. The trained
comparison also changes the compilation boundary; attribute a speed change
to the whole window pass, not to blending alone.

On one T4 (Keras 3.16.0, JAX 0.12.1, mixed-float16 forward), case 009 used
eight 128-cubed windows and FP32 Gaussian accumulation. Each row is the
median of five warm passes, excluding source preprocessing and export.

| Window path | TTA | Warm median | Peak sampled GPU use | Peak sampled host RSS |
| --- | --- | ---: | ---: | ---: |
| Production per-tile prediction, CPU stitch | None | 1.196 s | 4.56 GiB | 2.85 GiB |
| One compiled Keras volume call, GPU stitch | None | 3.475 s | 2.56 GiB | 2.68 GiB |
| Production per-tile prediction, CPU stitch | Eight mirror views | 6.772 s | 4.57 GiB | 2.93 GiB |
| One compiled Keras volume call, GPU stitch | Eight mirror views | 15.765 s | 2.58 GiB | 2.74 GiB |

Same-process decoded masks matched exactly on both no-TTA cases and the
mirrored case; the largest probability delta was 1.19e-7. Frozen-score
blending took 0.250 s on CPU and 0.110 s in Keras on GPU including upload
and readback, with maximum score delta 4.77e-7. The full GPU path still
ran 2.9x slower without TTA and 2.3x slower with mirroring, despite less
sampled device memory. Production mirror blending itself was about 0.26 s
of the 6.77 s pass. Keep the production path; neither stitching location
alone nor the number of host calls explains the performance gap. Further
mirror experiments should isolate view execution inside one tile.

The follow-up `tile_loop` and `tile_loop_mirror` arms stage the same tiles
before timing and return only per-channel means and maxima. Compare separate
compiled tile calls, one compiled loop over packed tiles, and one loop that
slices the volume dynamically. A fourth stage adds the FP32 volume blend and
returns statistics of its result. The trace statistics are a sanity check,
not the source-space parity gate. These stages share a process, so sampled
memory includes artifacts retained by preceding stages. Separately,
`keras_mirror_pairs` keeps production CPU blending and batches two views
inside each tile, comparing warm timing, sampled memory and source-space
outputs against `keras_batch_mirror` in isolated runs.

All four follow-up arms completed on a T4. The diagnostic comparisons
below report medians of five warm passes on the same eight tiles.

| Statistics-only path | No TTA | Eight mirror views |
| --- | ---: | ---: |
| Separate compiled calls on resident tiles | 2.607 s | 30.566 s |
| Compiled loop over packed tiles | 3.448 s | 17.043 s |
| Compiled loop with dynamic volume slicing | 3.524 s | 17.075 s |
| Dynamic volume loop with FP32 blending | 3.747 s | 17.144 s |

The no-blend loops reproduced the per-tile statistics exactly. In the
mirrored diagnostic, dynamic slicing and the blend changed the median by
only 0.03 s and 0.07 s, respectively. The diagnostic returned means and
maxima from a different compiled graph; its separate-call baseline took
30.57 s, versus 7.37 s for actual production mirroring. It cannot isolate
device residency or establish that a loop speeds up production. Next,
compare host-backed and resident tile inputs through the same compiled
production predictor, with full tile scores returned in both arms.

The actual production mirror pass took 7.368 s and the pairwise mirror
batch took 7.301 s. The warm ranges overlapped and sampled GPU peaks were
4.57 and 4.56 GiB, respectively. The candidate passed the predeclared
source-space tolerance but changed 14 of 8,928,000 exported voxels
(maximum probability error 2.31e-4; whole-tumor mask agreement Dice
0.99996). Do not replace production mirroring for this measured difference.

#### Host Vs. Resident Tile Inputs

Run `tiles_host` / `tiles_resident` and `tiles_host_mirror` /
`tiles_resident_mirror` in separate processes for comparable sampled memory.
The host-backed path passes contiguous NumPy tiles to the production
`FinalOutputPredictor.predict_on_batch()`. The resident path stages those
same tiles with Keras on the model device before timing and uses the same
prediction API. Both return full-resolution FP32 tile scores to NumPy,
then blend them in the production window order. Time the full-score Keras
calls and the complete window pass separately; neither includes input
preprocessing, tile materialization, initial staging of resident tensors,
or source-space export.

`tiles_paired_mirror` alternates the order of inputs within one process
with one compiled predictor, checks stitched-score parity, and reports
paired warm time differences. Its memory is not compared with the isolated
arms. A time difference estimates the cost of starting a prediction call
from host tiles under the same Keras path; it is not a standalone DMA
timing or the net gain of a new production staging policy.

All five arms completed on one T4 with Keras 3.16.0. This case used eight
tiles with 256 MiB of input data. The isolated arms reported these warm
medians across five passes:

| TTA | Host-backed window | Resident window | Host / resident Keras calls | Peak sampled GPU use, either arm |
| --- | ---: | ---: | ---: | ---: |
| None | 1.161 s | 1.136 s | 0.905 s / 0.874 s | 4.56 GiB |
| Eight mirror views | 7.219 s | 7.148 s | 6.955 s / 6.891 s | 4.57 GiB |

The six alternating mirror pairs gave a median 0.075 s reduction inside
the Keras calls, with resident inputs faster in every pair. The same
compiled predictor returned exactly equal stitched scores for both input
placements. Isolated processes showed maximum raw-score differences of
0.00602 without TTA and 0.00161 with mirrors; those were not reproduced in
the paired mirror comparison. There was no paired no-TTA arm.

Preloading was outside timing and did not reduce the sampled device peak.
This does not show that the resident buffers are free. Starting from host
tiles accounts for only about 1% of the mirrored window time under this
prediction API, not the multi-second cost of mirroring. Keep the production
per-tile prediction and CPU stitch. Further investigation should measure
mirror forward execution and full-score readback, not just input staging.

#### Forward Vs. Score Readback

Run `readback_host`, `readback_resident`, and their `_mirror` counterparts
on the same frozen tiles. Each arm alternates untouched `predict_on_batch`
calls with calls fenced by reading one score through `keras.ops`. The
benchmark wraps the already-built Keras prediction callable without changing
its graph or the full FP32 output. Each warm pass checks all tile scores
against the same-process reference. These timings exclude blending and export.

Time through the fence includes Keras dispatch, input staging (for host
tiles), model/view execution and the one-value read. Time after the fence
includes Keras state handling and materializing the full NumPy result; it
is not a standalone transfer measurement. Use the paired increase in total
call time to gauge how much the probe perturbs the baseline. Compare the
resident no-TTA and mirror arms to see how much of the added time is already
spent before output materialization.

All four GPU arms completed with Keras 3.16.0 on BraTS case 009. Each arm
alternated six warm pairs, and the untouched and instrumented calls matched
tile scores exactly within each process. Each pass returned the same 192 MiB
of FP32 scores over eight tiles, regardless of view count.

| Tile input | TTA | Untouched calls | Through score-ready fence | After fence | Paired fence overhead |
| --- | --- | ---: | ---: | ---: | ---: |
| Host | None | 0.915 s | 0.793 s | 0.133 s | 10 ms |
| Resident | None | 0.890 s | 0.769 s | 0.127 s | 7 ms |
| Host | Eight mirror views | 6.439 s | 6.343 s | 0.109 s | 9 ms |
| Resident | Eight mirror views | 6.516 s | 6.421 s | 0.107 s | 12 ms |

These are per-metric medians, so the timings need not sum exactly. On
resident inputs, the mirrored calls added about 5.65 s before the fence.
Full-score materialization and the remaining Keras state handling took
about 0.11 s with mirrors, under 2% of the instrumented time. The 8.35x
increase through the fence is close to the eight-view count. This points
to executing the views, not returning their averaged FP32 scores, as the
main cost of mirroring on this case. The probe does not split network
forward time from device-side flip/inverse/accumulation or measure matched
upstream mirror time. The isolated placement arms are not a substitute for
the paired placement experiment above. Keep production inference unchanged.

#### Mirror Scaling Against Upstream

Run `nnunet_mirror_scaling.py upstream` with the frozen upstream artifacts,
`--dataset-root`, `--shared`, and `--output`. Run `medicai` with the same
`--shared` directory and the trained MedicAI checkpoint `--work` directory,
once with Keras JAX and once with Keras Torch. Keep the GPU and CUDA float16
compute matched, and use one isolated process per arm. Each arm warms both
policies, then alternates no TTA and all eight mirror views. The report
records the actual native window starts, input hash, architecture fields,
weight identities, warm latency ratio, and repeat score differences.

The two frameworks receive the same preprocessed voxels, but have different
trained weights and native accumulation: upstream uses FP16 GPU stitching;
MedicAI averages views and stitches in FP32. End-to-end window ratios are
the primary comparisons, not logits or Dice. An additional upstream-only
trace counts actual forwards and waits for one output value per tile; it is
diagnostic and not included in the uninstrumented baseline. The two MedicAI
arms use the same weights and score policy to help separate backend effects
from pipeline differences. The benchmark does not retrain either network.

All three arms completed on one Tesla T4. They used the same case 009
input hash, eight `128 x 128 x 128` windows, and three mirror axes. Five
alternating warm pairs reproduced each engine's own scores exactly.

| Path | No TTA | Eight mirror views | Median paired ratio | Sampled peak VRAM across both modes |
| --- | ---: | ---: | ---: | ---: |
| Upstream Torch | 0.954 s | 7.385 s | 7.69x | 2.28 GiB |
| MedicAI JAX | 1.242 s | 7.786 s | 6.30x | 4.57 GiB |
| MedicAI Torch | 1.772 s | 11.042 s | 6.22x | 5.82 GiB |

Warm windows include each engine's native stitching and score return, but
exclude preprocessing and export. JAX was 30% slower than upstream without
TTA and 5% slower with mirrors. The added time from the mode medians was
6.43 s upstream versus 6.54 s in JAX; mirroring does not widen the absolute
gap much on this case. The separately synchronized upstream trace verified
one and eight FP16 forwards per tile, but ran slower than the uninstrumented
native pass and is not the throughput baseline.

The topology audit found matching stage widths and convolution kernels, but
the final downsampling stride was `(2, 2, 1)` upstream and `(2, 2, 2)` in
MedicAI. Together with different weights and stitch precision, this prevents
attributing the remaining latency or VRAM gap to the backend alone. The two
MedicAI arms share weights, topology, and outputs' accumulation precision;
JAX was faster than eager Keras Torch in both modes. Keep the production
inference path. Use matched topology and clearly separated accumulation
policies before attributing the remaining difference to individual kernels.

#### Inference Regression, ACDC Export, And No-TTA Replay

The regression uses the same BraTS inputs and checkpoints with
`nnunet_mirror_scaling.py --track-memory --skip-trace --repeats 12`. Run
upstream first to stage the shared volume, then MedicAI on JAX. Each arm
keeps both warm modes in one process and samples device-wide use after each
synchronized volume, outside the timing interval. The first pass of each
mode is separate from the warm latency and memory series. Retained allocator
memory is not itself evidence of a leak; inspect the post-volume trend.

`nnunet_acdc_export_replay.py freeze` takes the ACDC dataset root and writes
one short upstream fold's held-out multiclass scores and geometry. Its
`replay` stage compares the same scores through both exporters without a
training model. Both cleanup learners use identical hard masks and the same
reference labels. Their fit patients are disjoint from the replay patients.
The report also compares explicit class-wise component rules, so a learner
selecting no class-wise rule does not skip the replay check.

`nnunet_upstream_stitch_profile.py` runs in another upstream process on the
same BraTS input. It replays copies of frozen resident logits through native
window handling and FP16 blending instead of evaluating the network again.
Replay includes tile staging, score copies, stitching, and host output; it
is not a pure blend-kernel timer. A separate trace fences on a single score
per tile. These clocks do not add up to an uninstrumented native pass.

The T4 regression and ACDC replay completed all five subprocesses. The
three BraTS reports used the same case, input hash, and window starts.
Both engines reproduced their own scores exactly in both TTA modes.

| Warm BraTS window | No TTA | Eight mirror views | Sampled peak VRAM | Post-volume VRAM (24 observations) |
| --- | ---: | ---: | ---: | ---: |
| Upstream Torch | 1.003 s | 7.711 s | 2.37 GiB | 0.72 GiB, unchanged |
| MedicAI JAX | 1.251 s | 7.916 s | 4.57 GiB | 4.57 GiB, unchanged |

MedicAI JAX was 2.7% slower with mirrors and 24.7% slower without TTA on
this repeat. Memory plateaued across the tested 24 warm volumes, not
necessarily across different shapes or longer sessions. In the isolated
upstream no-TTA diagnostic, the native window took 0.953 s, frozen tile
replay took 0.054 s and reproduced exact FP16 scores, and the separately
synchronized tile-ready trace took 0.914 s across eight tiles. Keep the
existing production inference policy.

All ten held-out ACDC volumes exercised resampling and produced identical
source-space masks, shapes, and affines. Eight cases passed the `1e-5`
probability tolerance outright. Two frames from one patient each had one
probability value above tolerance (overall maximum `1.48e-5`, zero changed
mask voxels). Both learners selected no cleanup rules from the six fit
frames. Explicit class-wise cleanup passed on two of four replay frames;
the other two, from the same patient as the probability outliers, differed
by two mask voxels each without a geometry change. The cleanup comparison
uses shared upstream masks, so the export discrepancies cannot cause those
cleanup differences. Preserve the tolerance and investigate the component
choices before signing off exact class-wise parity.

The component audit found that upstream retains every component tied for
largest, while MedicAI selected only the first. The corrected rule retains
all ties with the same connectivity. The follow-up logs component counts,
largest sizes and tie counts, differences under the previous rule, and
source XYZ/class coordinates for any probability values outside tolerance.
It freezes a new fold because the earlier raw scores were not archived.

On the new frozen ACDC fold, all ten source-space masks, shapes, and
affines matched. Learned cleanup still selected no rules in either engine.
Explicit class-wise cleanup matched exactly on all four replay frames; two
frames had a nontrivial LV cleanup with a unique largest component. None
had a largest-component tie, so the local 2D/3D tie regressions remain the
direct evidence for the tie fix. The new run does not reproduce the older
mask discrepancy on identical logits.

The unchanged `1e-5` probability gate passed on six frames. The remaining
four frames contained 55 channel values above that tolerance in total, with
a maximum difference of `1.54e-5` and no changed hard-label voxels. The new
logits, source references, and geometry were archived for targeted replay;
do not loosen the tolerance before investigating the resampling difference.

`nnunet_acdc_logit_precision.py` ran the native resampler and the MedicAI
JAX CPU path in separate processes on all ten archived inputs. It reproduced
all 55 probability outliers without involving NIfTI writing. The maximum
pre-softmax logit error was `1.06e-4`. Holding the resampled logits fixed
changed softmax scores by at most `2.38e-7`; holding softmax fixed reproduced
the `1.54e-5` maximum probability discrepancy. An independent FP64
half-pixel linear grid, with edge extension and nearest on the coarse axis,
matched the upstream FP32 logits exactly in each case. This isolates the
difference to MedicAI's in-plane resize numerics, not softmax or geometry.
The strict tolerance and the production resampler remain unchanged.

A benchmark-only Keras candidate computes half-pixel coordinate fractions
as integers before converting blend weights to FP32. On the same ten cases,
it removed all 55 outliers: maximum probability error was `3.58e-7`,
maximum logit error was `1.91e-6`, and no hard-label voxels changed. This
is stage-level evidence on JAX CPU. Check full exports and other geometry
paths before changing the production resampler.

Production now uses the integer-grid resize for source-space export only.
The archived-fold replay compared both production and the prior grid against
upstream. All ten cases passed on JAX and Torch CPU. The prior grid had 55
probability values outside `1e-5` (maximum error `1.54e-5`); production had
none (maximum error `3.58e-7`). Both grids matched every hard mask and the
source shape and affine. Torch also passed synthetic permuted binary,
multiclass, region-based, and anisotropic exports; focused TensorFlow
regressions passed. Preprocessing and cascade prior alignment are unchanged.

### ACDC Patient-Grouped Workflow

`nnunet_paired_acdc.py` can run `medicai` and `upstream` independently with
the same `--dataset-root`, distinct `--work` directories and a separate
`--output` report. The [ACDC training split](https://www.creatis.insa-lyon.fr/Challenge/acdc/databasesTraining.html)
provides ED and ES masks. The probe uses 15 patients, three per diagnosis
group, with both phases assigned to the same fold. Only fold 0 is trained
(10 training patients and 5 validation patients); the official testing
folder and the 4D cine stacks are not used. Labels 1, 2, and 3 are RV,
myocardium, and LV respectively; no label remapping is applied.

The two native planners choose their own patch, spacing, and batch settings.
Both arms run one epoch of 32 training batches and eight patch validation
batches for each of `2d` and `3d_fullres`. For each configuration, check
source-grid shape and affine and compute per-class Dice with one shared
evaluator, with TTA disabled. Compare the reported protocol digests before
comparing results. These are workflow smokes on anisotropic MRI, not an
official leaderboard score or an isolated backend-speed comparison. Cite
Bernard et al., IEEE TMI 2018, [10.1109/TMI.2018.2837502](https://doi.org/10.1109/TMI.2018.2837502).

The first two Kaggle submissions both stopped during cohort setup, before
planning or training. The Kaggle copy stores some volumes, including the
ED/ES scans and masks for patient 015, as a single NIfTI file inside a
NIfTI-named directory. The shared resolver now accepts that unambiguous
layout. The selected frame IDs, patient split, and class IDs are unchanged;
a directory containing multiple candidate volumes is rejected.

The paired rerun used matching cohort and split digests on one T4. MedicAI
completed both configurations and exported all ten held-out frames per
configuration. Upstream v2.8.1 also exported the frames, but the shared
scorer rejected its affine in both configurations. For example, the
`patient015_frame01` image and label have no coded qform, and their sforms
encode unit voxel sizes despite header zooms of 1.36719 x 1.36719 x 10 mm.
MedicAI preserved the selected source affine; upstream's SimpleITK reader
warned about the conflicting scales and the exported affine used the header
zooms. This is an inconsistent input header, not a demonstrated failure
to restore a consistent source grid.

| MedicAI configuration | Patch (channel omitted) | Batch size | Preprocess | Fit | Predict and score | Mean foreground Dice |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `2d` | 256 x 224 | 24 | 38.74 s | 68.58 s | 42.39 s | 0.00000 |
| `3d_fullres` | 20 x 256 x 224 | 2 | 14.21 s | 168.72 s | 34.11 s | 0.00043 |

No upstream Dice or comparable end-to-end timing was recorded. The one-epoch
fit times include startup, and the very low Dice is not evidence for or against
segmentation quality parity.

The benchmark now stages a shared fixture before training. For the known
conflict (uncoded qform and unit, axis-aligned sform), it applies the header
zooms while retaining the sform axis directions and origin. Only the NIfTI
header is rewritten; the voxel payload is copied unchanged. Other
conflicts and image/label grid mismatches fail rather than being repaired
by assumption. The fixture retains both original and staged hashes, and the
scorer still checks the complete source affine. Both readers agreed on
the staged geometry of patient 015's real ED/ES image and mask files.

```bash
python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc prepare \
  --dataset-root /data/acdc --work tmp/acdc-shared \
  --output tmp/acdc-shared/fixture.json --verify-simpleitk
python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc medicai \
  --fixture tmp/acdc-shared/fixture.json --work tmp/acdc-medicai \
  --output tmp/acdc-medicai/report.json
python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc upstream \
  --fixture tmp/acdc-shared/fixture.json --work tmp/acdc-upstream \
  --output tmp/acdc-upstream/report.json
```

The shared-fixture rerun reconciled 60 headers for 30 ED/ES pairs. NiBabel
and SimpleITK agreed on every staged grid, and the protocol digests matched
between engines. Both engines exported and scored all ten held-out frames
per configuration. Native plans agreed on the recorded target spacing,
patch, batch, kernels, strides, and feature widths for both configurations.

| Configuration | Prep: MedicAI / upstream | Fit: MedicAI / upstream | Prediction stage: MedicAI / upstream | Mean foreground Dice: MedicAI / upstream |
| --- | ---: | ---: | ---: | ---: |
| `2d` (256 x 224, batch 24) | 41.58 s / 14.71 s | 71.02 s / 104.91 s | 42.93 s / 34.82 s | 0.00000 / 0.00000 |
| `3d_fullres` (20 x 256 x 224, batch 2) | 14.03 s / 18.90 s | 165.51 s / 103.11 s | 34.87 s / 34.66 s | 0.00044 / 0.00000 |

Fit is one short epoch including startup. Upstream timings include CLI
startup; the upstream prediction number excludes the shared scorer, while
MedicAI wraps prediction and evaluation. These are workflow checks, not
warm-stage timing or quality parity. Near-zero Dice on both engines calls
for a longer paired run before comparing segmentation quality.

`--fingerprint-only --device cpu` on both engines saves the native fingerprint
and plan plus comparable per-case DHW spacing, cropped shape and retained
fraction, without preprocessing or training. Use one fixture for both. Check
case-level geometry first, then compare the native foreground intensity
statistics as descriptive values: each engine uses its own sampling policy.

The CPU audit completed for both engines. All 30 staged frames matched in
per-case spacing, cropped shape and retained fraction, not just the medians.
The shared median spacing was `(10.0, 1.48438, 1.48438)` mm and the median
cropped shape was `(9, 256, 216)`, both in DHW order. Median retained
fraction was 1.0. The native foreground intensity summaries were close
but not identical:

| Foreground statistic | MedicAI | Upstream 2.8.1 |
| --- | ---: | ---: |
| Mean | 140.9996 | 141.6584 |
| Standard deviation | 114.4016 | 114.6391 |
| 0.5th / 99.5th percentile | 24 / 667 | 24 / 666 |
| Sampled minimum / maximum | 0 / 1000 | 0 / 1071 |

MedicAI's MR fingerprint uses at most 10,000 foreground samples per case
without replacement; upstream uses a larger budget with replacement.
The raw fingerprint schemas differ as well. Beyond the previously matched
patch, batch, spacing and topology, the plans agreed on identity axis
permutations and unmasked MR z-score normalization. This audit compared
the computed fingerprints and plan choices; it did not compare voxel-level
preprocessing output or establish quality parity.

#### ACDC Longer Fold And Frozen Fit

After eight epochs of 64 steps, the same patient-grouped `3d_fullres`
validation fold had mean foreground Dice of 0.224 in MedicAI and 0.692
upstream. MedicAI recovered LV (0.671), but RV and myocardium were both
zero. Upstream scored 0.590, 0.674, and 0.813 on RV, myocardium, and LV.

The frozen replay removed online sampling and augmentation. Both engines
alternated the same two checksummed training batches (`20 x 256 x 224`,
batch size 2) with identical deep-supervision targets and fixed LR 0.01.
All three foreground classes were present in both batches. These Dice
scores are on the replayed **training** patches, not held-out volumes.

| Engine | Updates at step 128 | RV Dice | Myocardium Dice | LV Dice |
| --- | ---: | ---: | ---: | ---: |
| MedicAI / JAX | 125 | 0.000 | 0.000 | 0.712 |
| Upstream / PyTorch | 128 | 0.000 | 0.000 | 0.003 |

Both engines predicted only background at step 32. The two-batch replay
therefore shows that collapse can occur without online augmentation, but
does not reproduce upstream's lead on held-out cases or identify the cause
of the gap. Initialization was seeded separately, not weight-matched.
The native networks, mixed-precision behavior, and optimizer update counts
were not held equal. Raw loss values also differ by the Dice-loss convention
(`1 - Dice` versus `-Dice`).

The larger replay captured 64 unaugmented training batches covering all
20 training frames (10 patients), plus eight fixed validation batches.
Both engines used the same checked batch bytes, target heads, per-epoch
order, and polynomial learning-rate schedule for eight epochs of 64
steps. The same ten held-out source volumes as the longer native run were
scored from the final models, without TTA.

| Engine | Applied updates | RV Dice | Myocardium Dice | LV Dice | Mean foreground Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| MedicAI / JAX | 507 / 512 | 0.478 | 0.658 | 0.788 | 0.642 |
| Upstream / PyTorch | 512 / 512 | 0.002 | 0.463 | 0.747 | 0.404 |

MedicAI recovered all three classes on this replay, whereas upstream
barely recovered RV. That class gap was also visible on fixed validation
patches (RV Dice 0.447 versus 0.001), before source-space prediction and
export. Upstream's lead in the live run did not persist here. The replay
reused the same 64 batches each epoch, omitted live augmentation, and was
not a matched-initialization or matched-precision experiment. The result
does not establish native-workflow quality parity or identify augmentation
as the cause of the original gap.

The crossover protocol captures 512 successive batches from each native
workflow (eight epochs of 64), including its own preprocessing, sampling,
and augmentation. Each engine fits both captured streams in order, with
no reshuffling or added augmentation during replay. All four fits use the
same polynomial schedule, common unaugmented validation patches, and
the same held-out source-space scorer without TTA. Capture records the
foreground voxel counts, validates deep-supervision shapes and IDs, and
stores one checksummed batch per file so replay does not need to keep
the full streams in memory. The upstream capture uses the stock spatial
and intensity transforms with its augmentation worker pool disabled for
deterministic capture; that setting does not disable augmentation.

If the Dice gap follows the stream, the result points to the combined
input path, not specifically augmentation. If it follows the engine
across both streams, control for initialization, precision, and updates
before attributing it to the optimizer or network.

The four crossover fits completed. Batch hashes, order, and learning
rates matched within each stream, and weight initialization hashes matched
within each engine. The table contains final source-space Dice on the
same ten held-out volumes.

| Training engine | Captured stream | RV Dice | Myocardium Dice | LV Dice | Mean foreground Dice |
| --- | --- | ---: | ---: | ---: | ---: |
| MedicAI | MedicAI | 0.588 | 0.601 | 0.746 | 0.645 |
| MedicAI | Upstream | 0.549 | 0.573 | 0.785 | 0.636 |
| Upstream | MedicAI | 0.608 | 0.625 | 0.776 | 0.670 |
| Upstream | Upstream | 0.000 | 0.000 | 0.673 | 0.224 |

This is an engine-by-stream interaction, not a consistent advantage for
either engine. The upstream fit on its own frozen stream also had zero
RV and myocardium Dice on the common validation patches, before export.
Both streams contained every foreground class in all 512 batches. The
upstream stream had about 1.4% more RV voxels, so a simple shortage of
foreground voxels does not explain the collapse. Upstream's original
live fold reached 0.692; the single-threaded capture uses the same stock
transforms but not the same sample order or augmentation draws as that run.

The independent CPU cache audit found matching preprocessed grids for
all 30 volumes (20 train, 10 validation). Median image MAE was
`7.46e-8`, and mean cache-label Dice across matched grids was 0.99976
(RV), 0.99929 (myocardium), and 0.99942 (LV). These are cache comparisons,
not model scores, and make a large voxel-preprocessing discrepancy
unlikely in this cohort. A useful next control is to freeze the same
pre-augmentation crops and vary only the augmentation stage over more
than one seed. Compare per-class learning before changing defaults.

The fixed-crop follow-up passes copies of each enlarged pre-augmentation
crop to three policies: center crop only, MedicAI augmentation, and stock
upstream augmentation. Each augmented policy uses two seeds; the
unaugmented control runs once. All views share categorical cleanup and
deep-supervision target generation. The five fits use the same native
upstream network and optimizer, initialization hash, learning-rate
schedule, and held-out samples. This isolates augmentation for the engine
that showed the largest stream-dependent effect; it does not measure
the interaction for every engine or establish a better default across
datasets.

All five fixed-crop fits completed eight epochs of 64 batches, with the
same initialization, 512 ordered crops, eight frozen validation batches,
and ten held-out volumes. These are source-space Dice scores with the
same upstream nnU-Net 2.8.1 training engine in every arm.

| Augmentation | Seed | RV Dice | Myocardium Dice | LV Dice | Mean foreground Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Center crop only | n/a | 0.0001 | 0.4740 | 0.7388 | 0.4043 |
| MedicAI | 71 | 0.0000 | 0.0000 | 0.7106 | 0.2369 |
| MedicAI | 99 | 0.0000 | 0.0000 | 0.6606 | 0.2202 |
| Upstream | 71 | 0.4978 | 0.2559 | 0.7414 | 0.4984 |
| Upstream | 99 | 0.0000 | 0.0000 | 0.7022 | 0.2341 |

Changing upstream's augmentation draws alone was enough to change
whether RV and myocardium were recovered in this short fit. Both
MedicAI seeds and upstream seed 99 failed to recover either class;
without augmentation, myocardium recovered but RV did not. This
supports augmentation sensitivity under the fixed-crop protocol, not
a seed-independent policy ranking or an explanation of the entire
live-workflow gap. Inspect per-class learning over more draws or
isolate spatial and intensity transforms before changing defaults.

#### Deterministic Augmentation Tensor Comparison

`nnunet_augmentation_parity.py` sends the same synthetic image and label
arrays to both native transform paths on CPU. It compares the no-random
path and a fixed flip, a 1.25 output-to-input zoom, and a 0.21-radian
in-plane rotation separately. Crop, mask cleanup, and deep-supervision
downsampling are applied by each library, not by a shared helper. The
comparison converts upstream arrays to channel-last and checks image
values at absolute tolerance `1e-5` and categorical targets exactly.

Against nnU-Net 2.8.1 / batchgeneratorsv2 0.3.10, all 12 native 2D,
3D, and anisotropic dummy-2D checks matched on Keras 3.16.0, both Torch
eager and JAX JIT. Disabled augmentation and mirror produced exact
images; zoom and rotation had maximum absolute image error `3.82e-6`.
Every mask and deep-supervision output matched exactly in these cases.

One deliberate mixed-parity crop differed: for `(34, 39)` to
`(25, 28)`, MedicAI starts at `(4, 5)` and upstream starts at `(5, 5)`.
The final mask differed at 41 of 700 pixels. MedicAI's normal enlarged
patch sizing aligns source/target parity; this fixture does not show
that the standard ACDC path hits the offset. This probe does not assess
real-case transform distributions, intensity augmentation, or composed
random pipelines. No production transforms changed.

# nnU-Net Backend Comparison

The matched BraTS benchmark uses one T4, the same three-case preprocessed cache,
and two `3d_fullres` fold 0 epochs (250 training and 50 validation batches each).
It compares the TensorFlow eager-augmentation and JAX compiled-augmentation
recipes, including their respective model JIT settings. This is not a
backend-only or JIT-only comparison.

After downloading the Kaggle outputs, compare the two backend directories:

```bash
python benchmarks/trainer_benchmark/nnunet/training/nnunet_backend_comparison.py path/to/tensorflow path/to/jax
```

The comparison rejects mismatched plans, folds, or revisions and incomplete
runs. It reports first- and warm-epoch times, optimizer updates, augmentation
worker time, and each framework's allocator peak. Worker timings overlap; the
allocator peaks do not represent total device usage.

### BraTS 3D on One T4

[Kaggle v35](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/35)
ran revision `62d2af0` with `128 x 128 x 128` patches, batch size 2, and
`mixed_float16`. Both recipes completed 250/50 batches in each epoch with
finite losses and zero error when reloading their own final checkpoint.

| Measurement | TensorFlow 2.21, JIT off | JAX 0.12.1, JIT on |
| --- | ---: | ---: |
| First epoch | 44m 03s | 10m 06s |
| Warm epoch | 43m 18s | 8m 33s |
| Total fit | 89m 04s | 19m 06s |
| GPU allocator peak | 11.20 GiB | 5.09 GiB |
| Augmentation worker seconds per patch | 20.50 | 1.06 |
| Applied optimizer updates | 500 | 496 |

JAX's loss scale decreased from 32768 to 2048; TensorFlow's stayed at 32768.
These are short-run performance measurements, not quality comparisons. They
favor the JAX recipe on this workload but do not isolate the effect of JIT
or justify changing defaults across devices and datasets.

## Real Thick-Slice 3D Workflow

Download and unpack [MSD Task05 Prostate](https://medicaldecathlon.com/dataaws/).
With `medicai[nnunet]` and your Keras backend installed, run:

```bash
python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_thick_slice --dataset-root path/to/Task05_Prostate --work-dir path/to/empty_work_dir
```

The runner selects three labeled scans with a unique coarse axis and splits
the packed T2/ADC channels into separate NIfTI files. It records the default
plan, then halves the held-out scan's coarse-axis spacing in a bounded smoke
plan. It checks that image and label planes are repeated exactly,
trains one fold for two batches, reopens the final checkpoint, and verifies
source-space shape, affine, and multiclass probabilities. This tests the
workflow, not segmentation quality or default-plan performance.

The native Windows CPU smoke passed on JAX 0.12.1 and TensorFlow 2.21.0 with
Keras 3.16.0. Cases were `prostate_00` through `prostate_02`. The planner
proposed `3.6 x 0.625 x 0.625 mm` spacing in DHW order. The controlled run
halved `prostate_00`'s original 4 mm slice spacing to 2 mm: the channel-last
cache grew from `(15, 320, 320, 2)` to `(30, 320, 320, 2)` with exact image
and label repetition. After fitting and reopening fold 0, each backend
restored the held-out source shape `(320, 320, 15)`, affine, and three
normalized probability channels.

The JAX CPU rerun with label-aware resampling also passed. The held-out
case still repeated its labels exactly. The two cases that also resized
in-plane differed from the nearest-neighbor cache at 484 and 359 voxels,
respectively, with no new IDs. The smoke fit, checkpoint reload, and
source-space export passed under the new saved plan.

### Interrupted 3D NIfTI Training

Use the same local dataset to verify recovery and export in separate processes:

```bash
export KERAS_BACKEND=jax JAX_PLATFORMS=cpu
python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_nifti_resume start --dataset-root path/to/Task05_Prostate --work-dir path/to/empty_work_dir
python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_nifti_resume resume --work-dir path/to/empty_work_dir
python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_nifti_resume export --work-dir path/to/empty_work_dir
```

This probe retains the planner's spacing and axis order, but reduces patch
and model size for a bounded CPU fit. The first process stops after saving
epoch 1. The second checks that every preprocessed case is reused, restores the
optimizer and weights byte-for-byte, and finishes epoch 2. The third loads the
final checkpoint and verifies the held-out NIfTI shape, affine, probability
channels, and decoded labels. The three JSON reports are workflow
evidence, not performance or segmentation-quality measurements.

The Windows JAX CPU run passed on `prostate_00` through `prostate_02`.
Planning selected approximately `3.6 x 0.625 x 0.625 mm` in DHW order.
The second process reused all three cases and restored the state at two
optimizer updates, then finished at four updates. The third process restored
the held-out `prostate_00` shape `(320, 320, 15)`, its original affine, and
three normalized probability channels.

For the isotropic region-based workflow, start with `--dataset brats` and
point `--dataset-root` at BraTS2020 training data. Use the same `resume` and
`export` commands with that workspace. The BraTS check verifies ordered
region thresholds and label overwrite precedence, not an exclusive softmax
or argmax.

The Windows JAX CPU run on `BraTS20_Training_001` through `_003` used a
1 mm isotropic plan with no effective coarse resampling axis. It reused all
three caches, restored weights and optimizer state exactly, and finished at
four optimizer updates. A fresh process exported held-out case `_001` at
`(240, 240, 155)` with its source affine and the ordered `whole_tumor`,
`tumor_core`, and `enhancing_tumor` probability channels. The hard labels
matched thresholding those channels in region class order.

The [planner and augmentation parity audit](nnunet_plan_parity.md) compares
the native plans from those same two subsets without running training or
using the bounded patch overrides.

### Cubic Convolution Compared With Cubic Spline

MedicAI's opt-in `bicubic` and `tricubic` modes use Keys cubic convolution
with replicated edge samples. They are not numerically equivalent to the
prefiltered order-3 spline used by upstream nnU-Net. On the normalized
`prostate_00` cache above, resizing each `320 x 320` plane to `256 x 288`
gave RMSE of 0.0170 (T2) and 0.0040 (ADC) against the upstream-style
reference (`scikit-image`, order 3, edge padding, no anti-aliasing).
Maximum absolute errors were 0.2495 and 0.0764. A whole-volume resize to
`21 x 256 x 288` gave RMSE of 0.0323 and 0.0424. These are interpolation
differences in normalized units, not segmentation accuracy measurements.
The nnU-Net preprocessing recipe remains unchanged.

[Kaggle v36](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/36)
passed all 12 cubic-resize tests on JAX 0.12.1 and one T4, including the
device-placement and compiled-versus-eager checks. Independent VTK 9.7.2
goldens now cover half-pixel and aligned-corner sampling in the
[resize tests](../../../test/utils/test_image.py), without a VTK dependency.

### CUDA Label Resampling

[Kaggle v37](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/37)
exposed three failures at exact 0.5 class memberships on JAX CUDA. With
integer half-pixel weights, [v38](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/38)
passed all 27 tests on a T4 at revision `d98084f`. The original eager and
JIT CUDA assertions, both VTK fixtures, and the new midpoint and
large-denominator tests passed without skips.

### Prefiltered Cubic Spline Resampling

The Keras spline uses a separable prefilter and cubic B-spline sampling. It is
distinct from the shared Keys convolution. New nnU-Net plans use cubic spline
by default. Pass `pipeline.plan(image_resampling="linear")` to use the former
recipe. Benchmark commands with explicit recipes still use those recipes.
To compare each plane and the whole volume with upstream-style scikit-image
resize, install `scikit-image` in the benchmark environment and run:

```bash
python -m benchmarks.trainer_benchmark.nnunet.planning.nnunet_spline_reference path/to/image.nii.gz --target-shape 21 256 288 --device cpu
```

The report includes maximum error and RMSE in normalized units, plus warm
Keras wall time including readback. `--device gpu` requires an actual GPU
result and does not change preprocessing defaults.

On JAX CPU, `prostate_00` with `0.6 x 0.6 x 4.0 mm` source spacing matched
scikit-image within `1.91e-6` in-plane and `1.67e-6` over the full volume.
The two-modal input was resized to `15 x 256 x 288` and `21 x 256 x 288`,
respectively. These comparisons apply upstream-style clipping after the
kernel's unclipped interpolation. To exercise the saved recipe through
preprocessing, fit, checkpoint reload, and export, run the thick-slice
benchmark above with `--image-resampling cubic_spline` and `scikit-image`
installed. This run also changes in-plane spacing to exercise the spline
rather than just nearest-neighbor sampling on the coarse axis.

The three-case JAX CPU spline workflow resized the held-out cache from
`15 x 320 x 320 x 2` to `30 x 256 x 256 x 2`. Its in-plane values matched
scikit-image within `1.19e-6`, and paired slices matched exactly. After a
two-step smoke fit, the reloaded checkpoint exported three probability
channels and a label map on the original `320 x 320 x 15` NIfTI grid with the
original affine. This verifies the workflow, not segmentation quality.

[Kaggle v39](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/39)
passed all 22 CUDA-session tests at revision `f2a681d`, including spline
device placement and JAX JIT. The BraTS `BraTS20_Training_001_t1.nii` volume
matched scikit-image 0.26.0 within `3.82e-6` on a T4, both in-plane
(`155 x 192 x 256`) and as a volume (`128 x 192 x 256`). The warm resize
calls including host readback took 72 ms and 52 ms, respectively. This is a
single-volume check, not an end-to-end preprocessing benchmark.

### Matched Image Resampling Profile

With JAX, `psutil`, `scikit-image`, and `medicai[nnunet]` installed, run each
recipe in a fresh process on the same NIfTI image and grid:

```bash
KERAS_BACKEND=jax JAX_PLATFORMS=cpu python -m benchmarks.trainer_benchmark.nnunet.planning.nnunet_resampling_profile \
  /data/BraTS20_Training_001_t1.nii --target-shape 128 192 256 \
  --device cpu --mode volume --recipe cubic_spline --output spline_cpu_volume.json
```

Repeat with `--recipe linear` and use `--mode slices` to keep depth fixed.
For a single-GPU kernel comparison, set `CUDA_VISIBLE_DEVICES=0`,
`JAX_PLATFORMS=cuda,cpu`, and `XLA_PYTHON_CLIENT_PREALLOCATE=false`, and use
`--device gpu`. CPU timings use the production image-resampling step;
GPU timings use the same interpolation kernels without the pipeline's CPU
placement. Both include input transfer and readback when applicable. The
profile reports first-call time and warm median separately, samples process RSS
every 5 ms, and reports the JAX allocator high-water mark on GPU. RSS includes
runtime, loaded input, and output validation; allocator peak is not whole-device
GPU usage. Neither path measures normalization, label resampling, disk writes,
or training.

On Windows with JAX CPU, two-modality `prostate_00` (`15 x 320 x 320 x 2`)
had the following five-call warm medians and sampled peak RSS. These are
single-case measurements, not end-to-end pipeline or GPU results.

| Output grid (D x H x W) | Linear | Cubic spline | Peak RSS, linear / spline |
| --- | ---: | ---: | ---: |
| `10 x 192 x 256` (volume) | 39 ms | 121 ms | 352 / 425 MiB |
| `15 x 192 x 256` (slices) | 43 ms | 81 ms | 358 / 390 MiB |

[Kaggle v40](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/40)
ran the matched profile at `f07150c` on JAX 0.12.1 and Keras 3.16.0. Each
recipe ran in a fresh process on the same `155 x 240 x 240 x 1` BraTS case 001
T1 volume. All four reference tests passed. Each table entry lists linear
first, then spline; warm times are medians of five calls.

| Path | Grid (D x H x W) | Cold time | Warm time | Peak memory |
| --- | --- | ---: | ---: | ---: |
| CPU pipeline volume | `128 x 192 x 256` | 1.32 / 2.92 s | 242 / 792 ms | 1695 / 1882 MiB RSS |
| CPU pipeline slices | `155 x 192 x 256` | 1.44 / 2.00 s | 333 / 634 ms | 1745 / 1923 MiB RSS |
| T4 volume kernels | `128 x 192 x 256` | 1.68 / 4.84 s | 51 / 76 ms | 332 / 589 MiB allocator |
| T4 slice kernels | `155 x 192 x 256` | 1.61 / 3.15 s | 57 / 66 ms | 382 / 540 MiB allocator |

This benchmark measures only the image-resampling cost on one case;
it does not establish whether either recipe improves segmentation quality.
The [20-case spacing audit](nnunet_plan_parity.md#variable-spacing-and-thick-slices)
compares the resulting values against upstream nnU-Net.

### Matched BraTS Augmentation Profile

With JAX, `psutil`, `scikit-image`, and `medicai[nnunet]`, prepare a shared cache
and run each loader in a fresh process:

```bash
export KERAS_BACKEND=jax JAX_PLATFORMS=cpu
python -m benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_profile --work-dir /tmp/brats-profile \
  --dataset-root /data/brats2020 --force-masks
python -m benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_profile --work-dir /tmp/brats-profile \
  --recipe spatial --output spatial.json
python -m benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_profile --work-dir /tmp/brats-profile \
  --recipe intensity --output intensity.json
```

The benchmark uses three real BraTS cases, one reader thread, the planner's
3D full-resolution patch and batch sizes, and identical sampling and spatial
seeds. The spatial baseline uses the same post-crop mirroring boundary to
avoid differences on odd crop offsets. Confirm that the target digests match
before comparing warm batch times and sampled process RSS. `--force-masks`
exercises all four modalities' mask handling rather than relying on the
fingerprint heuristic. This is a CPU loader profile, not a model fit or a
segmentation-quality test.

[Kaggle v41](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/41)
ran this comparison at `988e863` using JAX 0.12.1 on CPU. Both streams used
`128 x 128 x 128` patches, batch size two, four modalities, and ten batches.
The profile enabled masks for all four modalities. Target digests matched
exactly across recipes, while image digests differed.

| Recipe | First batch | Median warm batch | Sampled peak process RSS |
| --- | ---: | ---: | ---: |
| Spatial only | 8.05 s | 2.83 s | 4,010 MiB |
| With intensity and mask restoration | 12.46 s | 4.16 s | 4,291 MiB |

The opt-in recipe took 1.47 times as long for the median warm batch and added
281 MiB of sampled peak RSS in this setting. Keep the spatial-only default
until training quality and production loader throughput are evaluated.

### Matched BraTS Fit Smoke Test

This historical smoke test ran each recipe in a fresh JAX process on one GPU
against the same BraTS cache. The temporary fit scripts are no longer maintained.

Both runs retain the saved 3D patch and batch sizes, use the same holdout and
seed, and start with a fresh optimizer. The comparison matches the initial
weights, network and compile settings, and batch counts. The default smoke
budget is eight training and two validation batches per recipe. Each run
reopens the final checkpoint, checks patch predictions against the in-memory
model, and exports the held-out case on its original NIfTI grid. This checks
workflow compatibility; the measured losses do not establish higher quality.

For a combined recipe check, prepare separate work directories with
`--image-resampling linear` and `--image-resampling cubic_spline`. Pass the
same `--spacing-scale 1.25 --force-masks` to each preparation step. The explicit spacing
change exercises interpolation on BraTS even when the raw spacing already
matches the unmodified plan. Fit the linear cache with `--recipe spatial`
and the cubic cache with `--recipe intensity`, using `--pipeline-recipe`
on both runs to bypass the timing probe's matched-transform overrides.
The comparison was performed in a fresh process against the cached labels,
normalization masks, and fit controls.
This compares the two configurations as a whole; it is not
an ablation or a quality benchmark, and it does not change library defaults.

[Kaggle v42](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/42)
passed at `c233d73` on JAX 0.12.1 with mixed float16 on one Tesla T4. Both
recipes used `128 x 128 x 128` patches, batch size two, and matching initial
weights, folds, network, and compile settings. The shared cache retained
normalization masks for all four modalities.

| Recipe | Fit time | Peak JAX GPU allocator | Train loss | Validation loss |
| --- | ---: | ---: | ---: | ---: |
| Spatial only | 237.25 s | 5.027 GiB | 1.7234 | 1.7145 |
| Intensity and mask restoration | 248.94 s | 5.027 GiB | 1.7198 | 1.7172 |

Each run completed eight optimizer updates and two validation batches. Both
reloaded the final weights with zero patch-prediction error and exported the
held-out case on its original `240 x 240 x 155` NIfTI grid and affine. Fit time
includes compilation. The roughly 5% increase in this short fit is not a
steady-state throughput estimate, and the small loss differences are not
evidence of segmentation quality. Intensity augmentation remains opt-in.

For matched revisions of the same recipe, the fit report also gives the
intervals between training-batch completion callbacks (including loader and
training work), the warm median excluding the first interval, and a digest
of the reloaded final weights. This keeps warm batch timing separate from
fit time, which also includes compile, validation, and checkpoint work.

### BraTS Intensity Stage Profile

With JAX and `medicai[nnunet]`, profile the seven intensity operations and the
composed image-only recipe on one centered four-modality BraTS patch:

```bash
KERAS_BACKEND=jax JAX_PLATFORMS=cpu python -m benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_stages \
  --dataset-root /data/brats2020 --output intensity_stages.json
```

The profiler synchronizes JAX execution and reports the first call separately.
For each stage, it measures normal recipe gates and a forced-active diagnostic
that enables every channel. An unchanged output can indicate a skipped gate
or a sampled identity. Output comparisons happen outside the timing window.
The composed timing excludes spatial transforms, masking, patch sampling,
prefetching, and disk reads; isolated medians are not a loader breakdown and
should not be added together. `--synthetic --patch-size 12 16 16` is available
for a small profiler smoke check.

[Kaggle v43](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/43)
profiled `BraTS20_Training_001` at `a473692` on JAX 0.12.1 (CPU, JIT enabled).
Each normal-gate run timed 24 warm calls; each forced-active run timed six.
The intensity recipe order and thick-axis regression test passed.

| Stage | Normal median (ms) | Unchanged calls | Unchanged median (ms) | Forced-active median (ms) |
| --- | ---: | ---: | ---: | ---: |
| Gaussian noise | 232.0 | 22/24 | 231.8 | 239.7 |
| Gaussian blur | 29.0 | 20/24 | 28.5 | 201.4 |
| Multiplicative brightness | 15.9 | 18/24 | 16.0 | 14.9 |
| Contrast | 63.4 | 20/24 | 63.2 | 68.5 |
| Simulated low resolution | 14.1 | 18/24 | 13.5 | 80.3 |
| Inverted gamma | 141.4 | 20/24 | 141.4 | 143.5 |
| Gamma | 116.0 | 15/24 | 115.1 | 116.2 |

The composed image-only recipe took a median of 485.5 ms per warm patch and
3.30 s on its first call. In that revision, even skipped noise gates generated
full-patch noise. The current recipe gates that work; use the matched profile
below for current timings, and a loader comparison before attributing an
end-to-end speedup to an intensity change.

### Matched JAX Augmentation Benchmark

`benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_jit` compares eager and `Compose(jit_compile=True)`
on JAX CPU, where the nnU-Net loader runs augmentation. It needs no dataset:

```bash
KERAS_BACKEND=jax JAX_PLATFORMS=cpu python -m benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_jit \
  --patch-size 128 128 128 --channels 4 --suite intensity --iterations 50 \
  --output nnunet-intensity-jit.json
KERAS_BACKEND=jax JAX_PLATFORMS=cpu python -m benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_jit \
  --patch-size 64 64 --channels 3 --output nnunet-2d-jit.json
```

- **Per-stage:** Seven intensity operations and the composed intensity recipe
  on the same device-resident image. Blur, brightness, and low-resolution
  simulation already use the public transforms. Gamma, inverted gamma, and
  contrast also have matched public-transform controls with the same recipe
  options and seeds. Noise has no direct control because its patch-level
  random standard deviation and gate are specific to nnU-Net.
- **Full patch:** Matched eager and JIT calls to `AugmentationPipeline` with
  the same enlarged input and per-patch keys, with and without intensity
  augmentation. This includes conversion, spatial warping, cropping,
  mirroring, and label handling, but not patch sampling, normalization masks,
  center-output optimization, Grain, disk I/O, or training. See the spatial
  warp and loader probes for those costs.
- **Readout:** First call (includes tracing/compilation, not a compile-only
  timer), warm median and p95 after warm-up, and matched image/label checks.
  Eager disables outer `Compose` JIT; JAX can still compile individual ops.
  Results are synchronized before stopping the timer; NumPy materialization
  and parity checks are outside it. `eager_over_jit` above 1 favors JIT.
  Check `mismatch_calls` before drawing conclusions about speed. For the
  intensity stages, `changed_warm_calls` and the changed-only median help
  distinguish a skipped gate from active work. `--force-active --suite intensity`
  enables every gate for a separate worst-case diagnostic, not a production
  throughput estimate.

Use a fresh process per shape and the same hardware and package versions for
comparisons. The generic transform benchmark compiles its own adapter and times
materialization, so compare the matched controls in this report rather than
dividing timings across the two tools. Use `--suite patch` for just the patch
path, or omit `--suite` to run both.

For the effect of **JIT boundaries on a chain**, run the separate ablation:

```bash
KERAS_BACKEND=jax JAX_PLATFORMS=cpu python -m benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_jit \
  --suite boundaries --patch-size 64 64 64 --channels 4 --iterations 50 \
  --output nnunet-jit-boundaries.json
```

`barrier_jit` is standard `Compose` on JAX CPU: one compiled callable per
chain, with an XLA optimization barrier between adjacent transforms.
`no_barrier_jit` compiles the same chain as one callable without barriers.
`staged_jit` dispatches one compiled callable per transform and waits only at
the end of the patch. The arms use fresh transforms with the same seeds and
preserve nnU-Net's existing split around the crop. No production setting is
changed. The separate single-transform benchmarks have no adjacent transforms
and therefore no barrier effects to measure.

The report covers the intensity chain and both patch recipes. Read first-call
latency and warm p95 separately from the paired warm-time ratios. A ratio below
1 favors the alternative to the default barrier arm; `faster_calls` counts how
often it won on the same patch key or intensity seed sequence. Rerun in fresh
processes before interpreting a small gap. `--force-active` only affects the
intensity-only chain in this ablation, not the patch recipes.

#### Lazy Gaussian Noise

[Kaggle v44](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/44)
compared the original noise stage (`f2963df`) with the gated draw (`98101a8`)
on one JAX CPU host, using fresh processes, one shared BraTS cache, and the
same seed and recipe. Across 10 batches of two `128 x 128 x 128` patches,
both image and target hashes matched. Five regression cases passed on the
notebook's T4, including eager and compiled seeded replay.

| Loader metric | Original | Gated draw |
| --- | ---: | ---: |
| Median warm batch | 3.844 s | 3.467 s |
| First batch, including compilation | 11.04 s | 10.90 s |
| Sampled peak process RSS | 4.19 GiB | 4.19 GiB |

The warm median fell by about 9.8% in this short loader run. In the separate
stage profiles, median unchanged-call time fell from 231.8 ms (v43) to 13.6 ms
(v44); only two of 24 normal-gate calls changed the patch in both profiles.
These stage timings span different notebook runs and are not a throughput
estimate. The recipe probabilities and the opt-in default are unchanged.

#### Lazy Gamma Correction

[Kaggle v45](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/45)
compared always-computed gamma (`9811b50`) with gated normal and inverted
gamma (`d1a819a`). Both versions used lazy Gaussian noise, the same seed, and
one shared BraTS cache. Images and targets were byte-identical across all 10
batches of two `128 x 128 x 128` patches. Five regression cases passed on
the notebook's T4, including normal and inverted gamma for 2D and 3D.

| Loader metric (JAX CPU) | Original | Gated correction |
| --- | ---: | ---: |
| Median warm batch | 3.684 s | 3.267 s |
| First batch, including compilation | 11.75 s | 11.43 s |
| Sampled peak process RSS | 4.19 GiB | 4.19 GiB |

The warm median fell by 11.3% in this matched run. In the separate v44/v45
stage profiles, the median unchanged call fell from 138.2 to 15.1 ms for
inverted gamma and from 112.0 to 14.1 ms for normal gamma. Median changed
calls were higher in the v45 stage profile (164.5 vs. 138.9 ms, and 137.1 vs.
116.9 ms, respectively); those timings come from different notebook runs.
The fitted gamma curves, recipe probabilities, and opt-in default did not
change.

#### Lazy Contrast

[Kaggle v46](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/46)
compared always-computed contrast (`76c8f1a`) with gated contrast (`bda8c6c`).
Both versions used gated noise and gamma, the same seed, and one shared BraTS
cache. Images and targets were byte-identical across all 16 batches of two
`128 x 128 x 128` patches. All seven regression cases passed on the notebook's T4.

| Loader metric (JAX CPU) | Original | Gated correction |
| --- | ---: | ---: |
| Median warm batch | 3.158 s | 3.076 s |
| First batch, including compilation | 10.27 s | 10.22 s |
| Sampled peak process RSS | 4.19 GiB | 4.19 GiB |

The warm median fell by 2.6% in this matched run. In the separate v45/v46
stage profiles, the median unchanged contrast call fell from 66.1 to 13.5 ms.
Those stage timings span different notebook runs, and the loader comparison
does not measure training throughput.

#### Matched Intensity Training Replay

[Kaggle v47](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/47)
compared the original intensity implementation (`f2963df`) with all three
gated optimizations (`c74e883`) on one JAX Tesla T4 using mixed float16.
The two runs shared the BraTS cache, fold, recipe, and initial weights. Each
used eight optimizer updates and two validation batches with two `128 x 128 x 128`
patches per batch. All seven notebook regression checks passed.

| Training metric | Original | Gated |
| --- | ---: | ---: |
| Total fit, including compilation | 250.58 s | 245.43 s |
| Median warm training batch interval | 1.158 s | 1.175 s |
| Peak JAX allocator | 5.027 GiB | 5.027 GiB |

Both final checkpoints reloaded with zero patch-prediction error and exported
on the original `240 x 240 x 155` NIfTI grid and affine. The final weight
hashes differed, and absolute differences between exported probabilities had
a mean of 0.000246 and a maximum of 0.01150. The short run verifies that
training and export complete; it does not establish a warm throughput gain
or bitwise GPU replay. A follow-up should compare the exact batches consumed
by each fit and run an identical-input GPU repeat to isolate the difference.

Use `--capture-batches /tmp/capture` on the fit benchmark to write the
ordered train and validation inputs actually consumed by Keras JAX steps,
including every deep-supervision target. This excludes adapter shape probes
and batches prefetched but never consumed. Use
`--replay-batches /tmp/capture` with a new output directory to rerun the fit
on those same batches in order. Reports include per-batch tensor digests.
Capture/replay timings are diagnostic only: hashing and writing the batches
add overhead and should not be included in a throughput comparison.

#### Fit Batch Diagnosis

[Kaggle v48](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/48)
repeated the live comparison and ran two fresh fits on the exact same
captured baseline batches. All four fits started with identical weights,
completed eight updates and two validation batches, and reloaded with zero
patch-prediction error. Both batch trace tests passed.

| Comparison | Consumed inputs | Mean absolute export difference | Max absolute export difference |
| --- | --- | ---: | ---: |
| Original vs. gated live fit | First of eight train batches differed in images and every target head; all other batches matched | 0.0002463 | 0.01148 |
| Fixed replay A vs. B | All eight train and two validation batches matched byte-for-byte | 0.00004144 | 0.001430 |

The fixed-input fits still produced different final weight hashes, so the
JAX mixed-float16 training path on this T4 was not bitwise reproducible even
with identical inputs. The first live mismatch also affected the final and
auxiliary labels, which the intensity stages do not modify. This shows an
input difference as well, but does not identify its source. Trace the first
batch's sampled case IDs, crop coordinates, and spatial transforms, including
any earlier adapter reads, before changing augmentation or sampler behavior.

#### Grain Read-Order Probe

This historical probe compared seeded batches with and without an extra
two-batch read and with different Grain reader thread counts. The
[sampler regression tests](../../../test/nnunet/sampling/test_nnunet_sampling_seed.py)
now cover read-order invariance.

The crop-only run disables spatial and intensity transforms; the augmented run
uses the opt-in intensity recipe with its normal spatial transforms. In the local
synthetic-cache smoke, all four crop-only batches matched in both comparisons
after keying case and crop selection by seed and epoch slot. All four fully
augmented batches still differed in both comparisons. This probe verifies inputs,
not GPU determinism or throughput, and does not identify the exact cause of the
historical first-batch mismatch.

[Kaggle v49](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/49)
compared the original sampler (`a9b5e0b`) with the epoch-slot-seeded sampler
(`5112940`) on the same preprocessed BraTS cache using JAX CPU. All five
sampler regression tests passed.

| Stream | Read perturbation | Original mismatches | Fixed mismatches |
| --- | --- | ---: | ---: |
| Crop only | Two extra reads before iteration | 4/4 | 0/4 |
| Crop only | Three reader threads instead of one | 4/4 | 0/4 |
| Fully augmented | Two extra reads before iteration | 4/4 | 4/4 |
| Fully augmented | Three reader threads instead of one | 4/4 | 4/4 |

In both augmented comparisons, images and every target head still differed.
This verifies stable case and crop selection, not read-order-independent
augmentation. The remaining target is to key spatial augmentation draws to
the patch rather than the order in which workers read it.

The patch-keyed follow-up uses the stream seed, absolute batch index, and
patch slot for both spatial and intensity draws. On the local synthetic
cache, all four fully augmented batches matched in both probe comparisons.
The regression cases also check 2D and 3D streams with spatial-only and
masked intensity augmentation. This checks data inputs, not bitwise GPU
training.

[Kaggle v50](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/50)
compared unkeyed augmentation (`80c5933`) with patch-keyed augmentation
(`26fca15`) on the same real BraTS cache using JAX CPU. All nine regression
tests passed.

| Stream | Read perturbation | Unkeyed mismatches | Patch-keyed mismatches |
| --- | --- | ---: | ---: |
| Crop only | Two extra reads before iteration | 0/4 | 0/4 |
| Crop only | Three reader threads instead of one | 0/4 | 0/4 |
| Fully augmented | Two extra reads before iteration | 4/4 | 0/4 |
| Fully augmented | Three reader threads instead of one | 4/4 | 0/4 |

All images and deep-supervision targets matched byte-for-byte in the tested
patch-keyed comparisons. This verifies read-order-independent inputs under
these conditions, not bitwise GPU training or the cause of v48's mismatch.

#### Synchronized Spatial Scale

The nnU-Net trainer now uses one uniform output-to-input scale across the
participating axes, matching the [upstream spatial sampler](https://github.com/MIC-DKFZ/batchgeneratorsv2/blob/master/batchgeneratorsv2/transforms/spatial/spatial.py#L150-L178).
Coordinate-grid regressions check zoom-in and zoom-out for 2D, 3D, and
dummy-2D patches, including a non-leading coarse axis. Independent rotation
and scale selection still produces at most one warp per input. MedicAI keeps
its existing nearest-neighbor label interpolation. The local synthetic
loader probe still matches all crop-only and augmented image and target
hashes after extra reads or a change in reader threads.

[Kaggle v51](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/51)
verified synchronized scaling at `a2fe02e`. All 26 coordinate, affine, and
sampling regression tests passed. On real BraTS, all four crop-only and
fully augmented batches matched after extra reads and after switching
from one reader thread to three.

#### Categorical Label Warping

nnU-Net's training affine now votes over interpolated memberships for
binary/multiclass labels and categorical cascade priors. Coordinate fixtures
cover a closest voxel that loses the weighted vote, constant ignore padding,
and a nearest-neighbor tie in both 2D and 3D. These compare label values, not
segmentation quality. Normalization masks still use nearest-neighbor warping.

[Kaggle v52](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/52)
verified categorical warping at `742cc28`. All 18 affine, label-warp, and
sampling tests passed. Using three real BraTS cases with temporary binary
tumor masks, the JAX CPU probe found zero mismatches in all four crop-only
and all four augmented batches after two extra reads or a switch from one
reader thread to three. This verifies the binary loader path; it does not
measure training throughput or establish overlapping-region parity.

#### Overlapping Region Targets

Region-based patches now use the same categorical warp before expanding
memberships. [Kaggle v53](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/53)
verified `97d94a3`: all 111 tests passed with no skips, covering 2D and 3D
boundaries, ignore IDs, padding, cache reuse, and cascade alignment.

On three real BraTS cases, all four crop-only and all four augmented JAX CPU
batches matched after two extra reads or a switch from one to three reader
threads. With the same cache, a mixed-precision JAX T4 fit at batch size 2
and patch size `128 x 128 x 128` made four optimizer updates and produced
finite training and validation losses. Fit took 254 s, with a 1.06 s median
warm batch interval and a 5.0 GiB peak reported by the JAX GPU allocator.
Reloaded predictions matched exactly for the checked patch. The held-out
segmentation and all three probability channels matched the original NIfTI
shape and affine. This verifies the workflow, not segmentation quality or
bitwise reproducibility across separate GPU training runs.

#### Synthetic Padding Cleanup

[Kaggle v54](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/54)
verified `8322987`: all 133 tests passed with no skips. The new 2D and 3D
fixtures checked that crop and affine padding becomes background while
preserving source ignore IDs in binary, multiclass, and region-based targets.
Three-case BraTS sampling still matched exactly after extra reads or a reader
thread change. The T4 fit made four optimizer updates with finite losses;
checkpoint reload matched the checked patch exactly, and the segmentation and
three probability channels matched the source NIfTI grid. Fit took 253 s,
with a 1.03 s median warm batch interval and 5.0 GiB peak JAX GPU allocation.

#### Cascade Morphology

[Kaggle v55](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/55)
verified `a6401cf`: all 156 tests passed with no skips. The suite included
23 morphology checks, a `128 x 128 x 128` dilation on the T4, patch replay,
unperturbed validation priors, and synthetic cascade training, evaluation,
and prediction.

The separate real BraTS region-based run was a non-cascade regression check.
It had no sampling replay mismatches, made four optimizer updates, matched
predictions exactly on checkpoint reload for the checked patch, and exported
segmentation and probabilities on the original NIfTI grid. Fit took 254 s,
with a 1.10 s median warm batch interval and 5.0 GiB peak JAX GPU allocation.

Two follow-up runs verified the same implementation at `2112305`:

- [Eager CPU checks](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/1):
  TensorFlow 2.21.0 and PyTorch 2.11.0 each passed 49 tests covering morphology,
  padding, sampling, and a synthetic cascade workflow. The GPU-only test was
  deselected on both backends.
- [JAX T4 stress test](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-gpu-stress/versions/1):
  23 tests passed. All 16 combinations of operation, radius (`1.75` or `8`),
  and patch shape (`128 x 128 x 128` or `64 x 160 x 160`) matched the SciPy
  reference on the first run and on five warm replays. Median warm times
  ranged from 2.3 to 15.2 ms, with a 38 MiB peak JAX GPU allocation. These
  measurements cover the standalone morphology operation, not the loader or fit.

#### Cascade Component Removal

[Kaggle v56](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/56)
verified `411eb97`: 166 tests passed with no skips. The T4 `128 x 128 x 128`
fixture removed the small prior component and retained the component above
the 15% cutoff. The synthetic cascade trained, evaluated, and predicted from
saved models. [Eager v2](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/2)
passed 58 tests per backend on TensorFlow and PyTorch CPU; two GPU-only tests
were deselected on each backend.

The separate non-cascade BraTS regression had zero sampling replay mismatches,
four optimizer updates with finite losses, exact reload on the checked patch,
and source-grid segmentation and probability exports. Fit took 253 s, with a
1.09 s median warm batch interval and 5.0 GiB peak JAX GPU allocation.

#### Ignore-Aware Patch Sampling

[Kaggle v57](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/57)
verified `4b31e8f`: 175 tests passed with no skips. The new fixtures covered
annotated centers in native 2D, native 3D, and 2D slices from 3D volumes, using
both stored indices and existing caches. Foreground priority, empty-pool
fallback, and deterministic annotation subsampling were also checked.

The no-ignore BraTS regression had zero sampling replay mismatches, four
optimizer updates with finite losses, exact checkpoint reload on the checked
patch, and source-grid segmentation and probability exports. Fit took 253 s,
with a 1.02 s median warm batch interval and 5.0 GiB peak JAX GPU allocation.

[Eager v3](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/3)
also passed 67 tests per CPU backend on TensorFlow and PyTorch. The two
GPU-only cascade checks were deselected on each backend.

#### Foreground Location Pools

[Kaggle v58](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/58)
verified `1ebd32d`: 179 tests passed with no skips. The four new checks
covered deterministic subsampling with 1% minimum coverage, overlapping
regions, and metadata-only upgrades for both categorical and region caches.

The BraTS regression had zero sampling replay mismatches after extra reads
or a reader-thread change. The T4 fit made four optimizer updates with finite
losses. Checkpoint reload matched exactly on the checked patch, and the
segmentation and probability maps matched the source NIfTI grid. Fit took
257 s, with a 1.06 s median warm batch interval and 5.0 GiB peak JAX GPU
allocation.

[Eager v4](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/4)
also passed 71 tests on each of TensorFlow and PyTorch CPU, including the
foreground sampling and metadata-only refresh checks. Two GPU-only cascade
tests were deselected per backend.

#### Deep-Supervision Target Sampling

[Kaggle v59](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/59)
verified `0340106`: all 190 tests passed without skips. The regression suite
covered nearest-exact target values, ignore IDs, aligned region and validity
channels, and auxiliary target shapes matching the anisotropic model outputs.

The BraTS replay had zero mismatches after extra reads or a reader-thread
change. The T4 fit made four optimizer updates with finite losses. Checkpoint
reload matched exactly on the checked patch, and segmentation and probability
exports matched the source NIfTI grid. Fit took 260 s, with a 1.08 s median
warm batch interval and 5.0 GiB peak JAX GPU allocation.

[Eager v5](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/5)
passed 82 tests per CPU backend on TensorFlow and PyTorch, including auxiliary
target values and model output contracts. The two GPU-only cascade tests were
deselected on each backend.

#### Deep-Supervision Loss Weights

[Kaggle v60](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/60)
verified `43bd43f`: all 208 tests passed with no skips. The checks covered
default weights, explicit overrides, and interrupted-run recovery for both
the default and custom trainer. The BraTS run metadata recorded weights of
`8/15`, `4/15`, `2/15`, `1/15`, and `0` from the full-resolution head to the
coarsest auxiliary head.

BraTS sampling replay had zero mismatches. The T4 fit made four optimizer
updates with finite losses, reloaded the checked patch exactly, and exported
segmentation and probabilities on the original NIfTI grid. Fit took 268 s,
with a 1.13 s median warm batch interval and 5.0 GiB peak JAX GPU allocation.

[Eager v6](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/6)
passed 90 tests per CPU backend on TensorFlow and PyTorch, including default
loss weights, explicit overrides, and resume metadata. Two GPU-only cascade
tests were deselected per backend.

#### Batch Dice And Cross-Entropy

[Kaggle v61](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/61)
verified `3de02ec`: all 228 tests passed with no skips, including 20 tests for
the default objectives. These covered configuration-specific Dice aggregation,
valid-voxel CE/BCE, fully ignored targets, and float32 accumulation from
float16 tensors. The standalone 3D BraTS fit recorded `batch_dice=False`.

BraTS sampling replay had zero mismatches. The T4 fit made four optimizer
updates with finite losses, checkpoint reload matched exactly on the checked
patch, and segmentation and probability exports matched the source NIfTI grid.
Fit took 264 s, with a 1.15 s median warm batch interval and 5.0 GiB peak JAX
GPU allocation.

[Eager v7](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/7)
passed 110 tests per CPU backend on TensorFlow and PyTorch, including Dice
aggregation, masked cross-entropy, and mixed-precision accumulation. Two
GPU-only cascade tests were deselected per backend.

#### SGD Update And Resume

[Kaggle v62](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/62)
verified `d11a781`: all 244 tests passed with no skips. Coverage included
coupled weight decay, momentum across learning-rate changes, explicit compile
overrides, and optimizer and schedule restoration after interruption.

The three-case BraTS smoke run used the new SGD under JAX mixed precision on a
T4. Sampling replay had zero mismatches; the fit completed four optimizer
updates with finite losses, and checkpoint reload matched exactly on the
checked patch. Segmentation and probabilities exported on the source NIfTI
grid. Fit took 255 s, with a 1.10 s median warm batch interval and 4.85 GiB
peak JAX GPU allocation.

[Eager v8](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/8)
passed 136 tests per CPU backend on TensorFlow and PyTorch, including SGD and
resume checks. Two GPU-only cascade tests were deselected per backend.

#### Validation Dice And Best Checkpoint

[Kaggle v63](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/63)
verified `c545a12`: all 257 tests passed with no skips. Coverage included
foreground Dice pooled over hard patch predictions, ignored voxels, absent
classes, overlapping regions, and restoring the best score and its moving
average after an interruption.

The one-epoch BraTS smoke run saved a `best` checkpoint with a patch Dice and
initial moving average of `0.09951`. This is not a full-volume quality score.
The T4 fit made four mixed-precision optimizer updates with finite losses;
sampling replay had no mismatches, the final checkpoint reloaded exactly on
the checked patch, and exports matched the source NIfTI grid. Fit took 257 s,
with a 1.09 s median warm batch interval and 4.85 GiB peak JAX GPU allocation.

[Eager v9](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/9)
passed 155 tests per CPU backend on TensorFlow and PyTorch, including the
interrupted-run checks. Two GPU-only cascade tests were deselected per backend.

#### Full-Volume Evaluation And Array Selection

[Kaggle v64](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/64)
verified `9be206d`: all 285 tests passed with no skips. The suite included
single-configuration selection, native 2D cleanup, and 3D NumPy/TIFF
ensembling and cleanup with source-geometry checks.

On the held-out `BraTS20_Training_001` case, a separate NumPy calculation
matched `evaluate()`'s per-region Dice and IoU from the exported NIfTI mask
and original reference. Macro Dice was `0.05751` and macro IoU was `0.03027`.
These are metric checks after four optimizer updates, not model-quality
benchmarks. The mixed-precision T4 fit took 264 s and peaked at 4.85 GiB of
JAX GPU allocation.

[Eager v10](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/10)
passed 183 tests each on TensorFlow and PyTorch, including all 28 evaluation,
selection, and cleanup checks. Two GPU-only tests were deselected per backend.

#### Stage-Aware Patch And Batch Planning

[Kaggle v65](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/65)
verified `9cf0881`: all 302 tests passed with no skips, including 17 planner
tests. The BraTS plan used a `160 x 128` patch at batch 23 for slice-wise 2D
and a `128 x 128 x 128` patch at batch 2 for full-resolution 3D.

Reducing the synthetic planning target from 8 to 0.5 GiB changed the 2D
patch from `384 x 384` to `320 x 320` and the anisotropic 3D patch from
`48 x 192 x 192` to `20 x 80 x 64`. Both fit two samples under the activation
proxy; those targets are not measured GPU memory. The real BraTS 3D fit ran
four mixed-precision updates in 251 s, with 4.85 GiB peak JAX GPU allocation.
Sampling and final-checkpoint reload checks passed, and an independent
full-volume calculation matched the reported per-region Dice and IoU.

[Eager v11](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/11)
passed 200 tests each on TensorFlow and PyTorch, with two GPU-only tests
deselected per backend.

#### Coverage-Based Cascade Planning

[Kaggle v66](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/66)
verified `b633f21`: all 307 tests passed with no skips, including the
synthetic workflow from automatic cascade planning through training and
prediction. The large isotropic and anisotropic fixtures reached about
25.4% low-resolution patch coverage with 2.03x and 2.29x estimated median
volume reductions, respectively. The anisotropic plan kept the thick-axis
spacing at 4 mm. The marginal fixture did not qualify, and the single-slice
fixture received only the 2D plan.

The three-case BraTS plan did not select a cascade. Its full-resolution
`128 x 128 x 128`, batch-2 fit completed four mixed-precision updates in
264 s, with exact checkpoint reload on the checked patch.

[Eager v12](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/12)
passed 205 tests each on TensorFlow and PyTorch, including the synthetic
cascade workflow. Two GPU-only tests were deselected per backend.

#### Residual Encoder Presets

[Kaggle v67](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/67)
verified `6f00e85`: all 312 T4 tests passed with no skips, including a
reduced-width ResEncM train-and-reload test and 2D/3D model serialization.
For a synthetic `256 x 256 x 256` volume, M planned a `128 x 128 x 128`
patch and L planned `192 x 192 x 192`, both at batch 2. Those full-size
residual configurations were planned, not trained on the T4.

[Eager v13](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/13)
passed all 210 PyTorch tests. TensorFlow passed 207 tests and failed three
residual checks because the autogenerated block names began with underscores,
which TensorFlow rejects as root scope names. Both CPU runs deselected two
GPU-only tests.

[Kaggle v68](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/68)
verified `70754a6`: 314 tests passed with no skips. The XL planner chose a
`256 x 224 x 224` batch-2 patch for the synthetic `256 x 256 x 256` volume,
larger than L's `192 x 192 x 192`. On the three BraTS cases, L and XL both
chose `128 x 160 x 128` at batch 4. These are plan outputs, not full-size
memory measurements; the model tests use reduced widths.
[Eager v14](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/14)
passed 212 tests each on TensorFlow and PyTorch, including the previously
failing TensorFlow residual checks and the XL training/reload smoke test.
Both CPU suites deselected two GPU-only tests.

#### Matched Default And Cubic/Intensity Recipes

[Kaggle v69](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/69)
passed all 321 pytest checks. The two BraTS fits both completed four updates
at 1.25 mm target spacing with the same folds, patch geometry, compile
settings, and initial weights. Both reloaded exactly on the checked patch
and exported on the source grid. Linear/spatial took 244 s with 5.14 GiB peak
JAX allocation; cubic/intensity took 248 s with 4.85 GiB. These single smoke
measurements do not establish relative memory requirements or model quality.

The notebook failed *after* both fits because its already-imported NumPy
was inconsistent with the installed package during the cache comparison.
The paired cache assertion and independent evaluation did not complete.
[Eager v15](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/15)
passed 219 tests each on TensorFlow and PyTorch, with two GPU-only checks
deselected per backend.

[Kaggle v70](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/70)
verified `48df2dd`: 326 tests passed with no skips. The fresh-process check
confirmed identical cached labels and normalization masks, but different
resampled images, for all three cases. Both fits completed four updates and
reloaded exactly on the checked patch. An independent calculation matched
full-volume Dice and IoU for all three regions in each arm on the same holdout.
Macro Dice was `0.05702` (linear/spatial) and `0.05715` (cubic/intensity).
Fit time was 261 s and 264 s, with peak JAX allocation of 5.14 GiB and
4.85 GiB, respectively. These short runs validate the workflow, not quality
or memory parity, and do not justify changing defaults.
[Eager v16](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/16)
passed 224 tests each on TensorFlow and PyTorch, with two GPU-only checks
deselected per backend.

#### Logit-Space Inference

[Kaggle v71](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/71)
verified `79adb3d`: 358 checks passed without skips on JAX/T4. The one-fold
BraTS smoke test trained, reloaded, and exported finite source-space
probabilities from merged logits. The restored shape and affine matched the
reference, and independent Dice and IoU matched the evaluation report for all
three regions. This verifies the workflow, not the quality of the short fit.
[Eager v17](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/17)
passed 256 checks each on TensorFlow and PyTorch without test skips (two
GPU-only checks were deselected per backend).

#### Upstream Sliding-Window Placement And Blending

[Kaggle v72](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/72)
verified `341b881`: all 361 tests passed on JAX/T4. With the new tile policy
and mirroring enabled on all three spatial axes, `predict()` and `evaluate()`
produced identical source-space masks and probabilities that agreed at
`atol=1e-6` on the same held-out BraTS case. The restored source shape and
affine matched the reference, and independent Dice and IoU matched the report
for all three regions. This is an inference smoke check, not quality parity.
[Eager v18](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/18)
passed 259 tests each on TensorFlow and PyTorch, with two GPU-only checks
deselected per backend.

#### Epoch-Boundary Recovery

[Kaggle v73](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/73)
verified `8925ce9` on JAX/T4: 367 tests passed without skips.
[Eager v19](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/19)
passed 274 tests each on TensorFlow and PyTorch, with two GPU-only checks
deselected per backend. All three backends passed the synthetic two-epoch
training comparison: resumed weights, optimizer state, and validation loss
matched uninterrupted training within test tolerances, and the CSV retained
one row per epoch. Separate tests verified that resumed spatial and intensity
augmentation reproduced the remaining batches without sampling earlier epochs.
This is not a guarantee of bitwise GPU replay or recovery of custom callbacks.

#### Cached Data Identity On Resume

[Kaggle v74](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/74)
verified `377aca0`: all 369 tests passed on JAX/T4.
[Eager v20](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/20)
passed 276 tests each on TensorFlow and PyTorch (two GPU-only checks were
deselected per backend). The recovery tests rejected changes to the manifest,
cached training and validation archives, and sampling metadata without
overwriting the run signature. Unchanged caches still resumed with the raw
files offline and matched an uninterrupted fit within test tolerances.

#### Held-Out Source Identity

[Kaggle v75](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/75)
verified `a35b4a5`: all 373 tests passed on JAX/T4. The trained BraTS fold
verified its four source modalities and label before scoring, and mirrored
`predict()` and `evaluate()` still exported matching outputs.
[Eager v21](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/21)
passed 280 tests each on TensorFlow and PyTorch (two GPU-only checks were
deselected per backend). The regressions cover changed images, labels and
geometry, and reject configuration comparisons with different recorded images.

#### Paired Upstream And MedicAI BraTS Pilot

`benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats` runs upstream nnU-Net v2.8.1 and MedicAI
in separate processes on the same single GPU, then scores both against the
original NIfTI masks with one scorer. The default pilot uses BraTS20 training
cases 001-012 with cases 001, 005, and 009 held out. It matches fold, batch
size (2), planned training steps (2 epochs x 32), patch-validation steps
(4 per epoch), and no test-time mirroring. The shared seed does not imply
identical model initialization or augmentation randomness.

Each arm keeps its native planned patch size and spacing, and reports those
alongside observed optimizer updates. Upstream uses its stock preprocessing
and augmentation with eager PyTorch; MedicAI uses cubic-spline preprocessing,
intensity augmentation, and JAX JIT. Both use mixed-float16 training. Reported
memory is total device usage sampled by NVML during fit (including backend
reservations), not an allocator counter or an isolated tensor requirement.
Output includes fit wall time and per-case source-space Dice and IoU by
region. A two-epoch, single-fold pilot is not a quality or memory parity study.

Run `upstream`, `medicai`, then `compare` as separate invocations of
`python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats`, using the same `--dataset-root`
and fresh `--work-dir` each time. Select one CUDA device; the MedicAI arm
requires `KERAS_BACKEND=jax` and `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

[Kaggle v76](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/76)
verified `9bdf66b` on one Tesla T4. All four protocol tests passed, and both
arms completed 64 optimizer updates. Both planned 1 mm isotropic spacing;
the upstream patch was 128 x 160 x 112 and MedicAI's was 128 x 128 x 128.

| Metric | Upstream PyTorch | MedicAI JAX |
| --- | ---: | ---: |
| Foreground mean Dice | 0.381 | 0.251 |
| Whole tumor Dice | 0.605 | 0.600 |
| Tumor core Dice | 0.538 | 0.108 |
| Enhancing tumor Dice | 0.000 | 0.045 |
| Foreground mean IoU | 0.276 | 0.172 |
| Fit wall time | 68.6 s | 406.9 s |
| Peak sampled device memory | 7.60 GiB | 9.58 GiB |

The first and second logged epochs took 31.6/27.9 s upstream and 284/37 s
in MedicAI. The large cold-start difference warrants a separate phase-timing
comparison; these logs do not isolate compilation from other startup work.
With different native plans, recipes, and execution modes on one short fold,
the measured gaps do not establish which component explains them or how they
will change with longer training.

For a tighter comparison, pass `--patch-size 128 128 128` to both arms and
`compare`. The benchmark checks that the patch is compatible with each
network's planned strides and rejects mismatched effective patches or
spacings. Model topology and preprocessing/augmentation recipes are still
selected independently; this is a matched-geometry workflow comparison.

`fit_phases` reports wall time before epoch zero, model and data setup,
training and patch-validation batch intervals, validation epochs, and model
checkpoint saves. Phase timings overlap and should not be summed. In
particular, the first batch interval can include input preparation, tracing,
compilation, and execution. No GPU synchronization is added per batch.

[Kaggle v77](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/77)
verified `d1516e5` on one T4. All seven notebook tests passed, and both arms
completed 64 updates using 128 x 128 x 128 patches at 1 mm isotropic spacing.

| Metric | Upstream PyTorch | MedicAI JAX |
| --- | ---: | ---: |
| Before first epoch | 5.44 s | 85.88 s |
| First training batch interval | 5.93 s | 241.27 s |
| Median remaining training batch interval | 0.73 s | 1.11 s |
| Checkpoint saves, total | 0.82 s | 0.99 s |
| Fit wall time | 63.50 s | 405.42 s |
| Peak sampled device memory | 7.02 GiB | 9.58 GiB |
| Foreground mean Dice | 0.352 | 0.252 |
| Whole tumor Dice | 0.567 | 0.601 |
| Tumor core Dice | 0.490 | 0.111 |
| Enhancing tumor Dice | 0.000 | 0.046 |

Startup and the first training batch accounted for about 316 s of the 342 s
fit-time difference. This localizes the gap to those phases without attributing
it to compilation alone. Matching patch geometry did not remove the tumor-core
Dice gap in this short fold. Model topology, data recipes, and execution modes
still differ, so this does not establish a cause or predict convergence.

#### Architecture And First-Step Diagnosis

Both v77 networks are six-stage plain 3D U-Nets with encoder widths
32/64/128/256/320/320, two convolution blocks per encoder and decoder stage,
transpose-convolution upsampling, concatenated skips, and five supervision
heads. They are not layer-identical. The upstream bottleneck stride is
`(2, 2, 1)` while MedicAI uses `(2, 2, 2)` for this plan. Upstream uses
biased normalized convolutions and learnable instance-normalization affine
parameters; MedicAI's plain blocks omit both. The larger deepest upsampling
kernel adds 409,600 weights to MedicAI; upstream's bias and
affine weights offset 11,520. This accounts for the difference between
31,187,471 and 30,789,391 parameters. Layout and padding conventions also
differ. The benchmark now records this breakdown for the actual plans.

`--diagnose-jax-steps 4` records blocking reads from the real Keras iterator,
dispatch time excluding those reads, and the final device wait. It enables
JAX compilation logs for the first probed step and times the output-contract
forward probes separately during setup. A blocking input read can include
prefetch or transfer submission; the rest of the step includes pending
transfers, tracing/compilation, and model, optimizer, and metric work. The
probed calls synchronize, so these runs are not baseline throughput results.

The v77 Dice comparison uses the same full-volume masks and macro averaging,
not training patch Dice. It is a valid comparison of the two short workflows,
not a controlled test of architecture alone. Compare a shared topology and
matched batches/objectives before attributing a score change to one component;
use longer runs and multiple folds to test whether the score gap persists.

[Kaggle v78](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/78)
verified `f52bb9e`: all 12 notebook tests passed, both parameter breakdowns
matched the built models, and both arms completed 64 updates at matched
128-cubed patches and 1 mm spacing. The diagnostic measured:

| MedicAI startup and step measurement | Time |
| --- | ---: |
| Before first epoch | 93.40 s |
| Four output-contract forward probes (included in startup) | 50.52 s |
| First JAX training step | 245.78 s |
| Blocking input wait in that step | 14.87 s |
| XLA compilation logged for `jit(train_step)` | 224.27 s |
| Next three synchronized training steps | 1.10-1.11 s each |
| Blocking input wait on those three steps | 9-19 ms each |

Compilation dominated the first step on this run, but input readiness was
also visible on the first batch. These timings measure blocking wait, not
total background dataloader work. The matched diagnostic still showed a
tumor-core Dice gap (0.508 upstream vs. 0.108 MedicAI), without isolating its
cause. The targeted performance follow-up is to test the full-size output
probes and first-step compilation independently, without changing the
training recipe or using this run's timings as a throughput baseline.

#### Symbolic Built-In Output Validation

[Kaggle v79](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/79)
verified `23e1aae`: all 23 tests passed on JAX/T4. Both arms still matched
patch geometry and completed 64 updates. The built-in U-Net's four symbolic
output checks took 14.74 s versus 50.52 s for concrete checks in v78. Time
before the first epoch fell from 93.40 s to 49.87 s, and fit wall time fell
from 420.77 s to 381.98 s on these runs. First-step XLA compilation remained
about the same (224.27 s in v78 vs. 227.18 s in v79); the symbolic path does
not optimize that compilation. MedicAI foreground Dice was 0.251 in both
runs to three decimal places.
[Eager v22](https://www.kaggle.com/code/ipythonx/medicai-nnunet-cascade-eager-checks/versions/22)
passed 284 tests each on TensorFlow and PyTorch, with two GPU-only tests
deselected per backend.

#### Cold Compile and Cache Reuse

On one visible GPU with the paired benchmark dependencies installed, run:

```bash
python -m benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_compile_comparison \
  --dataset-root /data/brats2020 --work-dir /scratch/brats-compile \
  --output-dir /scratch/brats-compile-results
```

This runs the MedicAI arm in three fresh JAX processes on the same fold:
an empty private compilation cache, a second process reusing it, and a
cold run with GPU autotuning and caching disabled. The work directory must
not already exist. The report checks geometry, architecture, seed, initial
weights, and scheduled batch counts. It counts reuse only when the same
training-step key misses in the first process and hits in the second.
Per-arm logs, synchronized warm steps, optimizer update counts, and
source-space holdout scores help identify performance or numerical tradeoffs.

The [JAX persistent cache](https://docs.jax.dev/en/latest/persistent_compilation_cache.html)
can avoid recompiling a matching executable, but cannot speed up its first
cold compile. This benchmark does not test sharing across distinct folds or
plans. The [OpenXLA autotuning](https://openxla.org/xla/determinism) arm is
diagnostic only; disabling autotuning may affect runtime or numerics.
Neither setting changes MedicAI defaults.

[Kaggle v80](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/80)
verified `956a9f8` on one T4: 29 tests passed, and all three arms matched
their initial weights and geometry, completed 64 optimizer updates, and
verified their source-space holdout predictions.

| Measurement | Cold | Warm cache | Cold, no autotuning |
| --- | ---: | ---: | ---: |
| XLA training-step compile or load | 214.48 s | 0.34 s | 20.71 s |
| First synchronized step | 237.10 s | 22.22 s | 43.43 s |
| Median train batch interval after first | 1.10 s | 1.15 s | 1.37 s |
| Fit wall time | 370.10 s | 277.51 s | 290.41 s |
| Source-space foreground Dice | 0.25149 | 0.25152 | 0.25125 |

The warm process hit the exact training executable key that missed in the
cold process. It still blocked for input for 12.86 s on step one and 11.61 s
on step two. Total fit time improved by 92.59 s, so the compile savings did
not fully translate into wall-clock savings. Disabling autotuning shortened
the cold compile but increased the median later batch interval by about 25%.
These short, same-fold runs do not justify changing defaults or drawing
quality-parity conclusions. Before integrating caching, verify reuse across
distinct folds and measure the remaining stalls during the cached fit.

#### Cross-Fold Cache Check

Add `--cross-fold` to the command above, with a new work directory. This
seeds the cache with fold 0, runs fold 1 against that cache in a fresh
process, then runs fold 1 again with its own empty cache. The fold 1 runs
are directly comparable; their holdouts and initial weights must match.
Fold 0 must have disjoint holdouts and match the graph and training budget.
Autotuning stays enabled in all arms.

`jax_cross_fold_comparison.json` records training and validation executable
keys, source-space scores, and synchronized traces for all 64 training and
8 validation batches per arm. The per-epoch summary lists the slowest
batches, blocking input wait, and the portion of callback intervals outside
the timed step, which can include adapter and callback work. Full tracing
adds synchronization, so use it to locate stalls, not as a throughput result
directly comparable to v80.

[Kaggle v81](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/81)
verified `0e23f14` on one T4. All 32 tests passed, all three fits completed
64 updates, and both fold 1 fits matched their controls. The cached fold 1
process hit the exact training and validation keys written by fold 0. The
isolated cold fold 1 process missed both of those keys.

| Fold 1 measurement | Empty cache | Fold 0 cache |
| --- | ---: | ---: |
| XLA training step compile or load | 213.64 s | 0.23 s |
| XLA validation step compile or load | 2.11 s | 0.07 s |
| First training step | 236.57 s | 18.36 s |
| Total blocking training input wait | 16.97 s | 126.48 s |
| Fit wall time | 366.88 s | 263.07 s |
| Source-space foreground Dice | 0.56199 | 0.56162 |

The cache saved 103.81 s of fit time. The cached run had 11 training batches
that waited more than 5 s for input, including four in the second epoch.
Less than 1 s of its summed training batch intervals fell outside the timed
step. Cold compilation may give prefetch more time to prepare batches, but
this trace does not identify the cause of the stalls. Profile case reads,
patch preparation and augmentation, and host-to-device staging separately
before changing prefetch settings or enabling a cache by default.

#### Cached-Fit Loader Stages

Use `--loader-stages` instead of `--cross-fold` with a fresh work directory.
Fold 0 seeds the cache; two fresh processes train the same fold 1 split.
One preserves Keras's normal asynchronous staging. The other explicitly
waits for staging to finish before handing the data to Keras. This last
arm estimates readiness wait; it changes overlap and is not a throughput
baseline. Both must hit the same training executable and stage the same
ordered sampler keys.

`jax_loader_stage_comparison.json` connects the array Grain produces to
the adapter read that receives it. It reports time spent loading cases,
cropping and padding, dispatching augmentation, materializing and cleaning
up augmented patches, and building batches and supervision targets. The
consumer trace separates adapter wait from device staging calls and
lists batches blocked for at least five seconds. A Keras step can be
waiting for an upcoming prefetched batch, not the one it will use.
Producer durations can overlap across reader threads or with model work;
they cannot be added to consumer wait to explain total fit time.

[Kaggle v82](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/82)
verified `fbbcfe7` on one T4. All 35 tests passed. The two cached fits
staged the same ordered sampler keys, hit the same executable, completed
64 updates each, and produced nearly identical source-space foreground
Dice (0.56196 and 0.56195).

| Fold 1 training measurement | Normal staging | Explicit device readiness |
| --- | ---: | ---: |
| Fit wall time | 262.91 s | 261.78 s |
| Total input wait | 126.91 s | 130.59 s |
| Blocking Grain adapter reads | 125.73 s | 126.27 s |
| Device staging submission | 0.79 s | 0.71 s |
| Explicit device readiness wait | Not measured | 2.81 s |
| Steps waiting at least 5 s for input | 10 | 10 |

The slow step positions matched across both arms. For the 11 producer
batches read during those 10 slow steps in the normal arm, 183.75 of
223.45 summed producer seconds fell after the augmentation call
returned, compared with 12.97 s for case loading and 5.35 s for cropping
and padding. These are overlapping producer times, not fit wall time.
The post-augmentation timer includes pending JAX work, NumPy conversion,
and label cleanup. The next probe should time explicit augmentation
readiness and NumPy conversion separately from region and padding
cleanup before changing the augmentation recipe or prefetch settings.

#### Augmentation Readiness

Use `--augmentation-readiness` with a fresh work directory. Fold 0 seeds
the cache. Three fold 1 processes then use the same sampler keys: normal
asynchronous augmentation, a readiness wait only at augmentation exit,
and a wait at the output of each spatial and intensity-plus-mirroring
chain as well as at augmentation exit. GPU batch staging stays
asynchronous in all three. In the normal arm NumPy conversion can wait
for queued JAX work; in the exit-wait arm it measures conversion after
the outputs are ready.

`jax_augmentation_readiness_comparison.json` records conversion and label
cleanup separately and compares producer costs for the same sampler keys
that stalled the asynchronous arm, even if a diagnostic run stalls at
different positions. A chain's call time can include tracing and any
blocking that happens before its output is returned. The explicit
readiness arms change scheduling and are attribution probes, not
throughput baselines.

[Kaggle v83](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/83)
verified `8c796be` on one T4. All 39 tests passed. The three cached fold 1
fits used the same ordered sampler keys and training executable, completed
64 updates each, and had source-space foreground Dice between 0.56245
and 0.56248. Training input wait remained 127-131 s across the three arms.

The table sums producer times for the same 13 batches read during the
normal arm's 12 slow steps. Reader work overlaps; these are not fit wall
times.

| Producer timing | Normal async | Wait at exit | Wait at chains and exit |
| --- | ---: | ---: | ---: |
| NumPy conversion | 203.36 s | 0.006 s | 0.009 s |
| Padding cleanup and region encoding | 1.74 s | 1.27 s | 1.32 s |
| Readiness at augmentation exit | Not measured | 197.38 s | 3.98 s |
| Spatial chain readiness | Not measured | Not measured | 174.54 s |
| Intensity and mirroring chain readiness | Not measured | Not measured | 16.21 s |

The apparent conversion cost was chiefly pending CPU JAX augmentation.
With chain-level waits, the spatial chain accounted for most of that
time. This does not distinguish image interpolation from categorical
label warping. Profile both on matched patches and affine parameters
before optimizing either or changing prefetch defaults.

#### Spatial Warp Kernels

```bash
KERAS_BACKEND=jax JAX_PLATFORMS=cpu python -m benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_spatial_warp \
  --dataset-root /data/brats2020 --work-dir /scratch/brats-warp \
  --report /scratch/brats-warp.json
```

This extracts real, enlarged fold 1 crops using the paired BraTS planner
and sampler. For each crop, the benchmark forces the existing combined
rotation-plus-scale branch and supplies one sampled output-to-input
matrix to every kernel. It times image trilinear interpolation,
categorical membership voting, any normalization mask, and the joint
warp with one and four concurrent callers. An extra nearest-label
control measures cost and voxel disagreements; it is not a proposed
replacement. Isolated production outputs are checked against the joint
warp on every crop.

Timings exclude crop preparation and model execution. The concurrent
calls reuse ready inputs to isolate CPU contention, not to reproduce
the loader queue. This benchmarks applied-affine kernels, not average
cost across the augmentation skip/rotation/scale distribution.

[Kaggle v84](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/84)
verified `f2d9e21`: 67 tests passed with no skips, and isolated kernels
matched the joint warp on all three real BraTS crops. No normalization
mask was configured for these crops. The table reports the median of
the three per-crop warm medians on JAX CPU.

| Kernel | One call | Four concurrent calls (group wall time) |
| --- | ---: | ---: |
| Image trilinear | 0.67 s | 2.38 s |
| Categorical voting | 3.95 s | 14.72 s |
| Nearest-label control | 0.30 s | 1.09 s |
| Joint warp | 4.49 s | 16.88 s |

Categorical voting was about six times as expensive as image
interpolation. Four callers improved joint throughput only from about
0.22 to 0.24 warps/s. The faster nearest control disagreed on 3,048,
3,353, and 1,130 voxels across the three enlarged outputs; this is not
a Dice comparison or an equivalent replacement.

Each warp samples a full `246^3` output grid before retaining its
center `128^3` patch, roughly 7.1 times the retained voxel count. The
next benchmark should keep the full source crop but sample only the
center output coordinates, preserving interpolation, label votes,
padding, and coordinate origin. Compare against warp-then-crop before
considering any change to training.

#### Center-Output Affine Prototype

Add `--center-output` to the spatial warp command with a fresh work
directory. The baseline materializes the full affine output before
dispatching a separate crop. The prototype queries only that crop's
output coordinates, in the original full-grid index space, against
the full enlarged source. Both arms use the same affine matrix,
interpolation and padding. The categorical path reuses the existing
membership vote and tie-break rules.

Reports compare image, categorical and joint kernels with one and four
callers. Each crop requires exact agreement for categorical labels
and any normalization mask, and floating-point agreement for images.
This probe is limited to the full 3D affine path; it does not integrate
with the augmentation pipeline or change training defaults.

[Kaggle v85](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/85)
verified `a2c2ba4`: all 69 tests passed, and all three real BraTS crops
matched warp-then-crop exactly for labels. The maximum absolute image
difference was `9.54e-7`. These BraTS crops did not use a normalization
mask; the synthetic regression covered mask parity.

| Median warm JAX CPU time | Warp then crop | Center output |
| --- | ---: | ---: |
| Image, one caller | 0.66 s | 0.096 s |
| Categorical voting, one caller | 3.93 s | 0.51 s |
| Joint warp, one caller | 4.41 s | 0.54 s |
| Joint warp, four-call group | 16.97 s | 2.13 s |

The joint kernel was about 8x faster at both caller counts. This does
not measure fit speedup: the prototype bypasses the production random
choice and loader queue. Next, compare the integrated output window
against the existing loader on a matched cached fit, including the
same sampled inputs, categorical targets, and held-out evaluation,
before changing defaults.

#### Center-Output Matched Fit

Use `--center-output-fit` with the JAX compile comparison command and
a fresh work directory. Fold 0 seeds the cache; two fresh fold 1
processes run warp-then-crop and center-output with identical split,
initial parameters, schedule and augmentation draws. The center-output
arm changes only the full-3D spatial pass. Intensity transforms,
mirroring, target encoding, and GPU staging are unchanged. The
comparison fails if the production arm does not select center output.

The comparison records exact training executable reuse, ordered sampler
keys, fit wall time, input waits, and source-space holdout scores.
An untimed CPU pass compares all image voxels within floating-point
tolerance and all deep-supervision target voxels exactly on eight seeded
training batches. This validation does not change trainer defaults or
establish parity on other datasets or rank configurations.

[Kaggle v86](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/86)
verified `62c3590` on one T4: all 38 tests passed. Both cached fold 1
fits reused the same training executable, had identical ordered
sampler keys, and completed 64 optimizer updates. The untimed audit
matched all five target heads exactly on all eight sampled batches.
Maximum absolute image error was `1.55e-5`, within the audit tolerance.

| Cached fold 1 | Warp then crop | Center output |
| --- | ---: | ---: |
| Fit wall time | 270.10 s | 125.44 s |
| Blocking training input wait | 134.12 s | 4.99 s |
| Steps waiting at least 5 s for input | 12 | 0 |
| Median training batch interval after the first | 1.16 s | 1.12 s |
| Source-space foreground Dice | 0.56162 | 0.56160 |

The center-output arm cut fit wall time by about 54% on this workload.
Most of the gain came from removing input stalls, not making the
compiled model step faster. This supports integrating the full-3D path
for JAX first, with unsupported layouts and other backends retaining
the existing warp path. The benchmark itself does not change defaults.

After integration, the same comparison uses the unmodified JAX loader
for the center-output arm and explicitly disables the optimization only
for the full-grid reference. It verifies the actual path reported by
each fit and repeats the seeded audit against those same production
loader settings.

[Kaggle v87](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/87)
verified `402e42d`: all 45 tests passed. The production center-output
loader reduced matched cached fit time from 264.85 s to 124.48 s and
blocking training input wait from 123.07 s to 5.17 s. Both arms reused the
same executable and completed 64 updates. All five target heads agreed
exactly across eight audited batches (maximum image error `1.55e-5`).
Source-space foreground Dice was 0.56179 versus 0.56165. With the input
stall mostly removed, the next comparison revisits the upstream quality
gap instead of tuning loader threads.

#### Paired BraTS Quality Study

```bash
python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats study \
  --dataset-root /data/brats2020 --work-dir /scratch/brats-study \
  --patch-size 128 128 128 --study-folds 0 1 --epochs 6 --train-steps 32
```

Each implementation trains on the same split and budget per fold and
exports its final checkpoint's predictions with mirroring disabled. The
same scorer compares source-space masks, pooling disjoint held-out
cases rather than averaging fold means. The report includes per-case
Dice differences and reference, predicted, and intersection voxel
counts to distinguish missed foreground from false positives. Actual
optimizer update counts are reported separately from the scheduled
budget. The network topology and data recipes are still independently
chosen; this study tests whether the short-run gap repeats, not what
causes it or whether it persists after convergence.

[Kaggle v88](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/88)
verified `4b8b50f` on one T4: all 25 tests passed. Each fit was
scheduled for 192 updates. Both upstream fits and MedicAI fold 0
completed 192; MedicAI fold 1 completed 191.

| Source-space Dice across six held-out cases | Upstream | MedicAI |
| --- | ---: | ---: |
| Foreground mean | 0.677 | 0.711 |
| Whole tumor | 0.682 | 0.724 |
| Tumor core | 0.668 | 0.710 |
| Enhancing tumor | 0.682 | 0.700 |

The earlier tumor-core deficit did not repeat: MedicAI was higher on
both fold means and on five of six cases. Across the six cases, it had
94,019 versus 111,090 missed core voxels, but 11,157 versus 8,485 false
positive core voxels. These pooled counts describe the tradeoff; the
Dice table averages cases, not voxels.

MedicAI was still slower: the cached fold 1 fit took 277.50 s versus
165.40 s, with median later batch intervals of 1.03 s versus 0.71 s.
Fold 0 was cold (470.84 s versus 163.55 s), including 203.55 s of JAX
compilation. The study supports repeating on more cases, not changing
the loss or claiming superiority from six holdouts.

The expanded replication uses `--cases 24 --study-folds 2 3` with the
same geometry and training budget. It evaluates 12 holdouts disjoint
from v88's six, but remains a BraTS20 study, not external validation.
The JSON reports higher/lower/tied case counts and median paired Dice
differences, plus pooled precision and recall separately from mean
per-case Dice. Undefined Dice and empty denominators remain undefined.

[Kaggle v89](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/89)
verified `3241d34` on one T4: all 25 tests passed, the 12 holdouts
were disjoint from v88, and all four fits completed 192 updates.

| Source-space Dice across 12 new holdouts | Upstream | MedicAI |
| --- | ---: | ---: |
| Foreground mean | 0.709 | 0.733 |
| Whole tumor | 0.753 | 0.786 |
| Tumor core | 0.694 | 0.724 |
| Enhancing tumor | 0.681 | 0.688 |

MedicAI's tumor-core mean was higher on both folds and its per-case
score was higher on 7 of 12 cases. Pooled core recall increased from
0.474 to 0.566, while precision fell from 0.869 to 0.831. This
replicates v88's fewer misses/more false positives tradeoff within
BraTS20; it does not establish general quality parity or identify a
causal recipe difference.

On fold 3, MedicAI reused the training executable but took 292.27 s
versus 177.33 s upstream. Median later batch intervals were 1.10 s
and 0.78 s. The next performance comparison should separate device
step cost from input and startup using already-prepared batches,
without changing the training objective based on these short fits.

#### Paired Device-Resident Steps

`benchmarks.trainer_benchmark.nnunet.training.nnunet_resident_step` runs four stages: `prepare` on JAX CPU,
then `upstream` and `medicai` in separate single-GPU processes, then
`compare`. Pass the same `--dataset-root` and fresh `--work-dir` to all
four. Defaults match the v89 fold 3 plans: 24 cases, 128-cubed patches,
batch size 2. Two prepared BraTS batches are cycled after copying them
to the GPU. The comparison checks image and final-target digests before
reporting timings. Auxiliary targets follow each implementation's
native network scales and can differ in shape.

Both implementations time a synchronized forward-only call and their
native training step, with four untimed warmup calls and 16 timed calls
per phase. The first call is recorded separately and may include
compilation. The timed loop excludes case reads, preprocessing,
augmentation, input transfer, validation and checkpointing. Native
training steps still differ in topology, loss, optimizer, metrics, and
scalar logging; the timings isolate the device-side workload, not the
framework alone. Do not subtract forward-only latency from the full
step to estimate backward cost because the compiled graphs differ.

[Kaggle v90](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/90)
verified `806be37`: all 18 tests passed, and both arms applied all 16
timed updates on matching inputs and geometry.

| Device-resident timing on T4 | Upstream | MedicAI |
| --- | ---: | ---: |
| Median warm forward-only call | 0.220 s | 0.220 s |
| Median warm training step | 0.672 s | 1.077 s |
| First training call (includes cold JAX compilation) | 2.33 s | 185.49 s |

The steady-state gap survives input staging, but forward-only time is
nearly identical. The device-resident result isolates the native
training step as a whole, not its loss, gradients, metrics, or optimizer
individually.

#### Resident Gradient Controls

Add `--decompose-training` to all stages and run an additional
`medicai_no_metrics` process before `compare`. The gradient probes return
parameter gradients without applying updates. One runs the native
deep-supervision loss and loss scaling. The other uses a shared
FP32 mean-square objective on the unactivated full-resolution logits,
with no auxiliary loss or optimizer work. Native network topology
and backend are not matched by this control.

The separate MedicAI ablation omits foreground training metrics but
keeps the default optimizer and loss, including Keras loss tracking.
The comparison checks its starting weights and input digests against
the MedicAI control. These are independently timed workloads, not
additive components of the compiled training step.

[Kaggle v91](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/91)
verified `dd5d137` on one T4: all 19 tests passed, and all three
training arms completed 16 timed optimizer updates.

| Median warm resident time | Upstream | MedicAI | MedicAI without foreground metric |
| --- | ---: | ---: | ---: |
| Forward only | 0.224 s | 0.246 s | 0.247 s |
| Full training step | 0.695 s | 1.176 s | 1.200 s |
| Native-loss gradient, no update | 0.710 s | 1.194 s | Not measured |
| Common-logit gradient, no update | 0.710 s | 1.116 s | Not measured |

Most of the training gap persisted with a common final-logit objective
and no optimizer update. Removing the foreground metric did not speed
up the native MedicAI step in this run. The next control should use
the same MedicAI network and starting weights on JAX and Torch to
separate topology from backend execution, rather than changing the
training objective or metrics.

#### Same-Network Backend Control

Prepare resident BraTS batches with `benchmarks.trainer_benchmark.nnunet.training.nnunet_resident_step
prepare` on JAX CPU. In the same work directory, run
`benchmarks.trainer_benchmark.nnunet.training.nnunet_matched_backend freeze` on CPU, then its `jax` and
`torch` stages in separate GPU processes with the matching
`KERAS_BACKEND`, then `compare`. The defaults use two resident batches,
four warmup calls and 16 timed calls per measurement.

Both arms restore the same Keras weight arrays, use the same
channel-last MedicAI U-Net and FP32 mean-square objective on the final
logits under mixed float16, and do not update parameters. The report
checks model parameter counts, device and input identities, exact
weight digests and aggregate logit/gradient agreement. The numeric
tolerances are guards against a cross-backend mismatch, not evidence of
bitwise equivalence.

This compares the JAX-compiled and Torch-eager Keras paths, including
their operator and layout choices. It does not reproduce native
PyTorch nnU-Net or isolate the cost of the compiler alone.

[Kaggle v92](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/92)
verified `b0146be` on one T4: all 20 tests passed. The starting weights
and resident inputs matched exactly. Relative L2 errors were 0.22% for
logits and 0.38% for gradients, within the diagnostic tolerances.

| Same MedicAI model on T4 | JAX JIT | Keras Torch eager |
| --- | ---: | ---: |
| Warm forward, median | 0.223 s | 0.285 s |
| Warm common-objective gradient, median | 1.112 s | 0.977 s |
| First common-objective gradient call | 154.06 s | 1.05 s |
| Peak sampled device memory | 9.07 GiB | 11.29 GiB |

On the same model, JAX was faster in the warm forward pass but about
14% slower in the warm gradient probe. Its first gradient call includes
compilation. The warm difference is smaller than v91's comparison with
upstream; switching the Keras backend does not account for the full
gap. These runs do not assign the remainder to architecture, layout,
or individual kernels. Profile the 3D convolution, transpose
convolution, and normalization backward paths before changing the model.

#### Matched 3D Operator Profile

Run `python -m benchmarks.trainer_benchmark.nnunet.training.nnunet_operator_profile jax --work-dir <work>`
with `KERAS_BACKEND=jax`, then `torch` with `KERAS_BACKEND=torch` on the
same single GPU, then `compare` in either environment. It does not need
BraTS volumes. The defaults profile representative channel-last
convolution, transpose convolution and non-affine instance normalization
shapes at batch size 2 and mixed float16. Compare checks input, parameter
and cotangent digests and audits outputs and each gradient tensor.
Use `--device cpu --spatial-size 4 --batch-size 1` on each timing arm for
a small float32 smoke test.

The three timings are forward, backward with saved forward state, and
forward plus backward. Both gradient phases compute the vector-Jacobian
product with the same nonconstant output gradient and return input and
parameter gradients. The backward-only probe reuses the saved graph; it
does not include a new forward call. JAX runs compiled and Torch runs
eager, as in v92. Isolated timings do not sum to the full-model runtime:
fusion, tensor layouts, workspace and retained activations can change
when the layers run together.

[Kaggle v93](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/93)
passed all 22 protocol tests but stopped before producing GPU timings.
The JAX stateless call on the bare convolution bypassed Keras autocasting,
returning float32 output for a float16 cotangent. The probe now wraps each
operation in a one-layer model so stateless execution goes through the
operator's normal mixed-precision call. A mixed-float16 CPU regression
checks the output and input-gradient dtypes for all three operations.

[Kaggle v94](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/94)
verified `a06cd00` on one T4: all 23 tests passed with no skips, and the
largest relative L2 error was 0.12% (transpose-convolution bias gradient).
These are warm medians in milliseconds from 16 synchronized calls per phase
after four warmup calls, at batch size 2 and mixed float16.

| Operator | Forward JAX / Torch | Backward JAX / Torch | Forward + backward JAX / Torch |
| --- | ---: | ---: | ---: |
| 3D convolution | 8.86 / 8.16 | 19.74 / 17.08 | 20.14 / 22.25 |
| 3D transpose convolution | 3.12 / 4.76 | 177.95 / 12.72 | 177.58 / 16.51 |
| Instance normalization | 1.45 / 6.21 | 2.66 / 13.60 | 2.55 / 19.15 |

Transpose convolution was the only measured operator slower on JAX in the
combined probe. For the `32^3 x 128` to `64^3 x 64` decoder shape, JAX's
backward-only call was about 14 times as slow as Keras Torch eager, despite
a faster forward call. This is an isolated hot spot, not a breakdown of v92
or a measurement against native upstream nnU-Net. Next, time input, kernel,
and bias gradients separately across decoder resolutions, then check whether
the same hot spot appears in a full-model JAX profile before changing the
architecture.

The standalone [Conv3DTranspose reproducer](repro_conv3d_transpose.py)
uses only Keras, NumPy and the selected runtime. Run it in separate
processes on the same GPU, for example:

```sh
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=jax python benchmarks/repro_conv3d_transpose.py
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=torch python benchmarks/repro_conv3d_transpose.py
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow python benchmarks/repro_conv3d_transpose.py
```

The script times only the warmed, synchronized backward call after recording
the forward state and prints both package versions. `DEVICE=cpu SPATIAL=2`
is a small float32 smoke run. Keras documents that
[`KERAS_BACKEND` must be set before import](https://keras.io/getting_started/#configuring-your-backend).
Use a separate environment with a pinned
[`keras-nightly`](https://pypi.org/project/keras-nightly/) to check if a gap
persists without changing the backend runtime.

For the diagnostic sweep, add `--decoder-sweep` to each timing arm of
`benchmarks.trainer_benchmark.nnunet.training.nnunet_operator_profile`, then run `compare --include-tensorflow`.
It profiles three decoder resolutions and reports cached backward times
for the input, kernel and bias gradients separately, verifying each against
the full VJP. JAX is JIT-compiled; Torch and TensorFlow run eager. Separate
gradient calls need not add up to the all-gradient call. These comparisons
do not by themselves distinguish a Keras issue from a backend kernel or
compiler issue.

[Kaggle v95](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/95)
verified `d48cf86` on one T4. All 25 tests and numerical audits passed.
For the middle decoder shape (`32^3 x 128` to `64^3 x 64`, batch size 2,
mixed float16), the warm backward timings were:

| Probe | JAX stable | Torch stable | JAX nightly | Torch nightly |
| --- | ---: | ---: | ---: | ---: |
| All gradients | 178.15 ms | 12.85 ms | 190.04 ms | 12.89 ms |
| Input gradient only | 2.23 ms | 11.25 ms | 2.26 ms | 11.23 ms |
| Kernel gradient only | 175.31 ms | 11.17 ms | 186.63 ms | 11.23 ms |
| Bias gradient only | 0.48 ms | 0.39 ms | 0.43 ms | 0.39 ms |

The kernel gradient dominated the JAX probe across all three sizes. The
standalone script reproduced the gap without MedicAI (187.32 ms on JAX,
12.92 ms on Torch). Nightly did not remove the slowdown. Compare the Keras
layer with the equivalent native `jax.lax.conv_transpose` VJP before deciding
whether to report the issue to Keras or JAX/OpenXLA.

TensorFlow's numerical comparisons passed, but its v95 timings lacked an
explicit GPU completion fence. Do not compare those figures with JAX or
Torch. The probe and standalone script now use TensorFlow's
[`sync_devices`](https://www.tensorflow.org/api_docs/python/tf/test/experimental/sync_devices)
between samples; rerun the GPU timings before drawing conclusions there.

#### Native JAX Transpose-Convolution Control

With `KERAS_BACKEND=jax` and one visible GPU, run:

```sh
python -m benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_transpose_control --output-dir <output>
```

The control uses the same v95 middle decoder shape and shared weights and
cotangent. The native arm calls
[`jax.lax.conv_transpose`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.conv_transpose.html)
without the Keras layer, preserving channel-last layout, `SAME` padding,
mixed-float16 casts, and bias. Both arms use the same JIT and VJP timing
protocol. The report audits the forward output and each gradient, and the
StableHLO and optimized HLO files capture the timed kernel-only pullbacks.
Similar times and convolution lowerings would place the bottleneck below
Keras for this case, but would not identify the exact kernel or rewrite.
For a CPU smoke run, add `--device cpu --spatial-size 4 --batch-size 1`.

[Kaggle v96](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/96)
verified `245f0f2` on one T4 with JAX/jaxlib 0.12.1. The protocol had 27
passes and one skip for a TensorFlow-only test. All outputs and gradients
matched between the Keras and native JAX arms with zero relative L2 error.

| Keras release | All gradients, Keras / native JAX | Kernel gradient, Keras / native JAX |
| --- | ---: | ---: |
| 3.16.0 | 177.70 / 178.97 ms | 174.69 / 176.14 ms |
| 3.17.0.dev2026122203 | 181.61 / 183.89 ms | 180.07 / 181.97 ms |

Both kernel pullbacks had the same StableHLO convolution. Optimized HLO
selected `__cudnn$convForward` with a `64 x 64 x 64` window, algorithm ID
18, and 830,998,544 bytes of workspace in all four arms. The native control
reproduces the bottleneck without Keras, so JAX/OpenXLA is the better place
to investigate. This does not by itself show that the chosen cuDNN
algorithm, rather than the gradient lowering, is at fault.

The explicitly synchronized TensorFlow 2.21.0 standalone rerun measured
2.00 ms for all gradients on the same T4 and shape with Keras 3.16.0.

#### Explicit Padding Experiment

Add `--explicit-padding` to include the [Equinox-style workaround](https://github.com/patrick-kidger/equinox/pull/1259)
in the JAX control. It inserts zeros explicitly before a stride-one
convolution rather than relying on implicit input dilation. This probe is
limited to the measured 3D decoder contract (kernel 2, stride 2, `SAME`)
and does not change model code. `--decoder-stage small|middle|large` covers
the three resolutions from v95.

Compare outputs, each gradient, and cached and fresh forward/backward
timings. The fresh timing returns the activation as well as the gradients
so the compiler cannot skip the forward call. The report has
[XLA's executable memory estimates](https://docs.jax.dev/en/latest/201/memory-spaces.html#measuring)
for each phase. For a runtime memory comparison, launch separate processes
with `--only-arm native` and `--only-arm explicit_padding`. The reported
allocator peak includes compilation and warmup for the first fresh
forward/backward measurement, rather than the whole benchmark or model.

[Kaggle v97](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/97)
verified `349cdf5` on one T4 with Keras 3.16.0 and JAX 0.12.1. The protocol
had 27 passes and one TensorFlow-only skip. The outputs matched exactly in
the numerical audit; the largest gradient relative L2 error was 0.163%.

| Decoder output | Forward + backward, native / explicit | Isolated allocator peak, native / explicit |
| --- | ---: | ---: |
| `32^3 x 128` | 32.20 / 6.29 ms | Not measured |
| `64^3 x 64` | 180.23 / 20.21 ms | 1,296.75 / 1,299.83 MiB |
| `128^3 x 32` | 251.16 / 70.76 ms | 4,300.63 / 6,264.56 MiB |

The explicit-padding kernel VJP used `__cudnn$convBackwardFilter` instead
of `__cudnn$convForward` at all three sizes. Forward alone was slower with
explicit padding. At the largest output the allocator peak, including
compilation and warmup, was about 1.9 GiB higher. Start with an opt-in
full-model JAX training comparison on lower-resolution decoder stages;
keep the highest-resolution and inference paths native in that first trial.

#### Matched Full-Model Decoder Trial

Prepare resident 3D BraTS batches using `benchmarks.trainer_benchmark.nnunet.training.nnunet_resident_step
prepare`, then run `benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_padded_fit` with the `freeze`,
`native`, `padded`, and `compare` stages in separate processes sharing the
same `--work-dir`. Use `KERAS_BACKEND=jax`, with GPU disabled for `freeze`.

The recipe opts into `build_unet_from_config(..., jax_padded_upsampling=True)`
only in the padded arm. Only isotropic stride-two 3D decoder stages below
full resolution use explicit padding, and only during JAX training. Model
weights, plan, 2D/anisotropic stages, other backends and inference remain
unchanged; regular nnU-Net trainers do not opt in.

Each arm starts with the same weights, resident patches, and default
optimizer, losses and metrics. The probe times synchronized Keras training
steps and records both sampled GPU usage and JAX's allocator high-water
mark, including initialization and warmup. The comparison checks optimizer
updates, loss agreement, and initial training logits and gradients. It also
checks inference logits within 0.1% relative L2 and reports exact digest
agreement and maximum absolute difference separately. It excludes loader
and validation overhead.

[Kaggle v98](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/98)
ran both arms on one T4 with JAX 0.12.1 and passed all 37 protocol tests.
Both arms started with the same weights and patches and completed 16 timed
optimizer updates at batch size 2 and `128^3` patches.

| Measurement | Native | Padded lower-resolution stages |
| --- | ---: | ---: |
| Warm training-step median | 1.099 s | 0.908 s |
| Peak sampled device usage | 9.57 GiB | 9.57 GiB |
| JAX allocator peak | 4.72 GiB | 4.85 GiB |

The padded arm was 17.4% faster per step with about 132 MiB higher JAX
allocator peak. The final inference digests differed across processes, so
the comparison stopped before the forward/gradient audit. v98 did not save
inference tensors, so the magnitude of the difference is unknown. Rerun
with the numerical inference audit before treating the result as a parity
pass or changing the default.

[Kaggle v99](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/99)
verified `7c9c1f7`. All 39 protocol tests passed and both arms completed
16 timed optimizer updates. Warm steps improved from 0.989 to 0.802 s
(19.0% less time), with the same 9.57 GiB sampled device peak and about
132 MiB more in the JAX allocator. Training logits and gradients differed
by 0.118% and 0.202% relative L2, within their audit limits.

The inference audit still failed: 0.118% relative L2 exceeded the 0.100%
limit, with a maximum absolute logit difference of 0.03125. On the saved
initial-weight patch batch, 5,044 of 4,194,304 voxels changed at least one
raw `logit > 0` region decision. This is not a source-space or trained-model
quality check. Measure native-versus-native inference variation in fresh
processes and check inference before and after both training arms to
identify the cause before changing the tolerance or enabling the workaround
by default.

#### JAX Inference Drift Controls

Prepare the same resident patches and frozen weights as the full-model
trial. Run `benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_inference_drift capture` in a fresh process
for each `--phase cold|post_train` and `--arm native_a|native_b|padded`, using
the same `--work-dir` and `--output-dir`, then run `compare --output-dir ...`.
The cold processes run no training. The post-training processes run the
v99 training and gradient-probe sequence before their first inference
call, restoring and verifying the frozen weights after the optimizer steps.

The report compares two calls within each process, independent native
processes, both native processes against padding, and cold versus
post-training outputs. It keeps the v99 inference tolerance unchanged and
reports whether each pair exceeds it without treating a numerical difference
as a notebook failure. Raw region decision changes are a patch diagnostic,
not a source-space quality assessment.

[Kaggle v100](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/100)
verified `286901a` on one T4 with the same inputs, targets and frozen weights
as v99. All 41 tests passed and the six processes finished. Each pair of
inference calls within one process matched exactly.

| Fresh-process comparison | Cold relative L2 | After training and weight restore |
| --- | ---: | ---: |
| Native A vs native B | 0% | 0.1591% |
| Native A vs padded | 0.1157% | 0.1590% |
| Native B vs padded | 0.1157% | 0.1178% |

The post-training native controls exceeded the 0.100% audit limit by
themselves. That shows the v99-sized discrepancy is not unique to padding.
It does not explain the cold native-versus-padded difference: these cold
captures skipped optimizer updates, but still used a trainer build with a
symbolic `training=True` shape probe. Compare a separate inference-only
rebuild from the same weights before drawing conclusions about deployment
or changing the tolerance.

For the build-path control, run `benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_inference_drift
freeze --work-dir ...` after preparing the resident patches. It exports the
same frozen weights as both the original benchmark artifact and a Keras
weights file. Capture `--phase cold` and `--phase inference_only` in fresh
processes for each arm, then run `compare --compare-builds --output-dir ...`.
The inference-only path builds an uncompiled network with `training=False`,
loads every weight, and checks the ordered weight digests before inference.
The report compares the two build paths for each arm as well as the
independent native and padded processes within each path. This is a benchmark
control, not a change to production checkpoint loading or the audit limit.

[Kaggle v101](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/101)
verified `c269d15` on one T4. All 43 tests passed, all six captures verified
the same frozen weights, and every within-process repeat was bitwise exact.

| Fresh-process comparison | Trainer-built cold relative L2 | Inference-only relative L2 |
| --- | ---: | ---: |
| Native A vs native B | 0.1158% | 0.1093% |
| Native A vs padded | 0.1095% | 0.1093% |
| Native B vs padded | 0.1159% | 0% |

The native baseline can exceed the 0.100% audit limit without training or
the trainer's shape probe. In the inference-only path, padded matched one
native process exactly. That does not establish that the workaround is
quality-neutral: these are raw logits from one batch and one frozen model,
not source-space predictions from independently trained folds. Keep the
workaround opt-in and the limit unchanged. Next, compare full-case Dice
using paired native and padded training runs, with repeated native controls
to put any differences in context.

#### JAX Decoder Source-Space Quality Screen

Run `benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_padded_quality fit --work-dir ... --dataset-root ...
--fold 0 --arm native_a` in a fresh single-GPU process. Run the same command
with each arm (`native_a`, `native_b`, `padded`) on each of folds 0 and 1,
then run `benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_padded_quality compare --work-dir ...`.
Each fold uses a fixed seed (19 or 31) shared by its three arms, six epochs
of 32 training batches, `128 x 128 x 128` patches and batch size two.
The folds give six distinct BraTS holdouts from 12 cases. Each arm scores
the final checkpoint using full-volume sliding-window inference without
mirroring and evaluates hard labels in the original image geometry.

The comparison checks identical initial weights, digests for every consumed
training and patch-validation batch, and holdout reference checksums. It
reports actual optimizer updates because mixed-precision overflow can skip
a step. Compare the padded-minus-native Dice shifts with the native repeat
shift for each case, region and fold, as well as across all six holdouts.
This is a short-run regression screen, not a quality-equivalence test.
Fit time includes batch hashing and device transfers and is not a replacement
for the resident step timing benchmark.

[Kaggle v102](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/102)
verified `6fbe766` on one T4. All 43 tests and six fits passed. Every arm
completed 192 optimizer updates, and all matched controls passed within
each fold.

| Pooled source-space Dice (%) | Native A | Native B | Padded |
| --- | ---: | ---: | ---: |
| Foreground mean | 71.47 | 71.20 | 71.17 |
| Whole tumor | 72.43 | 72.45 | 72.53 |
| Tumor core | 75.20 | 74.60 | 74.68 |
| Enhancing tumor | 66.77 | 66.55 | 66.30 |

Padded foreground Dice was 0.03 percentage points below the lower native
run; the pooled native repeat gap was 0.27 points. Enhancing-tumor Dice was
below both native runs on both folds and below their mean on five of six
cases. That is a small directional signal, not proof that padding causes a
regression. Across the two folds, summed audited fit time was 1,118 s with
padding versus a mean of 1,215 s for the two native controls (8.0% less).
Keep the workaround opt-in. If evaluating it for default use, repeat this
check with more seeds, additional holdouts, and a longer training budget,
paying particular attention to enhancing-tumor Dice.

#### Workflow And Speed Priorities

Use small BraTS runs to catch broken stages and large score regressions, not
to tune for tiny Dice differences. The workflow gate is a reproducible route
from planning and preprocessing through held-out evaluation, configuration
selection, optional ensembling and cleanup, and prediction of a new case
back in its source geometry. Keep the cascade and interrupted-run recovery
as separate end-to-end checks.

For speed, rerun upstream and MedicAI in the same job on the same GPU, cases,
folds, planned patch and batch size, precision, and training budget. Record
upstream's default compiled CUDA path and keep the earlier eager path as a
baseline. For JAX, record the first fit with an empty compilation cache and
a subsequent fold with the cache enabled. Report preparation, cold startup,
steady training, validation/export, and full workflow wall time separately.
The v90 eager-upstream timing and the v99 padded-JAX timing are useful
diagnostics, not a direct measurement of the remaining speed gap.

Run the matched protocol in a fresh working directory with:

```bash
KERAS_BACKEND=jax python -m benchmarks.trainer_benchmark.nnunet.workflows.nnunet_workflow_timing \
  --dataset-root /data/brats --work-dir /tmp/brats_timing --output-dir /tmp/brats_results
```

It runs upstream with its default CUDA compilation setting and with
`torch.compile` disabled, both using the CLI's cuDNN autotuning setting. On
MedicAI it times native JAX training with an empty cache and with executables
seeded by a different fold, without the experimental decoder padding. All
four timed arms use the same target split, 128-cubed patches, batch size two,
and three epochs of 32 training batches. The fifth fit only seeds the cache;
its training time is not part of the four-arm comparison. The MedicAI arm
uses the existing BraTS benchmark's cubic and intensity recipe. Fit timings
include input waits; process time includes planning, preprocessing, and
holdout export but not notebook setup or cross-configuration search.
`workflow_timing.json` records the stage timings, actual optimizer updates,
and whether the training executable cache key was reused. Dice remains a
smoke check rather than the timing study's acceptance target.

[Kaggle v103](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/103)
verified `cea9e80` on a T4. All 29 tests and five fits passed; each timed arm
completed 96 optimizer updates. The cached JAX training step reused the
seed fold's executable (0.20 s cache load versus 193.18 s cold compile).

| Target-fold timing | Upstream compiled | Upstream eager | JAX cold | JAX reused |
| --- | ---: | ---: | ---: | ---: |
| Preparation | 65.35 s | 63.58 s | 35.24 s | 36.21 s |
| First training batch | 61.69 s | 14.07 s | 201.87 s | 9.35 s |
| Mean training batch, epochs 2 and 3 | 0.617 s | 0.742 s | 1.030 s | 1.046 s |
| Fit | 150.54 s | 98.21 s | 347.59 s | 158.77 s |
| Holdout prediction and export | 8.77 s | 8.31 s | 43.35 s | 25.53 s |
| Total target-fold subprocess | 241.60 s | 177.57 s | 434.46 s | 228.78 s |

Eager upstream finished first at this short budget. Reused-cache JAX was
5% faster overall than compiled upstream on the target fold, excluding the
cost of seeding its cache, but took about 70% longer per later training
batch. It also took about three times as long for holdout prediction and
export. Less preparation time and a faster first batch offset those gaps
in this short run; they do not establish steady-state parity or show that
cached JAX would win on a longer fit. Next, measure native versus padded
JAX against compiled upstream in a longer matched warm run, and separate
checkpoint loading, sliding-window prediction, and export timings.

Add `--long-warm` to use six epochs and compare compiled and eager upstream
CUDA, eager MedicAI Torch, and native and padded MedicAI JAX with separately
seeded caches. Each target arm runs the same fold and 192 scheduled batches;
the two cache seed fits use another fold. Only the padded JAX arm opts into
the decoder workaround. The Torch arm uses the same MedicAI pipeline with
`KERAS_BACKEND=torch`, not upstream's network or training loop. In particular,
CPU augmentation retains the Torch recipe's non-JIT path, so these are
workflow timings rather than isolated GPU kernel comparisons. Backend swaps
do not imply identical initialization or augmentation across backends.

Holdout timing now reports checkpoint initialization, sliding-window logits,
and source-space restoration plus file export separately. MedicAI also
reports input preparation explicitly; upstream's sequential prediction API
includes that work in the unassigned time. Scoring and provenance checks
can also contribute to the unassigned time. These are wall-clock stages, not
synchronized per-window kernel profiles.

[Kaggle v104](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/104)
ran `2dc6fef` on a T4. All 31 protocol tests passed, but the notebook ended
in error because MedicAI Torch hit a CPU/CUDA tensor mismatch in the
foreground Dice update on its first training batch. There is no
Torch timing. Both upstream fits and all four JAX fits completed, and both
cross-fold cache hits were verified. Upstream applied 192 updates on the
target fold; each reused-cache JAX fit applied 191.

| Target-fold timing | Upstream compiled | Upstream eager | JAX native cached | JAX padded cached |
| --- | ---: | ---: | ---: | ---: |
| Mean training batch, epochs 2-6 | 0.646 s | 0.765 s | 1.087 s | 1.000 s |
| Fit | 225.98 s | 182.36 s | 282.56 s | 265.71 s |
| Holdout checkpoint initialization | 0.98 s | 0.95 s | 0.78 s | 0.85 s |
| Holdout sliding window | 5.57 s | 5.47 s | 20.14 s | 20.40 s |
| Holdout restore and export | 0.20 s | 0.19 s | 0.65 s | 0.65 s |
| Total target-fold subprocess | 328.45 s | 262.63 s | 352.61 s | 336.85 s |

Padding saved 8% per later batch relative to native JAX, but remained
55% slower per batch than compiled upstream. Its total target-fold time
was 3% higher than compiled upstream excluding JAX cache seeding. The
largest prediction gap was sliding-window inference, especially the first
volume (15.51 s native JAX vs. 3.39 s compiled-upstream arm). Fix and verify
the Torch metric device placement with a targeted CUDA test before rerunning
the Torch timing arm; profile first-volume and warm window work separately.

For the Torch training comparison only, pass `--torch-training` to the
same driver. It runs eager MedicAI Torch and eager/compiled upstream on
the same six-epoch target fold, preserving patch validation and checkpoint
saving but skipping full-volume prediction and export. Compare the first
batch, later batches, fit time, and actual optimizer updates rather than
treating the process wall time as a pure GPU measurement.

[Kaggle v105](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/105)
verified `01fff71` on a T4. The old metric reproduced the mixed-device
error; all six CUDA regression cases passed after the fix. All 16 protocol
tests and three fits passed, with 192 updates per fit and PyTorch 2.11.0
in each arm. Full-volume inference was not run.

| Training timing | MedicAI Torch eager | Upstream eager | Upstream compiled |
| --- | ---: | ---: | ---: |
| First training batch | 39.20 s | 14.44 s | 66.00 s |
| Mean training batch, epochs 2-6 | 17.119 s | 0.708 s | 0.594 s |
| Fit, with patch validation and checkpointing | 4035.03 s | 173.55 s | 223.69 s |

Switching to Torch did not close the workflow gap. MedicAI Torch used the
eager, full-grid CPU augmentation path. Its later batch intervals include
input waits, so the 24x gap versus eager upstream is not a GPU kernel
measurement. Next, compare the same MedicAI Torch fit with normal input
and prebuilt batches and time the CPU augmentation separately. Keep JAX
as the faster measured MedicAI training path for this BraTS recipe.

#### Nightly Torch And TensorFlow Training Screen

`benchmarks.trainer_benchmark.nnunet.training.nnunet_backend_training study` compares stable and nightly Keras
Torch, stable Keras TensorFlow, and native JAX on the same BraTS fold. The
nightly install is isolated with `--nightly-path`; each child prints its
actual Keras version and import path. Each arm uses the same geometry,
mixed precision, and two epochs of 12 training batches. There is no
full-volume inference. JAX uses training JIT and its usual JIT augmentation;
Torch runs eagerly and TensorFlow uses its normal non-XLA fit path, with
eager CPU augmentation for both.

Each Torch and TensorFlow arm also fits on repeated prebuilt training and
validation batches. The replay arms share the same hashed host arrays,
preserve deep-supervision targets, and keep Grain and `model.fit` without
online sampling or augmentation. The training epochs are short because this
is a performance diagnostic, not a segmentation quality study. Compare
live second-epoch throughput first, then use the replay timing to see which
differences remain when online data production is removed. Replay timings
still include adapter work and host-to-device transfer.

[Kaggle v106](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/106)
ran `52d8ae0` on a T4. All 18 protocol tests passed. Six arms completed
24 updates each; stable Torch with live augmentation exited with `-9`
after starting epoch 1, without a traceback. The cause was not established.
Nightly Torch used Keras `3.17.0.dev2026122203`; all other arms used
`3.16.0`. The three replay reports used identical input digests.

| Mean batch time in epoch 2 | Live input | Prebuilt replay |
| --- | ---: | ---: |
| Stable Torch | Not completed | 0.967 s |
| Nightly Torch | 9.447 s | 0.955 s |
| TensorFlow | 30.634 s | 1.171 s |
| JAX | 1.016 s | Not run |

Nightly was roughly 1% faster than stable Torch on replay, not a material
difference in this short test. The much larger live-versus-replay gaps for
nightly Torch and TensorFlow point to online data production and its
interaction with fit, not an intrinsically slow model step. Replay removes
case reads and sampling as well as augmentation, so it does not isolate an
individual transform. The successful nightly and TensorFlow arms did not
close the live gap. Keep JAX as the performance priority for this recipe;
keep the other backends supported without continuing this speed investigation.

#### JAX Decoder Projection And Shuffle

The lower-resolution isotropic decoder stages use `2 x 2 x 2` kernels and
strides. Their input neighborhoods do not overlap in output space, so the
transpose convolution can also be expressed as a channel projection followed
by a reshape and spatial interleave. The benchmark reuses the existing kernel
and bias and only swaps the implementation in the lower-resolution training
stages. It does not change the shipped model, highest-resolution stage, or
inference path.

After preparing and freezing the inputs as in the padded decoder benchmark,
run `native`, `padded`, and `shuffle` in fresh GPU processes with
`--training-only`. Compare each alternative with `compare --candidate padded`
or `compare --candidate shuffle`, also with `--training-only`. Measure the
full device-resident training step, first-call cost, and peak memory, using
the same initial weights, targets, and optimizer budget. The training logit,
gradient, and final loss tolerances stay unchanged. This does not measure
input production or validate a new default.

[Kaggle v108](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/108)
verified `f2f4482` on a T4 with JAX `0.12.1`. All 40 tests and both
training audits passed. The three arms shared frozen weights, resident
patches, and targets and each applied 24 timed optimizer updates. Both
alternatives exercised the same four lower-resolution stages.

| Resident JAX training | Native | Padded | Projection and shuffle |
| --- | ---: | ---: | ---: |
| Median warm step | 1.121 s | 0.922 s | 0.912 s |
| First call | 188.03 s | 182.69 s | 176.04 s |
| Peak JAX allocator | 4.717 GiB | 4.846 GiB | 4.717 GiB |
| Peak sampled device use | 9.570 GiB | 9.570 GiB | 9.577 GiB |

Shuffle used 18.7% less step time than native and 1.1% less than padding.
Its peak JAX allocator usage was about 132 MiB below padding, while sampled
device memory was effectively unchanged. Training logit and gradient
relative L2 errors against native were 0.1175% and 0.1677%, respectively.
The small timing difference between alternatives is not conclusive from one
run. Verify the candidate in a matched live, cached JAX fit before changing
any production path. No inference was run.

To check whether the resident result carries over to live training, run
`benchmarks.trainer_benchmark.nnunet.workflows.nnunet_workflow_timing --jax-decoder-live` with a fresh work
directory. Native, padded, and shuffle each seed a separate compilation
cache on fold 0, then fit fold 1 in a fresh process with normal Grain
sampling and augmentation. Each fit schedules four epochs of 32 training
batches and four patch-validation batches per epoch. Cache seeding time is
reported separately and is not part of the target-fold comparison.

The report checks actual JAX executable cache hits and matching target-fold
initial weights, geometry, and first consumed training batch. The first
batch hash also covers deep-supervision targets; it is a spot check, not a
trace of the whole stream. Use epochs 2-4 for steady training throughput:
the first batch includes the audit overhead. Report actual optimizer
updates, fit time, peak JAX allocator use, and sampled device memory. No
inference is run, and shuffle remains a benchmark-only implementation.

[Kaggle v109](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/109)
verified `72d0c3d` on a T4. All 49 protocol tests and six fits passed.
Each fit applied 128 optimizer updates, and all three target fits reused
their seed fold's training executable. The initial weights and first
consumed training batch matched across the target fits.

| Cached live target fold | Native | Padded | Projection and shuffle |
| --- | ---: | ---: | ---: |
| Mean training batch, epochs 2-4 | 1.162 s | 0.973 s | 0.985 s |
| Fit, with patch validation and checkpointing | 214.82 s | 190.14 s | 190.99 s |
| Peak JAX allocator | 5035.6 MiB | 5167.2 MiB | 5035.6 MiB |
| Peak sampled device use | 9799.2 MiB | 9799.2 MiB | 9807.2 MiB |

Shuffle took 15.2% less time per warm batch than native, but about 1.2%
more than padding. The small timing order reversed from the resident test,
so neither alternative has a clear speed advantage over the other. Shuffle
again lowered peak JAX allocator use by about 132 MiB versus padding, without
lowering sampled device use. These data support the lower-resolution speedup,
not a default change or an inference claim. Cache-seeding fits are excluded
from the table.

#### Highest-Resolution Decoder Experiment

Start with the resident benchmark rather than a live fit. Freeze the same
patches and weights, then run `native`, `shuffle`, and `shuffle_all` in
fresh processes with `--training-only`. `shuffle_all` is a benchmark-only
override that also enables projection and shuffle on the highest-resolution
stage. It rejects a highest stage that is not isotropic stride two.

Use `compare --baseline shuffle --candidate shuffle_all --training-only`
to isolate the cost of adding that stage. Also compare each shuffle arm
against native. All comparisons check the same inputs, weights, geometry,
and optimizer budget and keep the existing training logit, gradient, and
final loss tolerances. The incremental comparison verifies that only the
highest decoder stage was added. Compare median warm steps and both the
JAX allocator and sampled device peaks; a faster step alone does not justify
higher memory requirements. Completed timings are retained if the separate
audit fails. No production or inference path changes.

[Kaggle v110](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/110)
verified `4fb0e35` on a T4. All 41 protocol tests and three training audits
passed. Every arm applied 24 timed optimizer updates on matching resident
inputs, and all-stage shuffle added only decoder stage 4.

| Resident JAX training | Native | Lower-stage shuffle | All-stage shuffle |
| --- | ---: | ---: | ---: |
| Median warm step | 1.109 s | 0.911 s | 0.701 s |
| First call | 185.60 s | 176.57 s | 146.95 s |
| Peak JAX allocator | 4.717 GiB | 4.717 GiB | 4.514 GiB |
| Peak sampled device use | 9.570 GiB | 9.577 GiB | 11.501 GiB |

Adding the highest stage cut warm step time by 23.1% relative to lower-stage
shuffle (36.8% relative to native). The incremental audit had zero logit
relative L2 error and 0.0151% gradient relative L2 error. Peak sampled device
use increased by 1970 MiB relative to lower-stage shuffle despite a lower
JAX allocator peak. The device sampler covers the first compilation and
the timed steps; this run does not establish when the extra memory peaks
or whether it persists with a reused cache. Do not promote all-stage
shuffle yet. Separate cold and warm device-memory measurements before
considering a live fit or a rollout.

To separate first-call memory from steady memory, prepare and freeze the
same resident batches, then run `benchmarks.trainer_benchmark.nnunet.training.nnunet_jax_decoder_memory study
--work-dir ... --output-dir ...`. The lower-stage and all-stage shuffle
variants each use a fresh cache and then a separate process that must load
the same training executable. Each process follows one training trajectory:
first training call, remaining warmup, then 24 synchronized timed updates.
This is training only and relies on v110's numerical audit; it does not run
the separate inference or gradient audit again.

Each phase reports NVML device memory at the start, sampled peak, and end.
The 20 ms sampling can still miss shorter spikes. JAX allocator snapshots
include current bytes and a process-wide high-water mark, not a resettable
per-phase peak. Retained device reservations can show up in the next phase's
baseline, so use the fresh reused-cache process, not just the cold run's
steady phase, to distinguish retained compilation memory from the cost of
executing the cached workload.

[Kaggle v111](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/111)
verified `bcfd272` on a T4. All 44 tests and four fits passed. Both reused
processes verified a hit for their training executable and completed the same
24 timed optimizer updates as their cold controls.

| Resident JAX metric | Lower-stage cold | All-stage cold | Lower-stage reused | All-stage reused |
| --- | ---: | ---: | ---: | ---: |
| First-call sampled device peak | 9.575 GiB | 11.499 GiB | 9.572 GiB | 9.570 GiB |
| Steady sampled device peak | 9.577 GiB | 11.501 GiB | 9.573 GiB | 9.571 GiB |
| Median steady step | 0.880 s | 0.667 s | 0.891 s | 0.713 s |

The extra 1970 MiB appeared on the cold first call and remained visible
through warmup and timed steps in that process. It did not carry over to
the fresh reused-cache process: the two peak values were within 2 MiB at
every phase. Cached all-stage shuffle took 19.9% less time per step than
cached lower-stage shuffle. This supports a matched cached live fit next,
not a default change. A cache miss still has the higher measured device
requirement for this workload, and the measurements do not identify which
internal compiler or runtime allocation caused it.

For the next live check, run `benchmarks.trainer_benchmark.nnunet.workflows.nnunet_workflow_timing
--jax-highest-live` on the same 12-case BraTS fixture. Lower- and all-stage
shuffle each seed their own cache on fold 0 and fit fold 1 in a fresh
process. Require cache hits for the first training and patch-validation
executables. Verify matching initial weights and first consumed training
batch and that all-stage shuffle adds exactly the highest stage. The
first-batch hash is a spot check and stays out of later-epoch timing.

The same job fits compiled upstream on the target fold as a timing
reference. Each fit has four epochs, 32 training and four patch-validation
batches per epoch, and no full-volume inference. Compare epochs 2-4,
actual update counts, fit wall time, and peak sampled GPU memory. The two
cache-seeding fits are reported separately. Upstream and MedicAI share the
geometry and training schedule, not their full augmentation pipelines or
model implementations.

[Kaggle v112](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/112)
verified `45ce5a4` on a T4. All 51 tests and five fits passed with 128
optimizer updates per fit. Both JAX target fits verified training and
patch-validation cache hits and had identical starting weights and first
training batch digests. The all-stage arm added only the highest stage.

| Live target fold | Lower-stage shuffle | All-stage shuffle | Upstream compiled |
| --- | ---: | ---: | ---: |
| Mean training batch, epochs 2-4 | 1.078 s | 1.067 s | 0.753 s |
| Fit, with patch validation and checkpointing | 208.46 s | 208.12 s | 204.99 s |
| Peak sampled device use | 9.577 GiB | 9.577 GiB | 7.283 GiB |

The cached target fit was only about 1% faster per later batch with all-stage
shuffle, with virtually identical fit wall time; it did not reproduce v111's
resident speedup. Its warm batches still took 42% longer than compiled
upstream, despite similar fit wall time on this short budget. The all-stage
seed again peaked about 1.92 GiB higher than the lower-stage seed, but that
increase did not carry over to the cached target fit. Keep the production
path unchanged. Time consumed-batch input waits and synchronized training
work in later epochs before attributing the missing live gain to the loader
or model. The table excludes the seed fits, preparation, and inference.

Use `benchmarks.trainer_benchmark.nnunet.workflows.nnunet_workflow_timing --jax-profile-live` to compare two
unfenced and two sampled target-fold fits after seeding the lower- and
all-stage caches. Each sampled run fences every fourth batch in epochs
2-4, for 24 matched observations. It first waits for the previous step's
state outside the sampled wall time, then records blocking input wait and
the remaining synchronized step time. Remaining time still includes any
pending transfer, host dispatch, gradients, metrics, and optimizer work;
it is not an isolated GPU kernel time. The unfenced fits show whether
sampling itself changes throughput. All fits keep live augmentation and
patch validation, verify training and validation cache hits on the
target fold, and skip full-volume inference.

[Kaggle v113](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/113)
verified `b8986cf` on a T4. All 53 tests and six fits passed with 128
optimizer updates per arm. All four target fits verified training and
validation cache reuse. Each profiled fit recorded 24 matched positions.

| Live target-fold metric | Lower-stage shuffle | All-stage shuffle |
| --- | ---: | ---: |
| Unprofiled mean batch, epochs 2-4 | 0.979 s | 0.968 s |
| Profiled mean batch, epochs 2-4 | 1.020 s | 0.997 s |
| Sampled mean input wait | 0.110 s | 0.189 s |
| Sampled median input wait | 0.013 s | 0.016 s |
| Sampled mean synchronized step excluding input | 0.916 s | 0.745 s |
| Sampled mean wait for preceding work | 0.00054 s | 0.00046 s |

The synchronized step excluding input took 18.7% less time with all-stage
shuffle. Input wait was usually small, but late stalls pushed epoch 4's
sampled mean to 0.289 s for lower-stage and 0.425 s for all-stage. This
offset part of the step gain in the sampled data; it does not fully explain
the unprofiled fits. Sampling made later batches 3-4% slower overall, and
the unprofiled arms remained only about 1% apart. Keep production unchanged.
Next, match the slow reads to their sampler and augmentation work and test
whether a bounded loader change reduces the stalls without raising peak
memory or changing batch order.

Use `benchmarks.trainer_benchmark.nnunet.workflows.nnunet_workflow_timing --jax-trace-live-loader` to run the
two cached control fits alongside their loader-traced counterparts. It
counts the 96 consumed training batches in epochs 2-4 separately from new
fetches. Each fetch is matched to its Grain producer and device-transfer
submission. The report checks fetched sampler keys across the two decoders
and reports slow fetches (at least 250 ms) separately. Only the final step
may consume an already-buffered batch without a new fetch. Producer work
can overlap the consumer wait, so these timings should not be added together.
The probe adds no device fences to warm steps. Host submission is not transfer
completion or GPU compute. Compare later epoch times with the untraced fits
before attributing a speed difference to the loader. Full-volume inference
and production settings are unchanged.

[Kaggle v114](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/114)
ran `8f2cb5a` on a T4. All 61 tests and six fits passed (128 optimizer
updates each), with training and validation cache hits in all four target
fits. The notebook failed in the final report: Keras stages one batch
ahead on GPU, so the last training step consumed a buffered batch without
an adapter read or transfer submission. The raw trace has 96 warm training
steps and 95 matched input fetches per decoder, with identical sampler
keys across the two traces. The table excludes the buffered final step
from input-fetch metrics only.

| Warm target-fold metric | Lower-stage shuffle | All-stage shuffle |
| --- | ---: | ---: |
| Untraced mean batch, epochs 2-4 | 1.070 s | 1.060 s |
| Traced mean batch, epochs 2-4 | 1.044 s | 1.058 s |
| Matched input fetches taking at least 250 ms | 14/95 | 31/95 |
| Mean input wait across matched fetches | 0.234 s | 0.434 s |
| Mean transfer submission for slow fetches | 0.013 s | 0.011 s |

All 45 slow fetches finished waiting for a producer that was still
working when the read began. NumPy materialization took longer on the
slow batches; its timing includes any wait for asynchronous CPU
augmentation, not just copying. These results point to producer work
not staying ahead of consumption, not slow transfer submission. The
controls still show only about a 1% all-stage speedup. The corrected
report can be checked on the saved traces before tuning the producer.

[Kaggle v115](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/115)
verified `3841d04`: all 65 tests and six fits passed with 128 updates per
fit. Both traced target fits recorded 96 consumed batches, 95 matched
fetches and one buffered final batch. All four target fits reused the
training and validation caches, and sampled GPU peak memory was 9.58 GiB.

| Warm target-fold metric | Lower-stage shuffle | All-stage shuffle |
| --- | ---: | ---: |
| Untraced mean batch, epochs 2-4 | 1.085 s | 1.058 s |
| Traced mean batch, epochs 2-4 | 1.055 s | 1.071 s |
| Matched input fetches taking at least 250 ms | 8/95 | 22/95 |
| Mean input wait across matched fetches | 0.114 s | 0.309 s |
| Median input wait across matched fetches | 0.011 s | 0.012 s |

Every slow fetch still waited on an unfinished producer. The absolute
stall counts changed versus v114, and the end-to-end all-stage speedup
remains small. Next, compare two versus the current four Grain reader
threads for the same all-stage decoder, leaving prefetch depth fixed.
Check warm throughput in untraced fits, tail waits in traced fits, sampled
batch order, and host and GPU memory before changing a default.

Run `benchmarks.trainer_benchmark.nnunet.workflows.nnunet_workflow_timing --jax-compare-reader-threads` for
the reader study. One fit seeds the training and patch-validation caches;
four target fits reuse them (two/four readers, traced/untraced). Only
training reader concurrency varies. The report verifies identical Grain
prefetch depth, validation reader settings and fetched sampler keys, and
includes warm seconds per batch plus sampled process RSS and GPU peaks.
Compare untraced throughput first: fewer stalls in a traced run are not
enough to justify a change. No full-volume inference or production defaults
are changed.

[Kaggle v116](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/116)
verified `dae073f`: all 68 tests and five fits passed, with the same
cached decoder, validation settings and 500-batch prefetch depth.

| Warm metric | Two readers | Four readers |
| --- | ---: | ---: |
| Untraced seconds per batch | 1.278 | 1.045 |
| Traced seconds per batch | 1.333 | 1.037 |
| Fetches taking at least 250 ms | 52/95 | 19/95 |
| Untraced peak process RSS | 6.76 GiB | 8.56 GiB |
| Untraced sampled GPU peak | 9.58 GiB | 9.58 GiB |

Keep four readers for this workload. Run
`benchmarks.trainer_benchmark.nnunet.workflows.nnunet_workflow_timing --jax-compare-prefetch-buffer` to check
whether a limit of 16 queued training batches preserves the throughput of
the 500-batch control while reducing host memory. Both arms retain four
training readers and unchanged validation settings. The report applies the
same cache, sampler-order, wait, and memory checks as the reader study.

[Kaggle v117](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/117)
verified `c9d3085`: all 87 tests and five fits passed with 128 updates per
fit. All four target fits reused the training and validation caches, and
both traces matched the same 95 fetches and one buffered final batch.

| Warm metric | 16-batch buffer | 500-batch buffer |
| --- | ---: | ---: |
| Untraced seconds per batch | 1.003 | 0.964 |
| Traced seconds per batch | 1.000 | 0.971 |
| Fetches taking at least 250 ms | 21/95 | 20/95 |
| Untraced peak process RSS | 8.213 GiB | 8.218 GiB |
| Untraced sampled GPU peak | 9.577 GiB | 9.577 GiB |

The smaller buffer was about 4% slower untraced and saved about 5 MiB of
peak host RSS. All 41 slow fetches still waited for producers to finish.
Do not lower the default based on this workload; another queue-depth
comparison is lower priority than isolating the producer's CPU work.

Use `benchmarks.trainer_benchmark.nnunet.workflows.nnunet_workflow_timing --jax-profile-producer` to revisit
the v83 readiness attribution on the current center-output warp. The
protocol uses one cache seed and four target fits: an untraced control,
normal asynchronous tracing, a CPU wait at augmentation exit, and waits
at the spatial and intensity-plus-mirroring chain boundaries and exit.
All fits use the same all-stage JAX decoder and four training readers at
the default prefetch depth. The diagnostic waits are only on augmentation
outputs; warm model steps and GPU transfers are not fenced.

Compare CPU producer timings for the same sampler keys that stalled the
asynchronous fit, even if they do not stall the other arms. If the
explicit wait shifts time out of NumPy conversion, it was waiting for
augmentation rather than spending that time on conversion. The waits
change producer scheduling, so use the untraced fit for throughput and
do not sum overlapping producer times as if they were fit wall time.

[Kaggle v118](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/118)
verified `d693831`: all 73 tests and five fits passed at 128 updates each.
All four target fits reused training and validation caches. The traces
matched the same 95 fetches, with 24 slow fetches in the asynchronous arm.
Untraced and asynchronous warm training both took 0.972 s/batch.

| Producer time on the same 48 patches | Async | Wait at exit | Wait at chains and exit |
| --- | ---: | ---: | ---: |
| NumPy conversion | 57.52 s | 0.018 s | 0.012 s |
| Wait at augmentation exit | Not measured | 57.83 s | 0.62 s |
| Spatial chain wait | Not measured | Not measured | 32.36 s |
| Intensity and flip chain wait | Not measured | Not measured | 23.60 s |

NumPy conversion was waiting on CPU augmentation, not spending that time
copying. Spatial work is still the larger of the two chain waits, but the
intensity and flip chain is also substantial. Profile the current
128-cubed patch kernels on matched inputs before changing either chain.

Use `benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_kernels` with `KERAS_BACKEND=jax` and
`JAX_PLATFORMS=cpu` to profile those kernels in isolation. It prepares the
same BraTS fold and captures eight real oversized crops from v118's slow
sampler keys. The center-output image warp, categorical vote, optional
normalization-mask warp, and joint warp use the same sampled matrix from
the forced combined rotation-and-scale branch. The profile also measures
the normal gated spatial chain, including its crop-only branch.

Starting from that keyed spatial output, the benchmark replays each
intensity and flip stage on the preceding stage's output. The split replay
must match the compiled chain (exact label and mask values, image within
tolerance). A stage with unchanged values may be skipped or an identity.
One- and four-caller timings are isolated CPU measurements on ready inputs,
not loader or training throughput. The first timed call for each kernel
can include compilation; use warm timings to rank candidates. No fit,
inference, or production changes are part of the experiment.

[Kaggle v119](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/119)
verified `7036628`: all 75 tests and all eight profiles passed. Isolated affine
and split patch-chain outputs matched exactly on these crops. The source
patch was `246^3`, and the current warp emitted a `128^3` center window.

| Warm kernel | One caller | Four concurrent calls (group wall time) |
| --- | ---: | ---: |
| Image trilinear, forced affine | 108 ms | 368 ms |
| Categorical vote, forced affine | 586 ms | 2,182 ms |
| Joint forced affine | 663 ms | 2,457 ms |
| Gated intensity and flips | 171 ms | 533 ms |

The normal spatial chain's median was 520 ms on the four changed crops
and 21 ms on the four unchanged crops. Among isolated intensity stages,
gamma (~150 ms) and simulated low resolution (~81 ms) changed four of
eight patches. Noise (~272 ms) and blur (~224 ms) changed only one each;
those are individual active timings, not live averages.

Categorical voting is the first optimization candidate. Benchmark reusing
neighbor labels and interpolation weights across class votes. Require
exact output IDs at boundaries, on ties, and on these keyed real crops
before any live-fit comparison. Do not substitute nearest-neighbor labels.

Add `--compare-vote` to `benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_augmentation_kernels` to test
the benchmark-only shared-neighbor implementation. Both kernels receive the
same eight keyed BraTS crops, center output window, and affine matrices.
The prototype gathers each corner once but retains the original padding
score, score rounding, and tie rule. The benchmark requires exact label
matches for both isolated votes and joint image/label warps before timing.
Measured calls are already compiled by the parity check. Compare one- and
four-caller warm times, not fit throughput. No production loader changes.

[Kaggle v120](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/120)
verified `7bea7b7` on a CPU-only host: 83 tests passed and one device
placement test required a second device. All eight `128^3` outputs matched
the reference labels exactly, in both the isolated vote and the joint warp.
The prototype was faster on every crop and at both caller counts.

| Warm timing | Reference | Shared neighbors |
| --- | ---: | ---: |
| Isolated vote, one caller | 785 ms | 328 ms |
| Joint warp, one caller | 861 ms | 441 ms |
| Isolated vote, four-caller group | 2,433 ms | 1,062 ms |
| Joint warp, four-caller group | 2,756 ms | 1,391 ms |

These are medians on the same v120 host; do not compare absolute times with
v119. Next, use a benchmark-only switch for a matched live JAX fit with
four readers. Verify seeded targets and output parity, warm throughput,
loader stalls, and peak host/GPU memory before enabling the new vote in
production.

Use `benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_vote_live fit` for a training-only comparison on a
single GPU. The reference and candidate use the same cached native JAX
decoder, four Grain readers, and default prefetch buffer. Use
`--decoder shuffle_all` to reproduce the experimental v122 decoder. The
new vote is scoped to 3D center-output label warps for the candidate only. Verify the
first consumed batch including every target head, the ordered warm
sampler keys in the traces, and matching optimizer updates. Compare the
untraced warm epoch times and sampled host and GPU memory.

Use `benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_vote_live loader` when only CPU is available. Fresh
processes consume matched production Grain streams for four epochs, both
as fast as possible and with a fixed 750 ms pause per batch. Both variants
use one preprocessed cache and must match the sampler order and complete
image/target digests for nine seeded batches. Report warm waits, delivery
intervals, and peak RSS. This is a live loader measurement with a simulated
consumer, not a model-training speed or GPU memory measurement.

[Kaggle v121](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/121)
verified `fe9545e` on CPU. All 85 tests and four loader runs passed. Both
pairs matched all 128 sampler keys and exact image and target digests for
nine audited batches, including the final head and all four auxiliary heads.

| Warm loader metric | Reference | Shared neighbors |
| --- | ---: | ---: |
| Saturated delivery interval | 1.582 s | 1.144 s |
| Saturated input-wait p95 | 5.075 s | 3.319 s |
| Saturated peak process RSS | 4.672 GiB | 4.490 GiB |
| Paced delivery interval (includes 750 ms pause) | 1.317 s | 1.167 s |
| Paced input-wait p95 | 2.861 s | 1.714 s |
| Paced peak process RSS | 4.840 GiB | 4.519 GiB |

The delivery interval fell by about 28% saturated and 11% paced. Waits
over the 250 ms threshold were more frequent (58 to 66 saturated, 29 to
38 paced), but the total wait and the p95 both fell. This confirms a CPU
loader improvement, not yet a GPU training speedup. Keep the shared vote
benchmark-only until the matched GPU fit confirms throughput and memory.

[Kaggle v122](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/122)
verified `5330c0e` on a T4. All 85 tests and five fits passed with 128
updates per fit. The four target fits matched initial weights and the
first image and all five target heads exactly. Both traces matched the
same 95 warm fetches and one buffered final batch. Both variants reused
training and validation executables and used the same all-stage decoder.

| Live target-fold metric | Reference | Shared neighbors |
| --- | ---: | ---: |
| Untraced warm seconds per batch, epochs 2-4 | 0.946 | 0.852 |
| Untraced fit, including validation and checkpoints | 182.96 s | 170.31 s |
| Mean traced input wait per fetch | 0.294 s | 0.186 s |
| Traced fetches taking at least 250 ms | 26/95 | 21/95 |
| Untraced peak process RSS | 8.446 GiB | 8.366 GiB |
| Untraced sampled GPU peak | 9.577 GiB | 9.577 GiB |

On this workload, the loader change cut warm training time per batch by
10% and total fit time by 7%, without a measured memory increase. This is
not an upstream comparison. The candidate remains benchmark-only; any
integration should verify live parity and performance with the native
production decoder and preserve fallback behavior for other paths.

[Kaggle v123](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/123)
verified `ca85c98` with the native decoder on a T4. All 90 tests and
five fits passed with 128 updates per fit. The target fits reused both
executables and matched the first image and all five target heads. Both
traces matched the same 95 warm fetches and one buffered final batch.

| Native-decoder metric | Reference | Shared neighbors |
| --- | ---: | ---: |
| Untraced warm seconds per batch, epochs 2-4 | 1.052 | 1.047 |
| Untraced fit | 199.41 s | 197.74 s |
| Mean traced input wait per fetch | 13.46 ms | 12.25 ms |
| Traced fetches taking at least 250 ms | 0/95 | 0/95 |
| Untraced peak process RSS | 8.730 GiB | 9.481 GiB |
| Untraced sampled GPU peak | 9.570 GiB | 9.570 GiB |

The native-decoder comparison did not reproduce the v122 training gain.
Warm intervals improved only 0.4% while peak process RSS rose by 0.75 GiB.
The reference loader was already keeping up on this workload. Leave the
shared vote benchmark-only rather than enabling it by default; revisit it
when the production decoder changes or a workload is demonstrably input-bound.

Use `benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_vote_live matrix` to compare both votes with both
decoders on the same T4, plus compiled upstream nnU-Net as a training-speed
reference. Seed the native and all-stage JAX caches on fold 0, then run
four untraced MedicAI target fits and one upstream fit on fold 1. All fits
use 128-cubed patches, batch size two, and 128 scheduled updates. Check
the same weights, first-batch digests, and loader settings across MedicAI
arms, and actual training and validation cache hits for each. The upstream
arm matches geometry and training budget, not implementation or sampled
batches. No full-volume inference is run.

`vote_decoder_matrix.json` reports cold seed fit peak GPU memory separately
from warmed target fits. Compare warm seconds per batch, fit wall time,
and sampled memory before picking a production candidate. Neither the
shuffle decoder nor the shared vote was enabled by default in this run.
The measured combination is now available as an opt-in training path with
`nnUNetPipeline(work_dir, jax_fast_training=True, intensity_augmentation=True)`.
The v124 measurements remain the baseline; they were not rerun after wiring
the opt-in.

### Native 2D Batch Augmentation

Run `benchmarks.trainer_benchmark.nnunet.augmentation.nnunet_native_2d_batch_augmentation` with `KERAS_BACKEND=jax`
in a fresh process for each `--mode patch` and `--mode batch`, with optional
`--intensity`. Both paths augment on the CPU. The batch path uses a compiled
loop with per-patch random seeds, not a vectorized warp. It is the pipeline
default for native 2D JAX training; volumes and 2D slices sampled from
volumes still use the per-patch path. `--mode patch` selects the benchmark
reference, not a pipeline option.

Local Windows CPU probe: three synthetic RGB cases, batch size 8, two Grain
readers with prefetch 2, three warm epochs of 24 batches per arm. The last
target batch digest matched across modes in every comparison.

| Patch | Recipe | Warm ms/batch, patch to batch | Peak warm RSS, patch to batch |
| --- | --- | ---: | ---: |
| 128 x 128 | Spatial | 33.4 to 16.5 | 392 to 404 MiB |
| 128 x 128 | Full intensity | 78.4 to 13.7 | 427 to 450 MiB |
| 256 x 256 | Spatial | 43.3 to 26.4 | 439 to 535 MiB |
| 256 x 256 | Full intensity | 72.2 to 38.6 | 477 to 576 MiB |

These are loader timings, not training speedups. `--fit` adds a matched
Keras fit with a small 2D nnU-Net, reporting epoch 1 separately from the
warm epoch median. A tiny local CPU fit (32 x 32, batch size 2) completed
12 updates in each arm and produced identical losses. Use `--mixed-precision`
for the T4 fit comparison.

[Kaggle T4 v1](https://www.kaggle.com/code/ipythonx/medicai-native-2d-batch-augmentation/versions/1)
stopped on the baseline arm when the audit counted 252 applied optimizer
updates rather than 256 scheduled batches. Keras dynamic loss scaling can
skip an update without skipping the batch. The audit now checks consumed
batches separately and records applied and skipped updates per epoch. V1
did not produce a paired GPU comparison.

[Kaggle T4 v2](https://www.kaggle.com/code/ipythonx/medicai-native-2d-batch-augmentation/versions/2)
completed all four synthetic fits on one T4 with JAX and mixed float16.
Each fit used batch size 8, two Grain readers with prefetch 2, and four
epochs of 64 batches. The table compares per-patch to batched CPU augmentation;
warm fit timings exclude epoch 1.

| Patch and recipe | Warm loader ms/batch | Median warm fit s/epoch | Peak warm loader RSS |
| --- | ---: | ---: | ---: |
| 128 x 128 spatial | 34.5 to 14.4 | 2.26 to 0.97 | 1504 to 1546 MiB |
| 256 x 256 full intensity | 100.2 to 66.1 | 6.36 to 4.51 | 1661 to 1861 MiB |

Both pairs matched the sampled target checksums and processed all 256
batches per arm. Applied updates matched by epoch: `[61, 63, 64, 64]`
for spatial and `[62, 64, 64, 64]` for full intensity. Losses were close,
not bit-identical. Warm fit time fell by 57% and 29%, with roughly 43 and
200 MiB more peak loader RSS. The speed and host memory tradeoff on
representative real native 2D data is still open. This run does not measure
volumetric or slice-from-volume augmentation.
