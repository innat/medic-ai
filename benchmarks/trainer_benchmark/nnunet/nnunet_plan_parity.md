# nnU-Net Planner, Preprocessing, And Augmentation Parity

The MRI planner audit used upstream nnU-Net `2.8.1` from the local source tree and
MedicAI's default planner on ten BraTS2020 cases (`_001` through `_010`) and
three MSD Task05 prostate cases (`_00` through `_02`). It replans
from the manifests, not from the reduced networks used in the resume smoke
tests. The upstream fingerprint uses a bounded foreground intensity sample;
the comparison does not cover pooled CT intensity statistics or augmentation outputs.
No training, inference, or timing comparison was run.

## Native Plans

Both frameworks produced the following plans. Patch dimensions are in
planned spatial order; the number in parentheses is the batch size.

| Cases | Configuration | Patch (batch) |
| --- | --- | --- |
| BraTS, 10 cases | `2d` | `192 x 160` (53) |
| BraTS, 10 cases | `3d_fullres` | `128 x 160 x 112` (2) |
| Prostate, 3 cases | `2d` | `320 x 320` (3) |
| Prostate, 3 cases | `3d_fullres` | `20 x 320 x 256` (2) |

Both planners used identity transpose in reader order and the same target
spacing: `(1, 1, 1)` mm for BraTS and approximately `(3.6, 0.625, 0.625)` mm
for prostate. Neither selected a low-resolution configuration or cascade on
these subsets. All four sets of strides and kernels matched after excluding
upstream's identity stem stride. The BraTS 3D plan ends in `(2, 2, 1)`, rather
than the `(2, 2, 2)` used by the old cubic plan. This new plan does not meet
the all-stride-two requirement for MedicAI's opt-in JAX shuffle path. The
older `128 x 128 x 128` benchmark plan remains a separate baseline.

Both now measure the crop from all modalities and enable masked Z-score
normalization below a `0.75` retained fraction. The ten BraTS cases retained
approximately `0.365` at the median, so both mask all four MRI channels.
Prostate retained `1.0` at the median, so both leave its two modalities
unmasked. Its median crop is now `20 x 320 x 320` in both fingerprints, rather
than the previous first-modality estimate of `20 x 320 x 319` in MedicAI.
Replanning regenerates fingerprints written under the previous rule;
preprocessing refreshes caches when their effective settings change.

## Variable Spacing And Thick Slices

BraTS is not missing spacing: its NIfTI headers have uniform `1 x 1 x 1` mm
spacing. To exercise real spacing variation, a separate audit planned and
preprocessed the first 20 labeled MSD Task05 Prostate scans in filename order.
Their rounded header spacings in reader order `(D, H, W)` were:

| Spacing (mm) | Cases |
| --- | ---: |
| `3.6 x 0.625 x 0.625` | 15 |
| `4.0 x 0.600 x 0.600` | 3 |
| `4.0 x 0.604 x 0.604` | 1 |
| `4.0 x 0.750 x 0.750` | 1 |

Both frameworks planned `320 x 320` (batch 20) for `2d` and
`20 x 320 x 256` (batch 2) for `3d_fullres`, with matching pooling strides,
convolution kernels, masking flags, and no cascade. The 3D plan used
`3.6 x 0.625 x 0.625` mm target spacing and enabled dummy-2D augmentation.
The per-case spacings (within float precision), crop boxes, and output shapes
matched for all 20 scans in both configurations. Five cases changed grid size.
For example, `prostate_00` started at `15 x 320 x 320` and
`4.0 x 0.6 x 0.6` mm. Both produced `15 x 307 x 307` for `2d` (preserving
slice count and spacing) and `17 x 307 x 307` for `3d_fullres` (resampling
through the coarse axis separately).

Geometry parity does not imply voxel parity. After mapping upstream's
outside-mask sentinel to background, the preprocessed label maps were exact
for 16 of 20 cases in each configuration; the worst case differed at fewer
than five voxels per million. This is label-resampling agreement, not model
accuracy.

The original MedicAI recipe computed Z-score statistics from nonzero intensities
even when masking was off; upstream uses the whole cropped channel. On the 15 cases
with unchanged grids, the mean absolute image difference was `0.257` in
normalized intensity units. Re-standardizing the MedicAI output across the
whole channel reduced it to `1.2e-7`, isolating the normalization difference
without changing interpolation. Upstream uses cubic in-plane.

On the five resized cases, converting the MedicAI output to upstream's
normalization scale using the source-crop means and standard deviations left
a mean absolute difference of `0.0172` with linear interpolation and `1.1e-7`
with cubic spline, in both configurations. This isolates interpolation from
normalization without modifying the caches. Based on this comparison, cubic
spline is now the MedicAI default for new plans.

## Direct Normalization Comparison

New plans use a versioned MRI recipe: whole-crop Z-score when unmasked,
or masked Z-score with a hole-filled union of modalities and an unchanged
exterior before resampling. MedicAI's mask is image-derived in both training
and prediction, independent of ground-truth labels. Saved plans without a
normalization version still use their original recipe.

With the new recipe and default spline, the cached normalized images from
all ten masked BraTS cases were identical to upstream in both configurations.
The corresponding cached label maps also matched exactly after converting
the upstream BraTS IDs and outside-mask sentinel back to MedicAI's IDs.
In the 20 unmasked anisotropic prostate cases, mean absolute image error was
below `1e-7` in both configurations, with no post-hoc correction. The label
agreement and crop, spacing, and output-grid agreement reported above did
not change. This verifies MRI preprocessing, not segmentation accuracy.

## CT Normalization And Cascade

The [MSD Task06 Lung archive](https://medicaldecathlon.com/dataaws/) supplies
labeled NIfTI CT volumes. This bounded audit used the ten smallest labeled
image members, in size order: `057`, `043`, `042`, `078`, `037`, `038`, `065`,
`051`, `061`, and `059`. Native slice spacing ranged from about `1.244` to
`2.500` mm, and in-plane spacing from `0.604` to `0.859` mm. The subset is
not intended to represent the entire dataset.

Both planners selected the following configurations:

| Configuration | Target spacing (mm) | Patch | Batch |
| --- | --- | --- | ---: |
| `2d` | `0.78125 x 0.78125` | `512 x 512` | 12 |
| `3d_fullres` | `1.24425 x 0.78125 x 0.78125` | `80 x 192 x 160` | 2 |
| `3d_lowres` | `2.38411 x 1.49696 x 1.49696` | `80 x 192 x 160` | 2 |

The pooling strides and convolution kernels matched. Both enabled
`3d_cascade_fullres`, using the full-resolution geometry and the low-resolution
stage as its prerequisite. This verifies eligibility and planning, not cascade
training or the prediction handoff on this cohort. The separate
[bounded CT cascade smoke test](RESULTS.md#native-lung-ct-cascade) checks the
handoff and source-space prediction on whole scans using this plan's grids.

The `CT` channel was unmasked in both frameworks. Both clip before applying
the mean and standard deviation of the **unclipped** pooled foreground samples.
The initial audit differed at an equal 10,000-sample per-case budget:

| CT statistic (HU) | Upstream | Previous MedicAI |
| --- | ---: | ---: |
| Mean | -338.41 | -303.02 |
| Standard deviation | 310.08 | 311.18 |
| 0.5th percentile | -929 | -918 |
| 99.5th percentile | 228 | 222.14 |

Upstream drew 10,000 samples with replacement from every nonempty case in
this audit. The previous MedicAI recipe sampled without replacement above
the cap and kept all voxels below it. The ten lesion masks contained 756 to
31,406 voxels; the largest mask contributed about 24% of MedicAI's sampled
pool versus 10% of upstream's.

MedicAI now draws equal seeded samples with replacement per nonempty case.
The repeat matched upstream exactly for all six stored CT statistics at the
same bounded budget. With no usable foreground in the entire dataset,
MedicAI retains its bounded crop-sampling fallback. Ignored labels never
enter the labeled CT foreground pool.

Both preprocessed `lung_057` to `112 x 512 x 512` for `2d`, `225 x 512 x 512`
for `3d_fullres`, and `117 x 267 x 267` for `3d_lowres`. The crop boxes and
target spacings matched, and all three cached label maps were identical. With
the previous MedicAI CT statistics, the mean absolute image error was about
`0.0967` normalized units in each configuration. Repeating full-resolution
MedicAI preprocessing in a scratch cache with the upstream statistics gave
identical image arrays, isolating the difference to foreground sampling.
After the sampling change, the normal MedicAI run matched upstream exactly
for `2d` and `3d_fullres` images. `3d_lowres` mean absolute image error was
`7.6e-8` (maximum `9.5e-7`). Grids and label maps still matched exactly in all
three configurations, and cascade eligibility did not change.

To reproduce, build a `DatasetManifest` with these ten image/label pairs
in the stated order and `TaskSpec` modality `CT`, then use `--manifest` with
`--preprocess --preprocess-cases 1`. The full cohort still determines the
fingerprint and plan; only `lung_057` is written to the comparison caches.

## Augmentation On The Same Patch

| Cases | Target patch | Mode | Upstream sampled window | MedicAI sampled window |
| --- | --- | --- | --- | --- |
| BraTS | `128 x 128 x 128` | 3D, ±30° | `205 x 205 x 205` | `246 x 246 x 246` |
| Prostate | `16 x 128 x 128` | Dummy-2D, ±180° in-plane | `16 x 150 x 150` | `16 x 180 x 180` |

Both enable all three mirror axes, use rotation and scaling gates of `0.2`,
use a scale range of `(0.7, 1.4)`, and leave elastic deformation disabled.
The seven image-stage probabilities and their order also match with the
full intensity recipe. The original audit opted in explicitly; current
`nnUNetPipeline` runs use it by default with the built-in training stream.

Upstream estimates its initial patch with a separate `(0.85, 1.25)` scale
range and a single-axis rotation bound; MedicAI uses its actual sampling-grid
scale range, composes per-axis extent estimates, and rounds to preserve the
patch center. The window mismatch is real, but matching the numbers alone
would not establish better border coverage. Compare rim padding on controlled
patches before changing this choice.

**Next:** verify border coverage on controlled patches before changing the
sampled windows, and compare cascade eligibility on a dataset that actually
needs a low-resolution configuration. No training-recipe default changed in
this audit.

## Reproduce

Pass a saved manifest or a BraTS2020 root. `--brats-root` uses the first ten
labeled cases by default; pass `--cases 20` for a larger local subset. Run the two modes in separate
environments: the upstream command needs the local `nnunetv2` checkout, while
MedicAI needs its Keras backend. Both write an isolated `parity_report.json`.
Use a fresh work directory for each dataset or rerun.

```bash
uv run --no-project --with-editable ./tmp/nnunet_official/nnUNet-master \
  python -m benchmarks.trainer_benchmark.nnunet.nnunet_plan_parity upstream \
  --brats-root path/to/BraTS2020 --cases 10 --work-dir path/to/audit --matched-patch 128 128 128
KERAS_BACKEND=jax JAX_PLATFORMS=cpu python -m benchmarks.trainer_benchmark.nnunet.nnunet_plan_parity medicai \
  --brats-root path/to/BraTS2020 --cases 10 --work-dir path/to/audit --matched-patch 128 128 128
```

For prostate, replace the BraTS arguments with `--manifest path/to/manifest.json`
and use `--matched-patch 16 128 128`. The upstream
BraTS run converts only the labels to upstream IDs in the audit workspace;
the MRI volumes are referenced directly and the original labels are unchanged.

To reproduce the 20-case spacing audit, generate a manifest with the same
source headers. Run the preparation in MedicAI's environment:

```bash
python -c "from pathlib import Path; from benchmarks.trainer_benchmark.nnunet.nnunet_thick_slice import _prepare_cases; root = Path('path/to/Task05_Prostate').resolve(); out = Path('path/to/audit').resolve(); (out / 'modalities').mkdir(parents=True, exist_ok=True); manifest, _ = _prepare_cases(root, out / 'modalities', count=20); manifest.to_json(out / 'manifest.json')"
```

Run the upstream and MedicAI commands above with `--manifest path/to/audit/manifest.json`,
`--work-dir path/to/audit`, and `--preprocess` instead of the BraTS-specific
options. Repeat MedicAI with `--image-resampling linear` in a fresh work
directory to compare the former default. Each report includes per-case spacing,
crop boxes, and output shapes. Upstream saves channel-last NPZ arrays under `comparison_arrays`;
compare them with the corresponding MedicAI arrays under `preprocessed`.
Add `--preprocess` to the BraTS commands above to reproduce the masked case
comparison; upstream IDs `1, 2, 3` correspond to original IDs `2, 1, 4`.

## Synthetic Planner Boundaries

This CPU-only probe gives both planners the same synthetic fingerprint
for each trial: 40 cases, one MRI channel, three labels including background,
and a homogeneous DHW spacing and shape. No images are loaded. It sweeps
6, 8, 10, and 12 GiB reference planning budgets, then varies depth at 8 GiB
to cross the cascade threshold. Changes in the 3D patch/batch or low-resolution
decision are refined from the coarse brackets to
adjacent budget ticks (0.125 GiB) or depth voxels. The report retains the
inputs and both outputs at each endpoint. This is not exhaustive: a coarse
interval can hide a transition if its endpoints agree.

```bash
KERAS_BACKEND=torch python -m benchmarks.trainer_benchmark.nnunet.nnunet_planner_boundaries \
  --preset plain --output tmp/nnunet_planner_boundaries/plain.json
KERAS_BACKEND=torch python -m benchmarks.trainer_benchmark.nnunet.nnunet_planner_boundaries \
  --preset resenc_m --output tmp/nnunet_planner_boundaries/resenc_m.json
```

Use an environment with both MedicAI and upstream installed. The benchmark
assigns a new upstream plan name to every trial: otherwise upstream may
preserve a previously saved low-resolution configuration when rerunning a
scenario that no longer selects it. It uses the planners' native activation
estimates, not measured free VRAM. It records the initial full-resolution
coverage and any attempted low-resolution candidate, including candidates
that fail the 2x volume-reduction gate and do not appear in the final plan.

For both presets, both planners crossed the cascade gates at the same
depths at 8 GiB. The presets themselves did not always use the same
transition depths:

| Preset | Profile | Start trying low resolution | Start retaining low resolution |
| --- | --- | --- | --- |
| Plain | Isotropic, 256 x 256 in-plane at 1 mm | Depth 150 to 151 | Depth 238 to 239 |
| Plain | Thick slice, 320 x 320 in-plane at 5 x 0.8 x 0.8 mm | Depth 67 to 68 | Depth 122 to 123 |
| ResEnc M | Isotropic | Depth 150 to 151 | Depth 238 to 239 |
| ResEnc M | Thick slice | Depth 53 to 54 | Depth 110 to 111 |

At the isotropic `192 x 256 x 256` budget probe, both picked a
`112 x 160 x 160` patch at 10 GiB and `128 x 160 x 160` at
10.25 GiB. At the intermediate 10.125 GiB tick, upstream switched first:
its larger patch covered 26.04% of the median grid, skipping low-resolution
search. MedicAI's smaller patch covered 22.79% and triggered a candidate
that was then discarded. Both final plans omitted the cascade. On the
thick-slice `56 x 320 x 320` fixture at 8 GiB, both picked a
`320 x 320` 2D patch but used batches of 31 (MedicAI) and 32 (upstream).
ResEnc M exhibited the same isotropic patch transition one budget tick
later: upstream switched at 10.25 GiB and MedicAI at 10.375 GiB.

The proxy difference on these exact patches was verified directly. The
MedicAI proxy counts auxiliary deep-supervision projections; upstream's
planning estimate constructs the stock model without deep supervision and
counts only its final projection. For `128 x 160 x 160`, the respective
counts are 708,898,400 and 707,494,400, on opposite sides of the 708,750,000
per-patch limit at 10.125 GiB. For `320 x 320` the counts were 32,435,100 and
32,332,800; the same batch budget rounds to 31 and 32 respectively. These
are activation element counts, not measured VRAM, and do not imply a
difference in whether the trained models use deep supervision.

### Final-Head Planning Estimate

Append `--compare-final-head-estimate` and use a separate output path to
compare two MedicAI planning estimates against upstream on every sampled
input. The extra estimate subtracts only the auxiliary segmentation
projections from MedicAI's activation count. The sweep includes the
original estimate when finding transitions, so the previous mismatches
are still sampled. It compares the resulting plans, not peak memory.
The experiment does not change production planning, deep supervision
in the returned networks, or the training recipe.

Both local CPU sweeps completed against upstream 2.8.1:

| Preset | Sweep entries | Plan mismatches: current estimate | Plan mismatches: final-head estimate |
| --- | ---: | ---: | ---: |
| Plain | 69 | 24 | 0 |
| ResEnc M | 68 | 7 | 0 |

The compared fields included target spacing, patch and batch sizes, topology,
and whether low-resolution planning was attempted, discarded, or retained.
The extra estimate also removed the one extra low-resolution attempt in
each preset.

At the plain 10.125 GiB threshold, the adjusted estimate selected
`128 x 160 x 160` and skipped the low-resolution search just like upstream.
On the thick-slice 8 GiB fixture, the `320 x 320` 2D patch advanced from
batch 31 to 32. Matching these decisions does not certify runtime memory:
training still computes the auxiliary heads, and even a small estimate
change can admit a substantially larger patch when divisibility jumps.

### Boundary Fit Capacity

Run the four arms of `nnunet_planner_fit_memory.py` in separate processes on
one GPU. The plain 2D pair uses a `320 x 320` patch with batch 31 or 32; the
plain 3D pair uses `112 x 160 x 160` or `128 x 160 x 160`, both with batch
2. Both arms of each pair crop the same deterministic synthetic input and
use the unmodified trainer, optimizer, native decoder and deep-supervision
targets. No raw-data I/O, augmentation or Grain prefetching is timed.

```bash
for arm in 2d_current 2d_final_head 3d_current 3d_final_head; do
  KERAS_BACKEND=jax CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    python -m benchmarks.trainer_benchmark.nnunet.nnunet_planner_fit_memory "$arm" \
    --output "tmp/nnunet_planner_fit_memory/$arm.json"
done
```

This reports mixed-float16, compiled Keras training steps, with warm-step
timing separated from model setup, first compilation/step, and warmup.
NVML samples GPU 0 at 20 ms and reports device-wide usage, not an allocator
high-water mark; leave the device otherwise idle. Compare peak sampled
memory, including first-step headroom, and check the actual optimizer update
count so loss scaling cannot silently turn a run into a forward-only pass.
An OOM report includes the last stage reached. For a small functional CPU
check only, use `--device cpu --smoke --warmup 1 --steps 2`.

The four arms completed on one 15 GiB Tesla T4 with Keras 3.16.0, JAX
0.12.1, mixed float16, and the native decoder. Both input hashes matched
within their pairs. Each arm completed eight optimizer updates at finite
loss after three warmup steps, including the auxiliary losses.

| Plan | Patch | Batch | First-step peak VRAM | Steady peak VRAM | Median steady step |
| --- | --- | ---: | ---: | ---: | ---: |
| 2D current | 320 x 320 | 31 | 8.57 GiB | 8.57 GiB | 0.423 s |
| 2D final-head estimate | 320 x 320 | 32 | 9.07 GiB | 9.07 GiB | 0.425 s |
| 3D current | 112 x 160 x 160 | 2 | 11.49 GiB | 11.49 GiB | 1.562 s |
| 3D final-head estimate | 128 x 160 x 160 | 2 | 11.49 GiB | 11.49 GiB | 1.792 s |

The 2D change cost an extra 0.50 GiB of sampled device memory with little
change in time per step. The 3D change processed 14.3% more voxels per
batch in 14.7% more time. Equal sampled device use does not mean equal
live allocations: the device usage reached its sampled peak on the first
step and stayed there through training. The adjusted 3D arm left 3.51 GiB
of sampled headroom on this T4. Reference planning budgets are not
physical memory guarantees; for example, the 8 GiB 2D reference yielded
9.07 GiB of measured device usage. This checks resident training capacity
only. Profile loader/augmentation memory in a full fit before changing
production defaults.

### Boundary Full Fit

`nnunet_planner_full_fit.py` prepares four deterministic 3D MRI-like
volumes per profile. The 2D profile samples slices from volumes, not native
2D input. One production-preprocessed cache is shared by both members of
each pair. Reference shapes and planned patch/batch/topology are the same
as in the resident experiment; the synthetic cohort is smaller than the
40-case planning fingerprint and is not used to reselect patch or batch.
Each arm has a separate plan and training output directory.

```bash
KERAS_BACKEND=jax JAX_PLATFORMS=cpu python -m \
  benchmarks.trainer_benchmark.nnunet.nnunet_planner_full_fit prepare 3d_current \
  --device cpu --work tmp/boundary-full-fit --output tmp/boundary-3d-prep.json
for arm in 3d_current 3d_final_head; do
  for stage in loader fit; do
    KERAS_BACKEND=jax CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
      python -m benchmarks.trainer_benchmark.nnunet.nnunet_planner_full_fit "$stage" "$arm" \
      --work tmp/boundary-full-fit --output "tmp/${arm}_${stage}.json"
  done
done
```

Repeat with `2d_current` and `2d_final_head` for the slice-based profile.
Use a fresh work directory for different inputs. Loader-only and fit phases
run in separate processes. The default probe uses four Grain threads,
the full seven-stage intensity recipe, eight training and two validation
batches per epoch for three epochs, and mixed float16 Keras JIT on the GPU
fit. It reports loader-only host RSS separately from combined fit RSS and
GPU memory, as well as batch counts, optimizer updates, and warm epoch
times including validation. The two RSS peaks are not additive.

All ten phases completed on one 15 GiB Tesla T4 with Keras 3.16.0 and JAX
0.12.1. The four cache hashes matched between the loader and fit arms in
each configuration. All four fits recorded the seven intensity stages,
completed 24 optimizer updates, and had finite training and validation
losses for all three epochs.

| Plan | Patch | Batch | Peak loader-only RSS | Peak fit RSS | Peak fit VRAM | Median warm epoch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2D current | 320 x 320 | 31 | 2.30 GiB | 5.11 GiB | 8.58 GiB | 4.83 s |
| 2D final-head estimate | 320 x 320 | 32 | 2.37 GiB | 5.16 GiB | 9.56 GiB | 4.69 s |
| 3D current | 112 x 160 x 160 | 2 | 4.85 GiB | 6.66 GiB | 11.50 GiB | 16.66 s |
| 3D final-head estimate | 128 x 160 x 160 | 2 | 5.14 GiB | 6.65 GiB | 11.50 GiB | 17.99 s |

The larger 2D batch used 0.98 GiB more sampled device memory, leaving
5.44 GiB on this GPU. Its warm epoch was slightly shorter, but two warm
epochs per arm are not enough to establish a speed difference. The larger
3D patch processed 14.3% more voxels per batch in 8.0% more warm epoch
time, including validation. It increased loader-only peak RSS by 0.29 GiB,
while both fits reached the same sampled GPU peak and had about 3.50 GiB
of sampled device headroom. Identical NVML peaks do not establish identical
allocator peaks. The warm timings exclude the first epoch.

This verifies full-fit capacity for the tested plain-planner synthetic
profiles with four Grain threads and deep supervision. Keep the production
estimate unchanged while extending the comparison to real native 2D and
anisotropic 3D inputs, ResEnc plans, and tighter memory limits.

### Real-Data Capacity Checks

`nnunet_real_planner_memory.py` sweeps both estimates from 4 to 14 GiB in
0.125 GiB steps on a fixed fingerprint. Use `--acdc-report` to replay the
saved paired ACDC fingerprint without loading scans, or `--fingerprint` to
replay another MedicAI fingerprint. `--prepare acdc` stages the same
patient-grouped ED/ES volumes as the paired benchmark; `--prepare drive`
uses all 20 labeled native RGB training images without resizing. Both take
`--dataset-root`, `--work`, and `--output`.

The local ACDC fingerprint contained 30 frames with a median cropped DHW
shape of `9 x 256 x 216` and median spacing `10.0 x 1.48 x 1.48 mm`.
Neither estimate changed the 3D full-resolution patch, batch or cascade
choice in the sampled range. At 8 GiB, both presets planned
`20 x 256 x 224`; plain used batch 2 and ResEnc M used batch 3.

DRIVE's median cropped shape was `584 x 565`. Both plain estimates picked
`640 x 640`, batch 2 at 8 GiB. With ResEnc M, the `512 x 512` patch stayed
fixed but the adjusted estimate increased batch 12 to 13 at 8 GiB. Thus
DRIVE gives a real native-2D memory boundary test without changing datasets.

Preparation writes one cache per dataset and fit-arm plans in separate
directories. Run each reported arm as `--fit-arm <arm> --work <path>
--output <report>` in a separate GPU process. ACDC needs only two default
capacity checks because neither estimate changed its workload. DRIVE tests
the plain baseline and both ResEnc M batches. Compare measured GPU use, fit
RSS, actual optimizer updates, and warm epoch timings before changing defaults.

The real-data capacity run on a 15 GiB T4 completed four fits; the larger
DRIVE ResEnc M batch failed. Each completed arm exercised the default
augmentation path and completed optimizer updates in both warm epochs.

| Dataset and plan | Patch | Batch | Peak sampled VRAM | Peak fit RSS | Median warm epoch |
| --- | --- | ---: | ---: | ---: | ---: |
| DRIVE plain | 640 x 640 | 2 | 4.58 GiB | 5.02 GiB | 3.59 s |
| DRIVE ResEnc M current | 512 x 512 | 12 | 11.54 GiB | 7.28 GiB | 15.04 s |
| DRIVE ResEnc M final-head estimate | 512 x 512 | 13 | OOM | Not recorded | Not recorded |
| ACDC plain | 20 x 256 x 224 | 2 | 8.57 GiB | 5.21 GiB | 6.37 s |
| ACDC ResEnc M | 20 x 256 x 224 | 3 | 11.52 GiB | 6.13 GiB | 11.62 s |

The failed arm reported a 7.05 GiB allocation request from a JAX `where`
executable, surfaced at epoch-end metric readback. That synchronization
point alone does not identify the failing high-level operation. Neither
ACDC arm crossed an estimate boundary. DRIVE demonstrates why a closer
planning match does not establish fit capacity: keep the production
activation estimate unchanged.

The native upstream 2.8.1 planner on the same 20 DRIVE training images
selected `640 x 640`, batch 2 for plain and `512 x 512`, batch 13 for
ResEnc M. The latter matches MedicAI's benchmark-only final-head estimate.
`nnunet_drive_upstream.py --plan-only` reproduces this comparison with
lossless PNG channels and masks and no resizing. Without `--plan-only`, it
uses the same five-fold split and runs three short native upstream ResEnc M
epochs on the planned batch. Upstream uses two softmax heads for this
binary task; MedicAI uses one sigmoid head. The fit comparison is about
capacity, not identical training math or segmentation accuracy.

Native upstream completed all three ResEnc M epochs at batch 13 on a 15 GiB
T4. Peak sampled GPU use was 12.08 GiB; the median warm epoch took 11.60 s
with eight training and two validation batches. The earlier MedicAI JAX
batch-12 fit peaked at 11.54 GiB and took 15.04 s per warm epoch, and its
batch-13 arm failed. This establishes that the upstream plan fits on the
tested GPU, not that the two runtimes allocate memory the same way. The
fits used separate sessions and native training paths. Keep the current
MedicAI planning estimate.

The follow-up `nnunet_drive_memory_stages.py` keeps the `512 x 512` patch
and deep supervision and compares batch 12 and 13. `prepare` builds the
shared DRIVE cache. `loader` reads real augmented training batches and
unaugmented validation batches, then freezes one of each. The `train`,
`validation`, and `train_then_validation` stages consume these snapshots
without a Grain iterator. The combined stage keeps the compiled model and
optimizer state resident when switching to validation. Synchronize every
step and write the result, sampled memory, and active stage even if a CUDA
call raises. These are capacity probes; a passing isolated arm alone
does not reproduce asynchronous `fit()` behavior or prove that batch 13 fits.

All seven stages completed on one 15 GiB T4, including the batch-12
controls. The loader stages showed no increase over the 0.54 GiB device
baseline. The isolated batch-13 train and validation arms reused exactly
the same frozen batches as the combined arm. Each train arm completed eight
optimizer updates; validation completed two steps without updating weights.

| Workload | Peak sampled VRAM | Peak host RSS |
| --- | ---: | ---: |
| Batch 13 augmented loader | 0.54 GiB | 4.17 GiB |
| Batch 13 train on frozen batch | 10.60 GiB | 3.67 GiB |
| Batch 13 validation alone | 4.57 GiB | 2.85 GiB |
| Batch 13 validation after training | 10.60 GiB | 3.71 GiB |
| Batch 12 validation after training | 10.60 GiB | 3.69 GiB |

No isolated stage reproduced the full `fit()` OOM at batch 13. The
diagnostic repeats a single frozen batch and synchronizes every model step;
it does not reproduce live Grain, Keras `fit()` scheduling, or the original
multi-epoch callback lifecycle. Keep batch 12 on this workload. If pursuing
the OOM, compare full `fit()` on frozen batches versus live Grain, then
change synchronization or callbacks one at a time.

The `nnunet_drive_fit_replay.py` follow-up captures the production fold's
full three-epoch stream (`freeze`): 24 augmented training batches and two
validation batches. The frozen arms verify the cache, split, and file
hashes before replaying them in order through a Grain `IterDataset` with
four readers. This keeps the Keras adapter, model, schedule, checkpointing,
and epoch lengths unchanged; the replay replaces live patch generation
with reads of the same configured input sequence. It can change loader
timing, so differences are not proof of a GPU allocation inside augmentation.

Run `live`, `frozen`, `live_sync`, and `frozen_sync` for batch 13 in fresh
processes, plus a batch-12 `live` control. The sync arms read the scalar
loss after each training and validation batch; the other arms do not add
this synchronization. Each report records the last callback stage,
completed epochs and updates, and sampled memory even if a CUDA call raises.
The reported event locates where the failure surfaced, which need not be
where an asynchronous allocation was requested.

The first full-fit run reproduced the 7.05 GiB allocation failure in both
live batch-13 arms. With no added synchronization the error surfaced in
epoch-end callbacks. With synchronization it surfaced on the first training
batch in the compiled train step, before validation. The live batch-12
control completed all three epochs (22 optimizer updates, 11.54 GiB sampled
peak VRAM). The initial frozen arms stopped before training because the
replay guard compared validation list order rather than membership.

After correcting the guard, both batch-13 frozen replays reproduced the
7.05 GiB allocation failure on one T4, with 8.56 GiB of sampled peak VRAM.
Neither completed an epoch. As with live loading, the asynchronous arm
surfaced the failure during epoch-end callbacks, and the synchronized arm
surfaced it on the first training batch in `jit_train_step`. Live patch
sampling and augmentation are not required to trigger the failure. Frozen
replay still uses the Grain adapter, so it does not isolate host-to-device
staging or distinguish exact training-step allocations from other buffers
already resident during `fit()`.

To investigate in parallel, run `live_sync --epochs 1 --steps 3
--validation-steps 1` in fresh processes: batch 12, batch 13, and batch 13
with each of `--no-model-jit` or `--serial-reader` separately.
`--no-model-jit` leaves augmentation JIT unchanged; `--serial-reader`
uses one Grain reader and a one-batch prefetch buffer. A passing variant is
diagnostic only if the short batch-13 control still reproduces the OOM.

On one 15 GiB T4, the short batch-12 control completed three training
batches, one validation batch, and one optimizer update. All batch-13 arms
failed on the first training batch:

| Live fit arm | Outcome | Peak sampled VRAM |
| --- | --- | ---: |
| Batch 12 control | Complete | 11.52 GiB |
| Batch 13 control | OOM in compiled train step; requested 7.05 GiB | 8.56 GiB |
| Batch 13, model JIT off | OOM while profiling `Conv2D` configurations | 11.48 GiB |
| Batch 13, one Grain reader and one prefetched batch | Same 7.05 GiB request as control | 8.56 GiB |

Lowering Grain prefetch reduced peak host RSS from 5.02 to 4.36 GiB without
changing the GPU failure. Disabling model-step JIT changed the point of
failure, not the outcome. Sampled peaks exclude the failed allocations.
Keep batch 12 for this workload. To isolate the remaining fit/step
difference, compare `fit()` on a single frozen host-array batch with
`train_on_batch()` on the same arrays and model setup, without Grain in
either arm.

The two DRIVE fit probes used Keras 3.16.0. Retest the short live batch-12
and batch-13 arms with Keras Nightly and the same JAX and workload settings.
Separately, `benchmarks.trainer_benchmark.unet_grain_fit` runs a regular
ResNet18-backed MedicAI UNet with synthetic RGB patches, Grain, and
mixed-FP16 SGD at the same `512 x 512` patch and batch sizes. Compare
TensorFlow, JAX, and Torch with model JIT disabled, plus JAX with model
JIT enabled. The regular UNet has a different topology, a single output,
and no nnU-Net augmentation; a pass does not prove the ResEnc M fit should fit.

The matched DRIVE run with Keras Nightly `3.17.0.dev2026122904` and JAX
`0.12.1` used the same preprocessed cache as the stable run. Batch 12
passed (11.52 GiB sampled peak), and batch 13 failed on the first step
with the same 7.05 GiB allocation request in `jit_train_step`.

All eight plain UNet arms on a single 15 GiB T4 completed three optimizer
updates. They used Keras `3.16.0`, Grain `0.2.18`, and the same
14.34-million-parameter model. Values are sampled device usage in GiB,
including allocator reservations:

| Backend | Model JIT | Batch 12 | Batch 13 |
| --- | --- | ---: | ---: |
| TensorFlow 2.21.0 | Off | 4.57 | 8.57 |
| Torch 2.11.0+cu130 | Off | 6.96 | 7.49 |
| JAX 0.12.1 | Off | 11.49 | 11.49 |
| JAX 0.12.1 | On | 4.57 | 7.07 |

Grain and the input dimensions are not sufficient to reproduce the OOM.
This is not a cross-backend test of the original ResEnc M graph, loss,
deep-supervision targets, or full fit lifecycle. The short runs are
capacity checks, not throughput comparisons. Keep DRIVE ResEnc M at
batch 12.

### Two-Device DRIVE Fit

The JAX data-parallel comparison reused the same native DRIVE ResEnc M
plan (`512 x 512`, planned batch 12) and byte-identical preprocessed cache
on one or two 15 GiB T4s. Each arm completed three epochs of eight
training and two validation batches. All four distribution tests passed
on the same two GPUs, including exact recovery of model and optimizer
state in the separate synthetic native-2D integration test.

| Devices and batch | Median warm epoch | Median warm training patches/s | Peak sampled VRAM per GPU | Peak host RSS |
| --- | ---: | ---: | ---: | ---: |
| One T4, batch 12 | 17.37 s | 6.36 | 11.54 GiB | 7.18 GiB |
| Two T4s, global batch 12 (`6 + 6`) | 14.20 s | 8.41 | 8.70 / 8.69 GiB | 7.74 GiB |
| Two T4s, global batch 24 (`12 + 12`) | 16.41 s | 12.71 | 11.63 / 11.62 GiB | 9.57 GiB |

Patch throughput divides the number of training patches by elapsed
epoch time, including validation. The first epoch is excluded. Fixed
global batch reached a similar final patch validation loss (1.13029
versus 1.13011 on one GPU), with 22 optimizer updates in both arms.
Per-device scaling doubled throughput on this short sample while
processing twice as many patches per epoch; its 23 updates and larger
batch are a different training recipe, not a time-to-quality comparison.
Final foreground Dice on sampled validation patches was 0.4095 on one
GPU, 0.4098 with fixed global batch on two GPUs, and 0.4143 with global
batch 24. The short run did not measure full-image validation Dice.

Training and validation each used four Grain reader threads per host,
not per GPU. The initial run did not isolate input wait or batch
production from epoch time. The follow-up profiles both, including native
2D batch augmentation, and compares two, four, and eight training reader
threads at global batch 24. These timings can overlap; producer time,
consumer wait, and device transfer submission time are not additive.

#### Warm Loader Profile

The follow-up ran four epochs of 16 training and two validation batches
per arm, measuring epochs three and four. The host exposed four logical
CPUs. Validation used four Grain readers throughout; both streams used a
prefetch buffer setting of 500. All five distribution tests passed on
two T4s, including exact model and optimizer restoration in both native
2D and native 3D.

| Devices / global batch | Training readers | Warm epoch | Training patches/s | Final patch validation Dice | Input wait p95 / max | Peak host RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One T4 / 12 | 4 | 16.02 s | 11.99 | 0.6990 | 16.98 / 27.80 ms | 8.86 GiB |
| Two T4s / 12 | 4 | 11.45 s | 16.76 | 0.6985 | 22.42 / 39.09 ms | 9.42 GiB |
| Two T4s / 24 | 2 | 18.68 s | 20.56 | 0.7106 | 24.74 / 38.91 ms | 12.89 GiB |
| Two T4s / 24 | 4 | 18.02 s | 21.31 | 0.7099 | 26.05 / 40.91 ms | 13.34 GiB |
| Two T4s / 24 | 8 | 17.86 s | 21.51 | 0.7114 | 21.03 / 29.65 ms | 15.75 GiB |

At batch 24 with four readers, Grain's adapter wait peaked at 1.55 ms
across 31 observed adapter reads. The broader Keras input timing includes
device-staging submission and totaled 0.45 s across 32 training steps and
about 29 s of training wall time. Batch production itself peaked at
6.77 s in a worker but overlapped training. It did not translate to a
6.77 s training stall. These host timers do not isolate GPU compute or
collective communication. The warm training portion averaged 8.41 s at
global batch 12 and 14.49 s at global batch 24 with four readers, accounting
for most of the epoch difference.

Eight readers added about 1% throughput over four, with 2.41 GiB more
peak process RSS. That does not justify increasing the default for this
workload. Batch 24 processed twice as many patches per epoch as batch 12;
the slightly higher patch Dice does not establish a time-to-quality gain.
A fixed patch-budget fit (16 steps at batch 12 versus eight at batch 24)
would directly test the wall-time tradeoff, but runs fewer optimizer
updates at batch 24 and should still report held-out Dice separately.

#### GPU Scaling Controls

Match 192 training and 24 validation patches per epoch: 16 training and
two validation steps at batch 12, or eight training and one validation
step at batch 24. Also measure batch 24 at 16 steps to compare equal
optimizer-step budgets. Keep four Grain readers for each stream.

The benchmark samples NVML utilization on each T4 during warm training,
validation, and epoch-end work. It also times weight checkpoint writes
inside epoch-end work. GPU utilization is sampled device activity, not
occupancy or a breakdown by kernel; memory activity is not VRAM usage.
After the live fit, a separate control replays an already device-staged
batch through the same compiled training step, using copied fit state and
no loader or per-step input copies. The control still includes the loss,
metrics, optimizer, host dispatch, and any cross-device synchronization;
it does not time communication on its own.

Each arm completed four epochs. The table reports warm median wall times
from epochs three and four, with mean per-device utilization during the
training phase. The resident control ran separately after the live fit.

| T4s / global batch / steps | Training / validation patches | Training + validation | Full epoch | Weight save | Training GPU activity | Resident step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / 12 / 16 | 192 / 24 | 12.31 s | 15.15 s | 2.57 s | 96.4% | 708 ms |
| 2 / 12 / 16 | 192 / 24 | 8.89 s | 11.68 s | 2.50 s | 94.4% / 93.3% | 499 ms |
| 2 / 24 / 16 | 384 / 48 | 13.90 s | 16.67 s | 2.53 s | 94.8% / 95.6% | 770 ms |
| 2 / 24 / 8 | 192 / 24 | 7.15 s | 9.96 s | 2.60 s | 94.5% / 93.7% | Not repeated |

At equal patch counts, batch 24 cut training plus validation time by 42%
and full epoch time by 34% (1.52x throughput). The one weight save per
epoch continued to take about 2.5-2.6 s, roughly a quarter of the fastest
epoch. In the matched-patch batch-24 arm, Grain adapter wait peaked at
1.73 ms, and Keras input wait including staging submission totaled 0.25 s
across two warm epochs.

With the same 12 patches per GPU and already-staged inputs, the resident
batch-24 step still took about 62 ms (8.7%) more than the single-GPU step.
This remaining difference is in the compiled step and its dispatch or
synchronization, not a Grain wait or per-step input transfer. Both GPUs
were comparably busy; utilization alone cannot separate collective
communication, kernel execution, and other synchronization.

Final sampled validation Dice was 0.699, 0.700, 0.710, and 0.462 in table
order. The equal-patch batch-24 arm applied only 31 updates over the run,
versus 62 in each batch-12 arm. This compares throughput, not time to
equivalent validation quality. A longer run scored on the same held-out
images is needed for that comparison.

#### Resident CUDA Trace

Nsight Systems captured 12 warmed resident updates per arm on the same
two T4s, linked through a PCIe host bridge (`PHB`). A second trial on
each arm ran outside the capture. The resident control reuses the
compiled Keras step and has no per-step loader or input placement.

| T4s / global batch | Patches per GPU | Step outside capture | NCCL kernels per GPU per step | NCCL active without other kernels, per step (GPU 0 / 1) |
| --- | ---: | ---: | ---: | ---: |
| 1 / 12 | 12 | 682 ms | 0 | 0 ms / n/a |
| 2 / 12 | 6 | 487 ms | 18 | 60 / 36 ms |
| 2 / 24 | 12 | 911 ms | 17 | 203 / 38 ms |

At fixed global batch 12, resident step time fell 28.6%. The sum of
named NCCL kernel time without overlap is not the collective's causal
cost: it can include time waiting for the peer. In the batch-24 capture,
GPU 0 spent much longer in NCCL while GPU 1 spent longer in other
kernels, yet the two kernel streams spanned about 892 ms per step each.
The capture does not separate transfer from peer wait or prove a Keras
regression. The 140M-parameter model uses instance normalization, not
batch normalization, so synchronized BatchNorm is not an explanation.

Re-exporting the same captures to SQLite matched all 216 NCCL kernel
pairs at global batch 12 and all 204 at global batch 24 by repeated name
and launch order. All pairs overlapped across devices. The following
means are per training step and exclude overlap with other kernels on
the same GPU.

| T4s / local batch | Pre-peer activity (GPU 0 / 1) | Joint NCCL activity (GPU 0 / 1) |
| --- | ---: | ---: |
| 2 / 6 | 24.57 / 0.26 ms | 35.58 / 35.58 ms |
| 2 / 12 | 165.95 / 0.43 ms | 36.83 / 36.82 ms |

Joint activity changed little. The much longer NCCL interval on GPU 0
at batch 24 was mostly time running before GPU 1 entered the matching
kernel. Kernel timing does not establish why GPU 1 arrived later or
separate transfer from reduction and protocol overhead. The next
isolating control is resident batch 6 on each T4 separately. Halving the
single-T4 batch-12 time assumes linear compute scaling, which this
comparison did not measure.

The solo-batch follow-up freezes one real augmented batch, runs both
six-patch halves and the full batch on each physical T4, and then
compares against the sharded full batch in both device orders. It uses
the same compiled model and warm resident replay throughout, with no
loader or input placement inside the timer. Comparing the sharded step
with the slower of its two matched solo halves measures the difference
above the solo kernel-shape baseline; it does not isolate NCCL from
concurrent execution or other distributed runtime costs.

All eight measurements used the same checksummed batch and model. Each
reported time is the median of two warmed 12-step trials; every timed
step applied an optimizer update.

| Physical T4 | Solo first 6 | Solo second 6 | Solo full 12 |
| --- | ---: | ---: | ---: |
| 0 | 500 ms | 554 ms | 881 ms |
| 1 | 511 ms | 477 ms | 824 ms |

Solo batch 6 took 14-26% more time than half the measured batch-12 time
on the same card. The sharded `6 + 6` step took 545 ms with device order
`0,1` and 510 ms with `1,0`. The corresponding slower matched solo
halves took 500 and 554 ms, yielding differences of +45 and -44 ms.
These separately warmed runs establish a smaller-batch efficiency
loss, not a stable distribution penalty or a card that is always slower.
Repeat the order crossover with concurrent independent solo steps if
isolating that penalty is needed.

For the longer fixed-batch quality run below, the warm training phase
alone took 130.13 s on one T4 and 90.05 s on two (30.8% less). Epoch-end
work took 111.88 s and 110.84 s respectively, including roughly 84-85 s
of recovery callbacks in each arm. That nearly fixed cost explains why
the whole warm fit improved less than either the training phase or the
resident step. Do not estimate a per-step time from the full-fit ratio.

#### Recovery Cost And Held-Out Dice

The GPU scaling controls used `resume=False`. Their one weight save per
epoch was the best-model checkpoint, not `BackupAndRestore`. To profile
recovery, pair one- and two-GPU fits at global batch 12 with recovery on
and off, holding the patch budget and schedule fixed. Record bytes and
write time separately for best-model, periodic, and recovery checkpoints.
The recovery callback timer includes the recovery weight write; the two
timings should not be added.

Run 12 epochs of 192 training and 24 validation patches; also include a
two-GPU batch-24 recovery arm. Copy the existing recovery files at epochs
4, 8, and 12, then score the same held-out images without TTA after fit.
The Dice curve reports elapsed fit time including compilation and normal
checkpoints, but excludes evaluation and benchmark-only snapshot copy
time. The equal-patch batch-24 arm still makes fewer optimizer updates.

All five workloads completed with matched patch budgets. Recovery added
roughly eight seconds per epoch, including its weight-file write, without
materially changing the training or validation phases.

| T4s / global batch | Warm epoch without recovery | Warm epoch with recovery | Recovery callback | Best-model save with recovery |
| --- | ---: | ---: | ---: | ---: |
| 1 / 12 | 16.22 s | 24.42 s | 8.08 s | 2.43 s |
| 2 / 12 | 12.06 s | 20.47 s | 8.27 s | 2.39 s |
| 2 / 24 | Not run | 19.45 s | 8.57 s | 2.52 s |

Both save paths reported `1,681,479,808` bytes per file (1.57 GiB).
The median recovery weight write itself was 7.77 s on one GPU and
8.21 s on two at batch 12. The timing does not isolate filesystem,
serialization, or device-to-host costs, and does not show a large
two-GPU-specific recovery penalty. A checkpoint-only benchmark using
identical model and optimizer state, alternating new-file and overwrite
writes, would isolate the save-path difference without retraining.

The save-only probe builds a fresh DRIVE ResEnc M model and initializes
the production optimizer slots. It alternates fresh-file and overwrite
writes of that unchanged state on one or two devices and reports the
file bytes alongside per-group HDF5 dataset count and storage bytes.
The timings are for Keras save calls, not explicit disk flush or
durability tests, and exclude the rest of the recovery callback.

The CPU-only save probe reproduced the gap on the same Kaggle scratch
filesystem with no GPU transfers or model updates. Each arm alternated
six fresh-file saves with six overwrites of the same state.

| JAX CPU devices | Median fresh-file save | Median overwrite | Bytes per file |
| --- | ---: | ---: | ---: |
| One | 2.67 s | 9.93 s | 1,681,479,808 |
| Two virtual devices | 2.74 s | 8.72 s | 1,681,479,808 |

The model had 140,015,591 parameters (560,062,364 logical bytes). Its
optimizer had 560,062,388 logical bytes but used 1,120,124,760 bytes in
the HDF5 optimizer group. A small local Keras 3.16.0 reproduction
confirmed that `LossScaleOptimizer` saves inner optimizer values both
in the wrapper's variable list and under `inner_optimizer`. This
explains the extra file payload, not the overwrite gap: both paths
serialized the same bytes. The measurements do not isolate HDF5 from
filesystem behavior. [Keras issue #24309](https://github.com/keras-team/keras/issues/24309)
reports the duplicate state in `.keras` archives, with a proposed fix in
[PR #24315](https://github.com/keras-team/keras/pull/24315). The `.weights.h5`
probe confirms the same duplication here. [Keras issue #24645](https://github.com/keras-team/keras/issues/24645)
reports a separate interrupted-metadata recovery failure. Its merged fix,
[PR #24651](https://github.com/keras-team/keras/pull/24651/files), also uses
fresh writes. It reconciles the two files in `on_train_begin`, after MedicAI
has read the epoch to position Grain. With Keras nightly
`3.17.0.dev2026123004`, a simulated interruption between the two renames
left committed epoch 1 metadata, epoch 2 weights, and pending epoch 2
metadata. MedicAI read 1 for Grain before `fit`; Keras then recovered
epoch 2 in `on_train_begin`. Upgrading Keras alone does not cover this
ordering case. No Keras issue specifically reporting the overwrite
slowdown was found.

The benchmark-only `--atomic-recovery` arm writes a fresh staging file
beside the backup directory, records the completed epoch in that HDF5
file, then replaces the committed file. No half-written checkpoint can
be discovered as a completed epoch. Fault injection and an interrupted
2D/3D Grain fit exercise the prototype without changing production.
This is single-writer process-interruption recovery on a local
filesystem, not mid-epoch resume or power-loss durability.

The CPU follow-up measured six writes per path with Keras 3.16.0 and
the same DRIVE model and optimizer state. The order rotated each trial.

| JAX CPU devices | Median fresh-file write | Median overwrite | Median atomic recovery |
| --- | ---: | ---: | ---: |
| One | 1.84 s | 7.43 s | 7.44 s |
| Two virtual devices | 1.83 s | 7.40 s | 9.32 s |

The atomic files added 96 bytes for the epoch attribute and kept the
same per-group tensor counts and storage bytes. Atomic publication did
not speed up the recovery save in either arm. The fresh-file timer
excluded the final rename, while the atomic timer included the HDF5
reopen, attribute write and close, and replacement. These timings
don't isolate which operation accounts for the difference. Keep the
production callback unchanged and time those stages separately against
a fresh write with a timed replacement before drawing a speed conclusion.

| T4s / global batch, recovery on | Epoch 4 Dice / fit time | Epoch 8 Dice / fit time | Epoch 12 Dice / fit time | Applied updates |
| --- | ---: | ---: | ---: | ---: |
| 1 / 12 | 0.7054 / 249 s | 0.7362 / 346 s | 0.7414 / 448 s | 188 |
| 2 / 12 | 0.7051 / 222 s | 0.7359 / 306 s | 0.7413 / 384 s | 188 |
| 2 / 24 | 0.4819 / 238 s | 0.6960 / 318 s | 0.7194 / 394 s | 94 |

The fixed global batch reached nearly the same held-out Dice about
64 s earlier on two GPUs by epoch 12. Batch 24 saved some warm epoch
time but did not reach that Dice in the matched-patch run, which applied
half as many updates. These are the sampled snapshots of one fold, not
an interpolated estimate of time to a target Dice.

The first measured snapshot at or above 0.74 Dice took 448.37 s on one
T4 and 384.36 s on two, a 64.01 s (14.3%) wall-time saving. Summed warm
epochs 3-12 took 249.05 s and 205.78 s respectively, a 17.4% saving. Both
arms applied 188 updates by epoch 12. These are checkpoint times for
one held-out fold of four images, not exact threshold-crossing times.
The follow-up keeps global batch 12 and scores epochs 2, 4, 6, 8, 10,
and 12 on two folds. It reports the first measured crossing per fold
without treating a missed threshold or a higher patch throughput as
evidence of faster training to the same quality.

The more frequent scoring completed both fold-0 arms. Its summary
initially stopped because the validation case IDs had different list
orders, despite both checkpoints scoring the same four images. The
comparison now checks validation membership while keeping the other
fit and cache checks. The follow-up reused the two completed fold-0
reports and trained fold 1 on a separate, disjoint four-image holdout.

| Fold 0 Dice target | First measured one-T4 checkpoint | First measured two-T4 checkpoint | Two-T4 time saved |
| --- | ---: | ---: | ---: |
| 0.70 | Epoch 4 / 253.06 s | Epoch 6 / 271.15 s | -18.10 s |
| 0.72 | Epoch 6 / 305.59 s | Epoch 6 / 271.15 s | 34.44 s |
| 0.73 | Epoch 6 / 305.59 s | Epoch 8 / 314.65 s | -9.05 s |
| 0.74 | Epoch 10 / 413.05 s | Epoch 12 / 406.31 s | 6.75 s |

At epoch 12, both arms applied 188 optimizer updates. The two-T4 arm
took 406.31 s versus 468.19 s (13.2% less), with Dice 0.74161 versus
0.74265. The same-epoch speedup is not the time-to-target result:
the one-T4 arm first cleared 0.74 at epoch 10 and the two-T4 arm
first cleared it at epoch 12. No timing is interpolated between saves.

| Held-out fold | First measured Dice >= 0.74, one / two T4s | Time saved to target | Epoch 12 fit, one / two T4s | Epoch 12 Dice, one / two T4s |
| --- | ---: | ---: | ---: | ---: |
| 0 | 413.05 / 406.31 s | 6.75 s (1.6%) | 468.19 / 406.31 s | 0.74265 / 0.74161 |
| 1 | 250.80 / 218.85 s | 31.96 s (12.7%) | 458.03 / 386.18 s | 0.77664 / 0.77622 |

Both fold-1 arms first exceeded the target at epoch 4, scoring 0.75817
and 0.75924. Both folds used a fixed global batch of 12 and both arms
applied 188 updates by epoch 12. Two T4s reduced epoch-12 fit time by
13.2-15.7% and warm training-phase time (excluding validation and
checkpoint work) by 30.3-32.4%. The first-measured threshold gain depends
on the fold and checkpoint cadence. These are fixed-global-batch results,
not a benchmark of the new per-device default (global batch 24 on two
T4s for this plan).
