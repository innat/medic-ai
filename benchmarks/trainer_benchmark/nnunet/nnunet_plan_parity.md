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
