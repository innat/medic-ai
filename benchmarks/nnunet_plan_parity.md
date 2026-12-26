# nnU-Net Planner And Augmentation Parity

This audit used upstream nnU-Net `2.8.1` from the local source tree and
MedicAI's default planner on ten BraTS2020 cases (`_001` through `_010`) and
three MSD Task05 prostate cases (`_00` through `_02`). It replans
from the manifests, not from the reduced networks used in the resume smoke
tests. The upstream fingerprint uses a bounded foreground intensity sample;
the comparison does not cover intensity statistics or augmentation outputs.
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

## Augmentation On The Same Patch

| Cases | Target patch | Mode | Upstream sampled window | MedicAI sampled window |
| --- | --- | --- | --- | --- |
| BraTS | `128 x 128 x 128` | 3D, ±30° | `205 x 205 x 205` | `246 x 246 x 246` |
| Prostate | `16 x 128 x 128` | Dummy-2D, ±180° in-plane | `16 x 150 x 150` | `16 x 180 x 180` |

Both enable all three mirror axes, use rotation and scaling gates of `0.2`,
use a scale range of `(0.7, 1.4)`, and leave elastic deformation disabled.
The seven image-stage probabilities and their order also match when
MedicAI's intensity recipe is enabled. Upstream enables that recipe by
default; MedicAI still requires `intensity_augmentation=True`.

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
  python -m benchmarks.nnunet_plan_parity upstream \
  --brats-root path/to/BraTS2020 --cases 10 --work-dir path/to/audit --matched-patch 128 128 128
KERAS_BACKEND=jax JAX_PLATFORMS=cpu python -m benchmarks.nnunet_plan_parity medicai \
  --brats-root path/to/BraTS2020 --cases 10 --work-dir path/to/audit --matched-patch 128 128 128
```

For prostate, replace the BraTS arguments with `--manifest path/to/manifest.json`
and use `--matched-patch 16 128 128`. The upstream
BraTS run converts only the labels to upstream IDs in the audit workspace;
the MRI volumes are referenced directly and the original labels are unchanged.
