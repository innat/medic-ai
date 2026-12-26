# nnU-Net Planner And Augmentation Parity

This audit used upstream nnU-Net `2.8.1` from the local source tree and
MedicAI's default planner on the same three BraTS2020 cases (`_001` through
`_003`) and three MSD Task05 prostate cases (`_00` through `_02`). It replans
from the manifests, not from the reduced networks used in the resume smoke
tests. The upstream fingerprint uses a bounded foreground intensity sample;
the comparison does not cover intensity statistics or augmentation outputs.
No training, inference, or timing comparison was run.

## Native Plans

Patch dimensions below are in planned spatial order. The number in
parentheses is the planned batch size.

| Cases | Configuration | Upstream patch (batch) | MedicAI patch (batch) |
| --- | --- | --- | --- |
| BraTS | `2d` | `192 x 160` (15) | `160 x 128` (23) |
| BraTS | `3d_fullres` | `128 x 160 x 112` (2) | `128 x 128 x 128` (2) |
| Prostate | `2d` | `320 x 320` (3) | `320 x 256` (4) |
| Prostate | `3d_fullres` | `20 x 320 x 256` (2) | `20 x 320 x 256` (2) |

Both planners used identity transpose in reader order and the same target
spacing: `(1, 1, 1)` mm for BraTS and approximately `(3.6, 0.625, 0.625)` mm
for prostate. Neither selected a low-resolution configuration or cascade on
these subsets. The prostate 3D strides and kernels matched after excluding
upstream's identity stem stride. The last BraTS 3D downsampling stride was
`(2, 2, 1)` upstream and `(2, 2, 2)` in MedicAI. Patch equality is not a sign-off
criterion by itself.

The normalization mismatch was on **BraTS**. Both fingerprints recorded a
median retained crop fraction of `0.358`. Upstream enables masked Z-score
normalization below `0.75`; MedicAI requires a fraction below `0.25`. Upstream
therefore masks all four BraTS MRI channels while MedicAI masks none. Both
leave the prostate modalities unmasked. Upstream also measures the crop from
all modalities, whereas MedicAI's 3D fingerprint uses the first modality.
That accounts for the one-voxel difference in the prostate median crop
(`20 x 320 x 320` versus `20 x 320 x 319`). MedicAI preprocessing already crops
using the combined modalities, so its fingerprint and preprocessing can
disagree about the extent of the same case.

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

**Next:** align 3D fingerprint cropping with preprocessing, then match the
masked-normalization cutoff for applicable channels. Add fixtures around the
cutoff and for modalities with different nonzero extents. Revalidate the
fingerprint and cache contracts before changing the default training recipe.

## Reproduce

Pass a saved manifest for each subset. Run the two modes in separate
environments: the upstream command needs the local `nnunetv2` checkout, while
MedicAI needs its Keras backend. Both write an isolated `parity_report.json`.
Use a fresh work directory for each dataset or rerun.

```bash
uv run --no-project --with-editable ./tmp/nnunet_official/nnUNet-master \
  python -m benchmarks.nnunet_plan_parity upstream \
  --manifest path/to/manifest.json --work-dir path/to/audit --matched-patch 128 128 128
KERAS_BACKEND=jax JAX_PLATFORMS=cpu python -m benchmarks.nnunet_plan_parity medicai \
  --manifest path/to/manifest.json --work-dir path/to/audit --matched-patch 128 128 128
```

Use `--matched-patch 16 128 128` with the prostate manifest. The upstream
BraTS run converts only the labels to upstream IDs in the audit workspace;
the MRI volumes are referenced directly and the original labels are unchanged.
