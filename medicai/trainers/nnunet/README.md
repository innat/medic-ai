# MedicAI nnU-Net Workflow

This guide walks through the current `medicai.trainers.nnunet` API from raw
NIfTI files to a trained model and prediction. It is written for a first-time
user: create a `manifest.json`, validate the data, plan preprocessing, save a
reusable cache, train, and then predict. The API follows the nnU-Net workflow
but intentionally does not copy the official command-line/API surface.

See the [readiness checklist](READINESS.md) for verified milestones and
remaining release checks.

The public entry point is `nnUNetPipeline`. Analysis, planning, preprocessing,
training, and prediction all live under `medicai.trainers.nnunet`. Manifest
handling, cross-validation, and PyGrain patch sampling are in `metadata/`,
`splits.py`, and `sampling/` respectively.

The nnU-Net-specific `transforms/` package mirrors `medicai.transforms`:
`spatial/` contains crop and resampling logic, `intensity/` contains
normalization, and `random/` contains stochastic training transforms. The
augmentation recipe composes those transforms, while `preprocessing.py` owns
whole-case reading and cache creation. These internal paths do not change
the public workflow imports.

Install MedicAI and the optional PyGrain dependency used by the training input
pipeline:

```bash
pip install 'medicai[nnunet]'
```

## 1. Understand The Inputs

Suppose the raw 3D data looks like this:

```text
my_dataset/
├── dataset.json                 # Optional; not required or read automatically
└── raw/
    ├── imagesTr/
    │   ├── case_001_0000.nii.gz # Image modality/channel 0
    │   └── case_002_0000.nii.gz
    ├── labelsTr/
    │   ├── case_001.nii.gz      # One categorical label map per case
    │   └── case_002.nii.gz
```

The folders may be named differently; the manifest records the paths. A
manifest contains labeled training cases only; validation partitions are
generated from those cases for cross-validation. Case IDs are file-name
identifiers, not paths; `case_0001` and `case_0002` stay distinct in the cache,
fold assignments, and evaluation outputs. Keep independent inference
images outside the manifest and pass them to prediction separately. For
NIfTI, MedicAI reads spacing and source affine from the files. Image modalities
and their label must share the same geometry. Do not set `input_layout` or
`spacing` for NIfTI unless you intentionally need to override header geometry.

An existing official nnU-Net `dataset.json` is optional. It can help you
transcribe modality names and label IDs, but MedicAI does not automatically
convert it or discover cases from the official directory structure. Create a
MedicAI `manifest.json` either by writing JSON or using `TaskSpec`, `CaseRecord`,
and `DatasetManifest` below.

## 2. Create `manifest.json`

### Choose The Task

`TaskSpec` infers the target semantics from `regions`; there is no
`task_type` argument or manifest key.

| Declaration | Label contract |
| --- | --- |
| No named regions | One categorical map with consecutive IDs starting at background `0`. A `0/1` mask uses two softmax channels, like any other categorical task. |
| Named `regions` | One fine-grained categorical map plus named regions that may overlap. Declared label IDs may be sparse. |

Categorical predictions use `argmax` over the class channels. For a
`0/1` mask, the foreground probability is `probabilities[..., 1]`.

Region-based plans use an independent sigmoid for each region, so multiple
regions can be active at a voxel. If an older saved region plan lists
`output_activation: "softmax"`, regenerate the plan and train a new model
for sigmoid outputs. Existing plans and checkpoints are not rewritten.

### `TaskSpec` Arguments

| Argument | Required? | Meaning |
| --- | --- | --- |
| `channel_names` | Yes | Ordered names for image channels/modalities; a list of paths in each case follows this order. |
| `class_names` | Yes | Mapping from class names to raw integer mask IDs, including `{"background": 0}`. IDs are not inferred from names or mask values. |
| `regions` | Optional; required for region-based tasks | Mapping from region name to the categorical label IDs in that region. |
| `regions_class_order` | Optional; required for region-based tasks | One foreground class ID per region, in the same order as `regions`, for hard-map decoding. |
| `ignore_class_ids` | Optional | Raw IDs excluded from loss and metrics. IDs declared only here do not create output channels. |
| `target_class_ids` | Optional | Foreground label IDs included in the target/loss/metric contract. |

MedicAI manifests use these same keys under `task`. Remove `task_type` from
older manifests and regenerate any postprocessing or configuration-selection
recipes that refer to the old task. If you used a one-channel binary plan,
rerun `plan()` and `preprocess()`, then train in a fresh output directory.
Old binary weights and optimizer checkpoints are incompatible with the
two-channel head. The raw `0/1` masks do not need to change. An upstream
`dataset.json` still uses its official keys and format.

For region-based tasks with `ignore_class_ids`, cached targets append a
valid-voxel channel after the region channels. A value of 1 marks a voxel
included in supervision and 0 masks it out, including padded voxels. The
model still predicts one channel per region. Built-in losses and metrics
consume this mask, and custom replacements receive the same target format.
Rerun preprocessing to refresh older region caches with ignore IDs.

Binary example:

```python
task = TaskSpec(
    channel_names=["CT"],
    class_names={"background": 0, "lesion": 1},
)
```

For a region-based task, overlapping memberships are allowed:

```python
task = TaskSpec(
    channel_names=["T1", "T1ce", "T2", "FLAIR"],
    class_names={"background": 0, "edema": 1, "core": 2, "enhancing": 3},
    regions={"whole_tumor": [1, 2, 3], "tumor_core": [2, 3]},
    regions_class_order=[1, 2],
)
```

### `CaseRecord` Arguments

Create one record per case. NIfTI image paths go in `image`; the task modality
names and their order are declared once in `TaskSpec`.

| Argument | Required? | Meaning |
| --- | --- | --- |
| `id` | Yes | Unique stable case identifier; used for cache files and cross-validation folds. |
| `image` | Yes | One NIfTI path for one channel, a list of paths ordered like `TaskSpec.channel_names`, or a channel-name-to-path mapping. |
| `label` | Yes | Path to one categorical label-map NIfTI. Region-based tasks still use one map. Every manifest case is a labeled training case used for cross-validation. |
| `input_layout` | Optional for NIfTI | Shared axis string, or `{"image": ..., "label": ...}` for arrays with different source axis orders. NIfTI normally derives axes from file geometry. |
| `spacing` | Optional for NIfTI | Source voxel spacing. NIfTI normally derives it from the header. For TIFF, provide this per case or through the supported spacing sidecar. |
| `meta` | Optional | Additional case metadata. |

For example, if each NIfTI file is one image channel, list channels in the same
order as `channel_names`:

```python
case = CaseRecord(
    id="case_001",
    image=[
        "/data/my_dataset/raw/imagesTr/case_001_0000.nii.gz",  # T1
        "/data/my_dataset/raw/imagesTr/case_001_0001.nii.gz",  # T2
    ],
    label="/data/my_dataset/raw/labelsTr/case_001.nii.gz",
)
```

For non-NIfTI arrays, `input_layout` describes the raw array axes. A shared
string such as `"DHW"` or `"DHWC"` applies to both image and label. Use a keyed
mapping when their source axes differ, for example
`{"image": "HWDC", "label": "HWD"}`. The `C` axis is optional: if the raw
image has no channel axis, declare only its spatial axes (for example `"DHW"`);
preprocessing adds the trailing channel axis while stacking modalities. Spacing
is ordered like the image's source spatial axes.

Native 2D datasets use `.npy` images and categorical `.npy` masks, with
`input_layout="HW"` for channel-free arrays or
`input_layout={"image": "HWC", "label": "HW"}` for a packed channel image.
The channel count and order must match `TaskSpec.channel_names`. Optional
`spacing` contains two values in source spatial order; the default is `(1, 1)`.
The `2d` configuration then trains directly on image patches, not on slices
from a synthetic depth axis. Its preprocessed image cache uses `HWC`.

### Build And Save The Manifest

The manifest contains labeled training cases only; MedicAI creates
cross-validation folds from all of them. Keep external validation or inference
images outside this manifest and pass them to a separate evaluation/prediction
workflow. Use absolute paths to avoid ambiguity: manifest paths are currently
used as provided, not automatically resolved relative to the manifest file.

```python
from pathlib import Path

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec

root = Path("/data/my_dataset").resolve()

task = TaskSpec(
    channel_names=["CT"],
    class_names={"background": 0, "organ": 1, "lesion": 2},
)

cases = [
    CaseRecord(
        id="case_001",
        image=str(root / "raw/imagesTr/case_001_0000.nii.gz"),
        label=str(root / "raw/labelsTr/case_001.nii.gz"),
    ),
    CaseRecord(
        id="case_002",
        image=str(root / "raw/imagesTr/case_002_0000.nii.gz"),
        label=str(root / "raw/labelsTr/case_002.nii.gz"),
    ),
]

manifest = DatasetManifest(
    task=task,
    cases=cases,
    name="my_dataset",
)
manifest.to_json(root / "manifest.json")
```

`DatasetManifest` takes the typed task and cases, with optional dataset-level
`name`, `input_layout`, `spatial_dims`, and arbitrary `metadata`.

`DatasetManifest` constructor arguments:

| Argument | Required? | Meaning |
| --- | --- | --- |
| `task` | Yes | A `TaskSpec` instance or mapping of `TaskSpec` arguments. |
| `cases` | Yes | List of `CaseRecord` instances or mappings of `CaseRecord` arguments. |
| `name` | Optional | Descriptive dataset name. |
| `input_layout` | Optional | Dataset-wide default source layout, overridable per case. |
| `spatial_dims` | Optional | Explicit spatial rank; otherwise inferred from layouts, defaulting to 3D. |
| `metadata` | Optional | Additional dataset metadata; task and geometry fields should use typed arguments. |

## 3. Validate And Analyze

Create a pipeline. `input_path` is the persistent dataset/workflow directory
for the manifest (by default), fingerprint, plan, and preprocessed cache.
`manifest_file` can point to a manifest elsewhere. `output_path` holds model
and training artifacts.

```python
from medicai.trainers.nnunet import nnUNetPipeline

work_dir = "/experiments/my_dataset"
pipeline = nnUNetPipeline(
    input_path=work_dir,
    manifest_file="/data/my_dataset/manifest.json",
    output_path=f"{work_dir}/models",
)

report = pipeline.analyze()
print(report.errors)
print(report.warnings)
print(report.class_prevalence)
print(report.region_prevalence)
print(report.recommendations)
report.raise_if_errors()
```

`analyze()` reads the source files, validates geometry and label values, and
returns a fingerprint without saving pipeline artifacts. Fix every reported
error before proceeding. Warnings (for example an absent class) should be
reviewed for your dataset.

`plan()` can reuse a successful analysis from the same pipeline instance or
a saved fingerprint. It checks the resolved manifest and hashes the source
files first, so it does not need to decode the volumes or recompute statistics
when they are unchanged. If a source image, label, or manifest entry changes,
or the saved fingerprint has no source signature, planning revalidates the
dataset. Failed validation leaves the previous plan and fingerprint untouched.
After valid raw-data changes, run `plan()` and then `preprocess()` before training.

`nnUNetPipeline` constructor arguments:

| Argument | Required? | Meaning |
| --- | --- | --- |
| `input_path` | Yes | Persistent fingerprint, plan, and preprocessing-cache root; also the default manifest location. |
| `output_path` | Optional | Model/checkpoint root; defaults to `<input_path>/outputs`. |
| `manifest_file` | Optional | Manifest path; defaults to `<input_path>/manifest.json`. |
| `trainer` | Optional | `nnUNetTrainer` subclass or configured recipe instance; defaults to `nnUNetTrainer()`. |
| `jax_fast_training` | Optional | Defaults to `False`. Opt into the JAX 3D training path below. |

## 4. Plan Configurations

Planning derives target spacing, patch/batch settings, and network configuration
from the fingerprint and the planner's built-in resource heuristic. Inspect the
result before preprocessing:

```python
plan = pipeline.plan()  # Pass planner=... only to select a different preset.
print(plan.configurations.keys())
print(plan.selected_configuration)
```

`plan()` arguments:

| Argument | Default | Meaning |
| --- | --- | --- |
| `planner` | `None` | Omit for the plain `nnUNetPlanner`, or choose `"nnUNetPlannerResEncM"`, `"nnUNetPlannerResEncL"`, or `"nnUNetPlannerResEncXL"` for a residual encoder. |
New plans use prefiltered cubic spline for normalized input images. This recipe
is saved in the plan and shared by training and prediction preprocessing. It
does not change label interpolation or prediction export.
Existing plans keep their recipe when loaded; plans without this field use
linear interpolation. Keep the original plan and cache when resuming a run.

Official nnU-Net defaults to its standard planner; dataset fingerprint
heuristics derive the configurations and their settings. The planner
implementation can be overridden (for example, with a residual-encoder
preset), but users normally leave it at the default. Planning retains all
suitable configurations proposed by the planner; not every dataset gets every
configuration. MedicAI records a recommended configuration; use
`set_configuration()` to choose a different one before training. The planner
caps the plain U-Net batch at approximately 5% of estimated dataset voxels,
with a minimum batch size of two. Slice-based 2D planning counts the voxels
across the whole training volumes. Patches aim for a similar physical extent
along each axis. The planner clips its starting patch to the median case size,
then pads to the stride divisors and reduces the patch until the convolution
activation estimate fits two samples. It uses
the remaining estimated capacity to choose the batch size before the dataset
coverage cap. The plan saves both per-stage strides and convolution kernels.
For 3D volumes, it puts
the coarsest axis first so the 2D configuration works on the finer in-plane
slices. These settings affect new plans; keep the original plan when loading
an existing checkpoint. Resource estimation uses built-in assumptions rather
than detecting the runtime accelerator. Planned patch and batch sizes are
not a VRAM guarantee: actual peak memory depends on the backend, precision,
and runtime workspace allocations.

ResEncM, ResEncL, and ResEncXL use the same residual block schedule
(`1, 3, 4, 6, ...`) and one convolution per decoder stage after upsampling.
M, L, and XL use planning references of 8, 24, and 40 GiB, respectively.
The larger presets permit larger patches. These are planning references,
not measured requirements. The residual presets cap
dataset coverage at 100% rather than 5%. The saved plan records the chosen
preset and stage depths so a checkpoint can rebuild the same network. Keep
each experiment's plan and output directory when comparing presets. The
patch ceilings and Keras implementations mean plans and weights are not
interchangeable with upstream nnU-Net.

The plan is saved to `<input_path>/nnunet_plans.json`.
The spline recipe applies in-plane for slice-wise 2D. For anisotropic 3D with a
separate coarse axis, it interpolates in-plane and uses nearest-neighbor
sampling across slices. Otherwise, it interpolates over the full 2D image or
3D volume. It does not change how labels or predicted probabilities are
resampled. If you switch recipes, run `preprocess()` again before training and
use the matching plan for prediction or resume. Older saved plans without this
setting still use linear interpolation.

If you have an older pre-release plan containing `kernel_size` or
`conv_per_stage`, rerun `pipeline.plan()` and `pipeline.preprocess(incremental=True)`
before starting a new run. Use the original MedicAI revision to resume or
load checkpoints from that older plan.

## 5. Preprocess And Cache Full Cases

Fingerprinting and preprocessing use the same union-of-modalities nonzero
crop. Masked normalization is enabled for non-CT channels when the median
case retains less than 75% of its voxels after cropping. Unmasked Z-score
normalization uses every voxel in the cropped channel, including zeros.
Masked Z-score uses the hole-filled union of nonzero image voxels across
modalities and leaves the exterior unchanged before resampling. The same
image-derived mask is used in training and prediction; it does not depend
on the ground-truth labels. A channel named `CT` (case-insensitive) uses
dataset-level CT clipping and standardization instead; names such as `OCT`
do not select that recipe.

CT fingerprinting draws 10,000 foreground samples with replacement from each
case that has usable foreground. This gives smaller masks the same weight as
larger masks. Empty cases and ignored labels do not contribute to this pool.
If the entire dataset has no usable foreground, MedicAI falls back to bounded
samples from the cropped images so that it can still preprocess the dataset.

New plans record the normalization recipe automatically. To adopt it in an
existing workspace, run `plan()` and `preprocess()` and start a new training
run. Keep the original plan, fingerprint, and cache when resuming or
predicting with an existing checkpoint. Plans without a normalization version
keep the original recipe rather than silently changing the model's inputs.

Preprocessing writes channel-last full-case arrays before patch sampling. By
default, it caches every planned configuration so training can choose one later:

```python
preprocess_report = pipeline.preprocess(incremental=True)
print(preprocess_report)
```

`preprocess()` arguments:

| Argument | Default | Meaning |
| --- | --- | --- |
| `configurations` | `None` | Preprocess every planned configuration. Optionally pass one name or a list to limit cache generation. |
| `incremental` | `True` | Reuse cache entries when sources and preprocessing settings still match. |
| `num_workers` | `None` | Optional preprocessing worker count. |

The cache is stored below `<input_path>/preprocessed/<configuration>/`; each
case has an `.npz` array file and a properties JSON sidecar. Properties retain
source geometry and preprocessing provenance. Arrays follow the planned axis
order; prediction reverses that order before writing source-space outputs.
Changing only patch size may permit reuse of the full-volume cache. Changing
the axis order, spacing, normalization, crop, or resampling requires
preprocessing again.

All tasks use one categorical label map per case. Older preprocessing cache
signatures are rebuilt once on the next `preprocess(incremental=True)` call
after this cleanup. Region channels are still derived from categorical IDs
after sampling and spatial augmentation, not stored as separate masks.

Foreground sampling pools keep every coordinate when a class or region has
at most 10,000 voxels. Larger pools are sampled uniformly without replacement,
retaining at least 10,000 coordinates or 1% of that class or region, whichever
is larger. Overlapping regions are sampled independently. To update existing
pools, rerun `preprocess(incremental=True)`. Cases whose sampling metadata was
updated are listed in `refreshed_sampling_cases`; their cached arrays and cascade
dependencies are unchanged. Updating the pools can change training patch
sequences even when the seed is unchanged.

New 3D plans use separate-axis resampling when the spacing ratio is greater
than 3 and the coarsest axis is unique. They check the current grid first and
the target grid if the current grid is not anisotropic. Images and
probabilities use linear interpolation in-plane and nearest-neighbor along
the coarse axis.

New 2D and 3D plans resize binary class-membership masks instead of
interpolating integer label IDs. The largest interpolated membership wins;
if tied, the nearest label wins if it is one of the tied labels, otherwise
the lowest tied ID wins. Membership weights use integer half-pixel coordinates.
Synthetic crop padding has its own ID while resampling, then becomes
background; source ignore IDs are preserved. Slice-based 2D never blends
between slices, and anisotropic 3D uses nearest-neighbor along the coarse
axis. The patch loader builds overlapping regions and their optional
validity channel after spatial augmentation (or after cropping for validation).

Keep the original plan to reopen existing caches or checkpoints. To adopt
the new label policy, create a new plan, regenerate the cache, and train new
folds. Image and probability interpolation are unchanged by the label policy.
It only affects the full-case preprocessing cache, not augmentation or
deep-supervision target resizing.
If you already have a label-aware cache from before the tie fix, rerun
`preprocess()` to rebuild it with the corrected weights. Also rerun
`preprocess()` before training from an older cache with pre-encoded region
channels. Existing plans and checkpoints can still be used for inference.
Run `plan()` before `preprocess()` to refresh CT calibration: the upstream
sampling policy includes all positive source IDs, including ignore IDs.
Those voxels are still excluded from training losses and metrics.
For cascade training, rerun `prepare_cascade()` after refreshing the cache
so its saved dependencies match the new cache signatures.

## Workflow Choices

Choose the workflow that matches how you want to use the persistent cache:

| Workflow | Use it when | Persistent state reused later |
| --- | --- | --- |
| **A. One notebook** | You want to create the manifest, preprocess, train, and predict in one session. | The same pipeline owns the manifest, plan, cache, and checkpoints. |
| **B. Preprocess now, train later** | Preprocessing is expensive or you want to start several training experiments later. | The manifest, fingerprint, plan, and preprocessed cache under `input_path`. |
| **C. Resume interrupted training** | A fold training run was interrupted or the notebook disconnected. | The fold checkpoint, optimizer state, `training_run.json`, and backup directory. |

All three workflows use the same labeled manifest. Cross-validation creates
training and validation partitions from those cases; an independent
validation dataset is not added through `CaseRecord.split`.

## Workflow A: One Notebook, Start To Prediction

Run Steps 1-5 above in order, then train:

```python
history = pipeline.fit(
    fold=0,
    epochs=1000,
    callbacks=[],
)
```

To score the fold on its held-out **full volumes**, run:

```python
report = pipeline.evaluate(
    fold=0,
    checkpoint="final",       # Optional; defaults to the final checkpoint.
    output_path=None,         # Optional; defaults to validation/ beside the weights.
    save_probabilities=True,  # Optional; defaults to False.
    tta=["mirror"],           # Optional; default. Use [] to disable test-time augmentation.
)
print(report["foreground_mean"])
```

Use the same training manifest and configuration. The checkpoint determines
the validation cases; you do not pass the split again. When training records
the holdout's preprocessing provenance, `evaluate()` verifies the raw images,
labels, source layouts, and spacing before writing predictions. You can move
the files if their bytes and geometry declarations stay unchanged. Older
checkpoints or caches lacking source records can still be evaluated, but their
reports mark `source_provenance` as `unverified`. This check does not restrict
`predict()` on new inputs.

The report and `summary.json` contain per-case foreground Dice, IoU, and voxel counts;
`mean` averages cases per target, and `foreground_mean` averages the defined
foreground target means. Ignore IDs are masked using the reference. An empty
prediction and reference yields `null` and is excluded from averages. Region
scores use each declared label union in the saved hard segmentation, not a
separate threshold of the probability archive. These full-volume metrics
are distinct from patch metrics logged by `fit()`.

### Train A Low-Resolution Cascade

The planner considers a low-resolution stage when the planned full-resolution
patch covers less than 25% of the median resampled volume. It coarsens spacing
in 3% steps, starting with finer axes when spacing differs by more than 2x.
It keeps the stage only if the coarser plan reaches the coverage target and
reduces the estimated median volume by at least half. Both stages use the same
3D patch and activation limits. Native 2D inputs and volumes with only one
median slice along the planned depth axis get a 2D plan without a cascade.

When planning produces `3d_lowres` and `3d_cascade_fullres`, train **every**
low-resolution fold to generate held-out masks for the full-resolution stage:

```python
from medicai.trainers.nnunet import CrossValidationConfig

pipeline.preprocess(configurations=["3d_lowres", "3d_fullres"])
pipeline.set_configuration("3d_lowres")
cv = CrossValidationConfig(n_folds=5)  # Use a fold count appropriate for your dataset.
for fold in range(cv.n_folds):
    pipeline.fit(fold=fold, cross_validation=cv)

handoff = pipeline.prepare_cascade()  # Uses the final checkpoint from each low-resolution fold.

pipeline.set_configuration("3d_cascade_fullres")
for fold in range(cv.n_folds):
    pipeline.fit(fold=fold)  # Reuses the recorded low-resolution splits by default.
    pipeline.evaluate(fold=fold)  # Uses that holdout's saved previous-stage prediction.

pipeline.predict(new_image_paths, "cascade_segmentation.nii.gz", folds="all", checkpoint="final")
```

`prepare_cascade()` can also run on a reopened pipeline. It validates complete
fold coverage and matching case geometry before prediction. Each case is
predicted only by its low-resolution holdout fold, and predictions are saved as
hard label maps on the `3d_fullres` cache grid. The index under
`preprocessed/3d_cascade_fullres/previous_stage/` records the source fold,
checkpoint digest, and cache signatures. The active configuration is unchanged.

The cascade reuses the `3d_fullres` image cache and appends one channel per
foreground label after spatial augmentation. During training, a patch has a
40% chance of applying binary morphology to the previous-stage prediction.
Each foreground channel is then selected independently with 50% probability
and gets a random dilation, erosion, opening, or closing using a ball sampled
from radii 1 to 8 voxels. The ball includes exact boundary ties symmetrically;
the upstream floating-point footprint can differ at those ties. After
morphology, a separate 20% patch gate selects component removal, with a 50%
chance per foreground channel. One uniformly selected 26-connected component
strictly smaller than 15% of the patch is cleared to background. The
PyTorch backend supports patches up to `2**24` voxels for this step because
its Keras segment reduction uses float32 internally. Ground-truth targets,
validation priors, and inference priors are not perturbed. The
cascade uses the same fold assignments as the low-resolution stage. New-case
prediction runs the recorded low-resolution checkpoints first, then the
selected cascade folds. It needs neither labels nor a preprocessing cache;
keep the low-resolution checkpoints alongside the full-resolution ones.

### Compare Trained Configurations

Train and run `evaluate(fold=...)` for **every** fold of each candidate. Use
the same cross-validation split, checkpoint kind, and TTA policy for
the comparison. Then rank the saved reports without reloading any models:

```python
selection = pipeline.select_best_configuration(["2d", "3d_fullres"])
print(selection["ranking"])
pipeline.set_configuration(selection["selected_configuration"])
```

Selection checks complete exactly-once case coverage, matched fold assignments
and reference checksums, and compatible task and inference settings. Recorded
source image checksums must also agree across configurations. Selection pools
per-case results before averaging foreground targets, so folds of different
sizes do not get equal weight. Exact ties follow plan order. The recommendation
and evidence are written to `configuration_selection.json`; selection itself
does not change the current configuration or saved plan.

Omit `configurations` to compare all planned configurations at their default
validation locations. When the plan contains only one configuration, such as
native `2d`, selection still pools its out-of-fold results and prepares them
for cleanup fitting. If reports were saved in different directories, pass
`reports={"2d": [path0, path1, ...], "3d_fullres": [path0, path1, ...]}`
instead. Use `output_path` to override the selection JSON destination. If older
reports lack the reference checksums or inference settings, rerun `evaluate()`.

### Compare Ensembles And Fit Cleanup

Save probabilities with `evaluate(fold=..., save_probabilities=True)` for
every fold of every candidate. Then compare standalone configurations and
every pair of candidates on the same held-out cases:

```python
selection = pipeline.select_best_configuration(["2d", "3d_fullres"], ensembles=True)
print(selection["selected_configurations"])
recipe = pipeline.fit_postprocessing()
print(recipe["rules"])
```

Pairwise ensembles average source-space probabilities before decoding. They
require the same spatial shape and channel order, plus a matching affine for
NIfTI or matching layout and spacing for NumPy and TIFF sources. `selected_configuration`
still identifies the best standalone candidate; `selected_configurations`
contains the actual winner's member or members. Postprocessing fits on that
winner's held-out hard maps. It tries keeping the largest connected foreground
components, retaining all ties, then tries each class or region in order when
there is more than one.
The foreground rule must improve macro Dice without reducing any defined target
score; each class or region rule must improve its own Dice. The JSON recipe
can be empty when cleanup is not helpful. It is saved under `postprocessing/`
beside the default selection report, along with the cleaned validation maps.

For a new case, save predictions from the selected configuration or members.
For a winning pair, merge the two configurations' probability archives for
that same case. Replay the learned rules separately on the resulting hard map:

```python
pipeline.ensemble_predictions(
    ["predictions/case_2d.npz", "predictions/case_3d.npz"],
    "predictions/case_ensemble.nii.gz",
)
pipeline.apply_postprocessing(
    "predictions/case_ensemble.nii.gz", "predictions/case_cleaned.nii.gz"
)
```

If a standalone configuration won, apply the recipe to its prediction without
the merge. For NumPy and TIFF sources, use `.npy` for the ensemble mask and
the cleaned mask; TIFF predictions are already exported as NumPy hard maps.
If an older array report does not record source layout and spacing, rerun
`evaluate()` before fitting cleanup or comparing ensembles.
For a selection report or recipe saved elsewhere, pass its path
explicitly to `fit_postprocessing()` or `apply_postprocessing()`.

For an unlabeled new case, predict instead:

```python
pipeline.predict(
    input_path="/data/new_case_ct.nii.gz",
    output_path="/experiments/my_dataset/predictions/new_case.nii.gz",
    folds=0,
    checkpoint="best",
    probabilities_path="/experiments/my_dataset/predictions/new_case.npz",  # Optional.
)
```

Use the trained configuration, selecting it with `pipeline.set_configuration(...)`
if reopening a pipeline whose plan recommends a different configuration. The
prediction case does not need a label or manifest entry. Its input modalities
must have the same shape and affine. For a multimodal task, pass all named
modalities, such as `{"T1": "case_t1.nii.gz", "T2": "case_t2.nii.gz"}` for a
manifest declaring `T1` and `T2`. Prediction shares training preprocessing,
tiles the volume (or slices for the `2d` configuration), and writes the hard
segmentation in source NIfTI geometry. The optional `.npz` contains
`probabilities` in NIfTI voxel order `(X, Y, Z, C)`, `affine`, and ordered
`channel_names` as well as the contributing `folds`. It preserves overlapping
region probabilities even when the hard map collapses them.

For a native 2D NumPy dataset, use the same training and evaluation methods and
request a `.npy` segmentation for new images:

```python
pipeline.predict(
    "new_image.npy", "segmentation.npy", input_layout="HWC",
    probabilities_path="probabilities.npz", checkpoint="final",
)
```

For 3D `.npy` or TIFF input, use the same `.npy` segmentation destination and
declare the volume's `input_layout` (or set the manifest-wide default). Supply
`spacing` in the source spatial axis order, or use a TIFF spacing sidecar;
NumPy defaults to unit spacing. Evaluation uses each case's saved layout and
spacing. Array output preserves the original spatial shape and axis order.
The optional probability archive appends the channel axis and records
`spacing` and `spatial_layout` instead of an affine. Native 2D TIFF and
affine-bearing files are not yet supported.

For fold ensembling, use `folds=[0, 1, 2]` or `folds="all"` on the same call.
`"all"` discovers the selected checkpoint under the current configuration,
so use an explicit list if every named fold must be present. The folds must
have been trained with the same task, normalization, and preprocessing plan.
Prediction preprocesses once and loads folds one at a time. Built-in models
average logits and restore their source geometry before converting them to
probabilities and decoding labels. Older
checkpoints without the recorded ensemble contract still support single-fold
prediction. Use `evaluate(fold=...)` for cross-validation: comparing a fold
ensemble with a case seen by any contributing model is not held-out evaluation.

The tile grid spreads windows evenly between the first and last valid starts
on each axis. For example, a 64-voxel patch on a 110-voxel axis at `overlap=0.5`
starts at 0, 23, and 46. Gaussian blending peaks at the integer patch center
with sigma equal to one eighth of the patch length on each axis. Blending
accumulates in float32. Validation reports record the tile policy; rerun all
compared folds when moving from the older fixed-stride grid. Previously prepared
cascade priors retain their original low-resolution tile policy.

`predict()` and `evaluate()` accept the same list of deterministic test-time
augmentations. The original tile is always included. Each transformed tile's
scores are mapped back with the inverse transform before averaging and blending.

| `tta` | Views |
| --- | --- |
| `["mirror"]` (default) | All combinations of the checkpoint's recorded spatial flip axes. If no axes were recorded, only the original tile is used. |
| `["rot90"]` | Four quarter-turn views in the planned H/W plane. Requires a square patch in that plane and planned voxel spacings within 5%. |
| `["mirror", "rot90"]` | Combine both transforms without repeating equivalent views. |
| `[]` | Only the original tile. Use this for no-TTA speed measurements. |

With all mirror axes enabled, mirroring uses 4 forwards per 2D tile or 8 per
3D tile. Adding `rot90` increases those counts to 8 and 16. Evaluation records
the policy, mirror axes, and actual view count in `summary.json`. Use separate
output directories when comparing policies and rerun older reports before
selecting a configuration. `prepare_cascade(tta=...)` records the low-resolution
policy so it can be reused when generating priors for new cases.

`predict()` arguments:

| Argument | Default | Meaning |
| --- | --- | --- |
| `input_path` | Required | One path, a list in manifest modality order, or a mapping keyed by modality name. |
| `output_path` | Required | Destination `.nii` or `.nii.gz` for the hard segmentation. |
| `folds` | `0` | One numbered fold, a list of distinct fold IDs, `"all"` numbered folds, or the single whole-dataset `"refit"`. |
| `checkpoint` | `"best"` for numbered folds; `"final"` for refit | `"best"`, `"final"`, or `"latest"` for the requested folds. An explicit weights path is single-model only. |
| `probabilities_path` | `None` | Optional `.npz` for source-space probabilities and metadata. |
| `overlap` | `0.5` | Nominal sliding-window overlap; evenly spacing the tiles can increase actual overlap. |
| `mode` | `"gaussian"` | Sliding-window blending mode. |
| `padding_mode` | `"constant"` | Sliding-window padding mode. |
| `cval` | `0.0` | Constant value used when `padding_mode="constant"`. |
| `tta` | `["mirror"]` | Named test-time transforms, or `[]` for only the original tile. |

## Workflow B: Preprocess Now, Train Later

In the first notebook/session, create the manifest, analyze, plan, and
preprocess. Keep the source dataset and manifest available, and preserve
`input_path` between sessions:

```python
pipeline = nnUNetPipeline(
    input_path="/experiments/my_dataset",
    manifest_file="/data/my_dataset/manifest.json",
    output_path="/experiments/my_dataset/models",
)
report = pipeline.analyze()
report.raise_if_errors()
plan = pipeline.plan()
pipeline.preprocess()
```

In a later session, make a new pipeline with the same paths. If the plan and
cache exist, skip analyze/plan/preprocess and train from the saved state:

```python
pipeline = nnUNetPipeline(
    input_path="/experiments/my_dataset",
    manifest_file="/data/my_dataset/manifest.json",
    output_path="/experiments/my_dataset/models",
)
history = pipeline.fit(
    fold=0,
    epochs=1000,
)
```

The source manifest remains relevant for folds/task metadata, and the
preprocessed cache remains under `input_path`. To inspect the cached arrays:

```python
import numpy as np

cache_file = (
    "/experiments/my_dataset/preprocessed/3d_fullres/case_001.npz"
)
with np.load(cache_file, allow_pickle=False) as case:
    image = case["image"]      # DHWC
    label = case["label"]      # categorical IDs, when present
    spacing = case["spacing"]
```

`dataset()` can also expose the PyGrain patch stream for inspection or custom
training integration. The plan and requested cache must already exist:

```python
train_data = pipeline.dataset(
    split="train",
    fold=0,
    configuration="3d_fullres",
)
images, labels = next(iter(train_data))
```

`dataset()` arguments: `split` selects the fold partition (`"train"` or
`"validation"`), `fold` selects its fold (default `0`), `cross_validation`
supplies the reusable `CrossValidationConfig`, `configuration` selects a
planned configuration, and `num_threads`/`seed` control the PyGrain stream.
Case and crop selection use the seed and batch's epoch slot. Built-in
augmentation also keys its random draws to each patch in that slot, so adapter
probes and reader scheduling do not advance another patch's stream. This keeps
inputs reproducible on the same backend; it does not guarantee bitwise GPU
training or replay of patch sequences from older versions.
When ignore IDs are configured, ordinary patch slots center on annotated
voxels, including valid background. Foreground-forced slots still prefer
foreground and fall back to annotated voxels if none is available. Cases with
no annotated voxels keep random crop selection. New caches store compact
sampling indices; existing caches derive them when a case is loaded and do
not need to be rebuilt.
Pass the same `cross_validation` object and `fold` to `fit()` to inspect its
exact training fold. Batch size and epoch iteration count come from the
plan/sampler, not user arguments.

Training patch augmentation runs on CPU. nnU-Net compiles its transform
chain by default on JAX and uses eager transforms on TensorFlow and Torch.
This is separate from the model's `compile(jit_compile=...)` option.
For native 2D datasets on JAX, nnU-Net stacks `HWC` training patches into
`BHWC` and augments the batch in one JIT call. Each patch keeps its own random
draws, shared with its label and mask. Slices sampled from 3D volumes, full 3D
patches (including dummy-2D), and non-JAX backends use per-patch augmentation.
Validation patches are not augmented.
Rotation and scaling are selected independently per patch. If both are
selected, one resampling pass applies the combined operation. The standard
path crops the enlarged image and label to the planned patch size, using
nnU-Net's integer center for odd/even patch sizes. If neither is selected,
only flips and the final crop run.
TensorFlow augmentation stays eager while the RandomAffine XLA path is not
validated on released versions.

When JAX JIT and intensity augmentation are enabled for a supported
`3d_fullres` plan, the spatial affine samples only the final patch's
output coordinates from the full enlarged source crop. It keeps the
same interpolation and categorical voting. TensorFlow, Torch, 2D,
dummy-2D, cascades, and spatial-only recipes still warp the full sampled
patch before cropping. The active output path is tracked in run metadata; resume an
interrupted run with the same augmentation recipe.

Categorical targets, including `0/1` masks, are `int32` batches with one trailing
channel: `(B, H, W, 1)` or `(B, D, H, W, 1)`. Multiclass predictions still
have one channel per class. Region targets have one channel per region, plus
a validity channel when ignore IDs are configured. With deep supervision,
label batches are dictionaries keyed by `final` and the auxiliary outputs.
Auxiliary targets use the planned cumulative pooling strides and the
[upstream `nearest-exact` voxel-center rule](https://github.com/MIC-DKFZ/batchgeneratorsv2/blob/master/batchgeneratorsv2/transforms/utils/deep_supervision_downsampling.py).
Each scale reads directly from the full-resolution target, preserving label
IDs, overlapping memberships, and validity together.

By default, validation logs `val_foreground_dice` (or
`val_final_foreground_dice` with multiple output heads). This is hard Dice
computed from foreground counts pooled over all sampled validation patches,
not an average of patch scores or a full-volume evaluation. Ignored voxels,
background, and classes or regions absent from both predictions and targets
are excluded. Use `pipeline.evaluate()` for full-volume evaluation.

With the default metric, history and new `training_log.csv` files also
record `dice_<name>` and `val_dice_<name>` per foreground class or region.
For example, `"RV"` becomes `dice_rv` and `"Whole Tumor"` becomes
`dice_whole_tumor`. Names come from the manifest's `class_names` by raw
ID or from `regions` in their declared order. Missing, empty, or colliding
names fall back to `class_<id>` or `region_<index>`. An absent channel or
skipped validation epoch is recorded as NaN.

The default console shows running aggregate `dice` and shows the class or
region breakdown at epoch end, when both splits' pooled scores are ready.
The breakdown uses the same names as history and CSV, such as
`dice_whole_tumor`, `dice_tumor_core`, and `dice_enhancing_tumor` for
BraTS, or `dice_organ` and `dice_lesion` for multiclass masks. Binary and
multiclass breakdowns do not include background. Validation adds the
`val_` prefix. There is no additional prediction pass or per-batch
synchronization. On resume, an existing CSV keeps its original header.

The `best` checkpoint follows `val_foreground_dice_ema`, initialized from the
first finite score and updated with 90% of the previous value and 10% of the
current value. An entirely empty foreground score is undefined and leaves
checkpoint selection unchanged. This smooths the score, not model weights.
If you replace the default metrics in `compile()`, the first metric on the
final output is maximized without smoothing. With no final-output metric,
the total validation loss is minimized instead.

The `latest` checkpoint is a separate weights snapshot saved every 50
completed epochs by default, even if validation was skipped. The `final`
checkpoint is written after `fit()` returns successfully. These checkpoint
aliases do not control automatic resume, which uses Keras's training backup.

## Workflow C: Resume Interrupted Training

The current plain U-Net uses convolution biases, affine instance normalization,
and symmetric padding before strided convolutions. Earlier draft checkpoints
cannot resume with the new model. Start a new fit in a clean output directory;
compatible preprocessed cases can still be reused.

Set `resume=True` on the initial training call so the recovery callback is
active from the beginning. If training is interrupted, reconstruct the same
pipeline and repeat the call with the same schedule-critical values:

```python
from medicai.trainers.nnunet import CrossValidationConfig

fit_args = dict(
    fold=0,
    cross_validation=CrossValidationConfig(n_folds=5),
    epochs=1000,
    resume=True,
)

# Run this from the start when you want interruption recovery enabled.
history = pipeline.fit(**fit_args)

# After interruption, create the same pipeline again and call the same settings.
history = pipeline.fit(**fit_args)
```

Keep the same fold, plan/configuration, fold assignment, epochs, compile
settings (including loss weights), callbacks, and train/validation input choice.
With built-in data, `resume=True` also records checksums of the manifest and
the preprocessed case files and sampling metadata used by that fold. Inputs
must be byte-identical at recovery. Only resumable runs scan the cache for
these checksums, and raw images do not need to be accessible. Custom training
or validation inputs are not checksummed. If an older backup lacks these data
records, resume with the original MedicAI version or start a new run.
The run signature rejects changed objectives rather than silently continuing
under different settings. An older multi-head run with unrecorded implicit
weights cannot resume under the new defaults; use a new output directory.
Existing checkpoints can still be loaded for inference. Recovery restores
Keras model/optimizer progress and the best-checkpoint score at epoch
boundaries. The built-in PyGrain stream starts directly at the restored epoch,
with the same shuffle, crop, and augmentation keys as an uninterrupted run.
An interruption before the next backup replays that epoch. An incomplete
backup is rejected rather than starting the built-in sampler at the wrong epoch.
This does not restore arbitrary callbacks or custom input iterators, or promise
bitwise-identical GPU training. `history` contains only the epochs run by the
current call; the fold's `training_log.csv` retains the completed epoch rows.
Runs started before the foreground Dice
default should be resumed with the original trainer version.
Runs created with the previous Keras SGD default must be resumed with their
original implementation: the upstream-aligned optimizer stores a different
momentum buffer. Use a new output directory to train with the new defaults.

## Compile And Fit Controls

Compilation is optional; `fit()` compiles with nnU-Net defaults when needed.
The built-in U-Net uses symbolic inputs to validate its output shapes and build
weights, so setting up a model or loading a checkpoint does not run a full-size
dummy prediction. Custom networks keep the concrete shape probe. JIT compilation
of the training step remains separate from this shape check.
Select the planned configuration before compiling, then forward Keras
`Model.compile()` arguments:

```python
pipeline.set_configuration("3d_fullres")
pipeline.build()  # optional: inspect the uncompiled template model
pipeline.compile(
    optimizer=my_optimizer,
    loss=my_loss,
    metrics=[my_metric],
    jit_compile=True,
)
```

Configuration selection belongs to `set_configuration()`; compile keyword
arguments are passed to Keras compilation, including `optimizer`, `loss`, `metrics`, `run_eagerly`,
`steps_per_execution`, and `jit_compile`. Supplying `loss`, `metrics`, or
`optimizer` replaces that nnU-Net default. Omitted values use the defaults for
the task's label contract. A custom optimizer also disables the default
polynomial learning-rate schedule.

The default optimizer uses SGD with initial learning rate `0.01`, Nesterov
momentum `0.99`, coupled weight decay `3e-5`, and global gradient clipping at
`12`. It clips the data gradients before adding decay and stores momentum
independently of the learning rate. The epoch-wise polynomial schedule uses
exponent `0.9` and the requested epoch count as its horizon. EMA is off by
default. To choose another update rule or use EMA, pass a Keras optimizer to
`compile(optimizer=...)`; pass a learning-rate callback to `fit()` to control
the schedule separately.
With deep supervision, default loss weights halve at each lower resolution,
the coarsest auxiliary head has zero weight, and the remaining weights sum to
one. A lone `final` head keeps its full weight. The auxiliary outputs and targets
are still present; pass `loss_weights` to `compile()` to choose different weights.
For deep-supervision output dictionaries, a flat metrics list is applied to
the `final` output only. Pass an output-keyed mapping to assign metrics to
auxiliary outputs too.

The default trainer pools Dice intersections and volumes across a local batch
for `2d` and for full-resolution configurations in cascade plans. Standalone
`3d_fullres` and `3d_lowres` compute Dice per patch before averaging. Categorical
Dice excludes background; cross-entropy averages over valid voxels, including
valid background. Region Dice includes every named region. Region BCE averages
over entries when there are no ignore IDs, and sums channel contributions per
valid voxel when a validity channel is present, as upstream does.

For the built-in categorical U-Net and default loss, training and validation
compute cross-entropy directly from FP32 logits, so very small true-class
probabilities still contribute a gradient. Dice, metrics, and predictions
continue to use probabilities. Region-based training, explicit categorical
`target_class_ids`, custom models or loss hooks, and
`compile(loss=...)` retain their probability-based contracts. A run interrupted
under a different objective requires a fresh output directory; existing caches
and inference weights remain reusable.

Built-in Keras optimizers, losses, metrics, and callbacks are recreated for
each fold when Keras serialization supports them. For an unregistered or
stateful custom object, pass `PerFoldFactory` so every fold receives a fresh
instance:

```python
from medicai.trainers.nnunet import PerFoldFactory

pipeline.compile(
    optimizer=PerFoldFactory(lambda: MyCustomOptimizer()),
    metrics=PerFoldFactory(lambda: [MyCustomMetric()]),
)
```

This prevents optimizer slots, metric variables, and callback counters from
leaking between folds.

To customize the network, combine a custom loss with the built-in Dice+CE loss,
or extend the default metrics, subclass `nnUNetTrainer`. Override
`create_network(network_context)`, `create_loss()`, or `create_metrics()`. Use
`super()` to retain the planner-derived defaults. The network hook receives a
read-only `NetworkContext`; it must preserve the planned input/output contract
unless you also provide a compatible planner and preprocessing strategy. There
is no optimizer-composition hook: an optimizer passed directly to `compile()`
replaces the internal default.

```python
from medicai.trainers.nnunet import nnUNetTrainer

class ProjectTrainer(nnUNetTrainer):
    def __init__(self, bottleneck="residual"):
        super().__init__()
        self.bottleneck = bottleneck

    def create_network(self, network_context):
        return build_project_unet(
            plan_config=network_context.plan_config,
            bottleneck=self.bottleneck,
        )

    def create_loss(self):
        default_losses, loss_weights = super().create_loss()
        # Implement this project helper to wrap every output loss with the
        # custom objective while preserving the deep-supervision mapping.
        combined_losses = project_compose_losses(default_losses, project_loss)
        return combined_losses, loss_weights

    def create_metrics(self):
        default_metrics = super().create_metrics()
        # Implement this project helper to add metrics to the final output or
        # to an output-keyed mapping.
        return project_add_metrics(default_metrics, project_metric)

trainer = ProjectTrainer(bottleneck="residual")
pipeline = nnUNetPipeline(
    input_path=work_dir,
    manifest_file=manifest_file,
    output_path=output_path,
    trainer=trainer,
)
pipeline.set_configuration("3d_fullres")
pipeline.compile(
    optimizer=my_optimizer,
)
```

For deep-supervision models, the trainer routes a flat metric list to `final`.
An output-keyed custom metric mapping can target named outputs such as `final`
and `aux_0` directly. Project helpers in the subclass example are placeholders
for the combination policy appropriate to the project's losses and metrics.

To inspect or use a trained network without invoking end-to-end inference, use
`load_model()`. It returns an uncompiled patch-level Keras model rebuilt through
the selected trainer. It does not load raw files, resample, run sliding-window
inference, restore source geometry, or apply postprocessing. The checkpoint
must have its matching `training_run.json`; MedicAI rejects missing or
incompatible trainer, architecture, output-contract, configuration, and fold
provenance:

```python
model = pipeline.load_model(fold=0, checkpoint="best")
patch_outputs = model(preprocessed_patch_batch, training=False)
patch_probabilities = patch_outputs["final"] if isinstance(patch_outputs, dict) else patch_outputs
print(model.nnunet_output_spec)
```

With deep supervision enabled, the model returns `final` and `aux_*` outputs
during both training and evaluation. For registered 3D NIfTI inputs,
`predict()` preprocesses the volume, uses the full-resolution head for
sliding-window inference, and restores the source shape and affine.
On JAX and TensorFlow, inference JIT-compiles the tile predictor around a
JIT-compatible Keras model on the first batch; subsequent batches of the same
shape reuse the compiled function. Torch uses eager prediction. This does not
compile the model returned by `load_model()` or change its training settings.

Built-in models merge raw logits across requested TTA views, overlapping windows,
and folds of the same configuration. The pipeline resamples the merged logits
to the source grid before applying sigmoid or softmax. The export computes
half-pixel linear blend weights from integer coordinates and uses nearest
sampling on a separate coarse axis. This does not change preprocessing,
cascade inputs, training outputs, or the probabilities returned by a normal
`load_model()` forward pass. Ensembles across different configurations still
average the exported source-space probabilities.

Custom networks can opt in by implementing `predict_logits(inputs)`, returning
one unactivated, full-resolution, channel-last tensor whose channels match the
task. A custom network that only returns probabilities still works. Do not mix
the two inference policies within a fold ensemble or when comparing validation
reports. If reusing reports produced before this change, rerun all compared
folds to use the same policy.

At this point, the complete workflow is implemented through the training
boundary: manifest, analysis, planning, preprocessing, cache loading, network
construction, compilation, fold setup, and `model.fit()` orchestration. The
remaining limitations below concern full official training and inference
parity, not dataset preparation.

`fit()` follows the Keras fit pattern with `epochs`, `callbacks`, `x`,
`validation_data`, and additional Keras `Model.fit()` keyword arguments. The
pipeline owns patch batch size and steps per epoch; neither takes a numeric
override. Data-parallel fits can select how to interpret the planned batch.
Internally generated random-patch streams default to 250 training batches
and 50 validation batches per epoch, not `number_of_cases // batch_size`.
Pass `validation_steps` to change the validation count. Use callbacks to
customize fit-time behavior such as learning-rate schedules.

By default, console progress shows total `loss` and final-head metrics
without listing `final_loss` or the `aux_*_loss` values at every step. The
full logs are still available in the returned history, `training_log.csv`,
and callbacks. Use `verbose=2` for one line per epoch, `verbose=0` to hide
progress, or pass `keras.callbacks.ProgbarLogger()` in `callbacks` to see
Keras's full progress display.

The sampler can retain up to two decompressed cases per stream to avoid
reopening archives for every patch. If both cases would exceed 256 MiB of
retained arrays, it keeps only the most recent one.

### Single-Host Data Parallel

With JAX, a single process can train a fold across a Keras `DataParallel`
mesh. Preprocess before entering the scope. Select the devices explicitly
and enter the scope before compiling or fitting:

```python
import keras

distribution = keras.distribution.DataParallel(devices=["gpu:0", "gpu:1"])
with distribution.scope():
    pipeline.compile(jit_compile=True)  # Optional unless overriding Keras defaults.
    history = pipeline.fit(fold=0, epochs=10)
```

The default treats the planned batch as a **per-device** batch. A plan of
12 on two GPUs gives 12 patches per GPU and a global batch of 24; a plan
of 13 gives 13 per GPU and a global batch of 26, without padding. Set
`batch_policy="global"` to keep the planned total (12 gives 6 per GPU).
An explicit global total must divide evenly across the mesh. Use a mesh
on which each device can hold its local batch, model and optimizer.
Memory is not pooled or automatically balanced between devices.

Grain produces one global batch and Keras shards it across devices. Patch
size, steps per epoch, and the learning-rate schedule remain unchanged;
scaling the batch changes how many patches an epoch sees, not the number
of scheduled optimizer steps. Neither the pipeline nor Keras automatically
scales the learning rate. Use `compile(optimizer=...)` or a learning-rate
callback if you want a different schedule. For an equal-batch comparison
with one GPU or upstream, use `batch_policy="global"`. The saved plan and
`pipeline.dataset()` preview keep the original batch size. Resume with the
same policy and mesh recorded in `training_run.json`; for interrupted
runs started under the previous default, pass `batch_policy="global"`.

This path requires the built-in training and validation Grain streams.
Multi-process and multi-host training are not supported. Run `evaluate()`,
`load_model()`, and `predict()` outside the mesh scope for single-device
full-volume inference.

### Cross-Validation Strategies

By default, MedicAI creates deterministic five-fold KFold splits using the
same shuffle seed and fold-generation algorithm as official nnU-Net. Put the
split strategy in one reusable `CrossValidationConfig`, and use `fold` on
`fit()` or `dataset()` to select the partition. You can choose another fold
count, provide explicit folds, or pass a scikit-learn-style splitter. For
group-aware splitting, map every case ID to its patient/site/group ID; MedicAI
checks that a group never crosses from training into validation.

### Refit On All Labeled Cases

Once you have chosen a configuration using held-out results, you can fit
one final model on the entire manifest. Reuse the saved plan and preprocessed
cache; an all-case refit does not create or modify cross-validation splits.

```python
history = pipeline.fit(fold="all", epochs=1000, resume=True)
model = pipeline.load_model(fold="all")  # Uncompiled patch model, final weights.
pipeline.predict(new_image_paths, "segmentation.nii.gz", folds="refit")
```

The refit is stored under `fold_all`, separate from numbered checkpoints.
It does not validate on its training cases. Pass an independent
`validation_data=(images, targets)` if you need validation; targets must
match the model's output structure, including deep supervision when used.
Without validation there is no `best` checkpoint or held-out score.
`load_model(fold="all")` and `predict(folds="refit")` default to
`checkpoint="final"`. `predict(folds="all")` still discovers and ensembles
only numbered checkpoints. Use numbered folds for `evaluate()`,
configuration selection, and fitting postprocessing.

Omit `cross_validation` and custom `x` when refitting. A cascade still
requires prepared out-of-fold low-resolution priors. Cascades and active
JAX data-parallel scopes do not accept external validation data.

### Controlling `n_folds`

`n_folds` belongs to `CrossValidationConfig`, not to `pipeline.fit()`.
`fit(fold=...)` selects one fold from that configuration:

```python
from medicai.trainers.nnunet import CrossValidationConfig

cv = CrossValidationConfig(n_folds=3)

# Train the first fold. Valid fold values are 0, 1, and 2.
history = pipeline.fit(
    fold=0,
    cross_validation=cv,
    epochs=1000,
)
```

If `cross_validation` is omitted, MedicAI generates and reuses five folds by
default. To train every fold, call `fit()` once for each fold; one call does
not silently train all folds:

```python
for fold in range(cv.n_folds):
    pipeline.fit(
        fold=fold,
        cross_validation=cv,
        epochs=1000,
    )
```

`n_folds` must be at least two and cannot exceed the number of labeled cases.
Changing it creates a different fold assignment and therefore starts a new
fold-specific training run, while the compatible preprocessed cache can still
be reused.

```python
from medicai.trainers.nnunet import CrossValidationConfig
from sklearn.model_selection import GroupKFold

group_by_case = {
    case.id: case.meta["patient_id"]
    for case in manifest.cases
}

cv = CrossValidationConfig(
    splitter=GroupKFold(n_splits=5),
    groups=group_by_case,
)

history = pipeline.fit(
    fold=0,
    cross_validation=cv,
    epochs=1000,
)

# Inspect patches from the same fold and split strategy.
train_data = pipeline.dataset(
    split="train",
    fold=0,
    cross_validation=cv,
)
```

Alternatively, supply folds directly as case-ID lists. This works with any
split-generation library and does not require scikit-learn:

```python
from medicai.trainers.nnunet import CrossValidationConfig

custom_folds = [
    {"train": ["case_002", "case_003"], "val": ["case_001"]},
    {"train": ["case_001", "case_003"], "val": ["case_002"]},
    {"train": ["case_001", "case_002"], "val": ["case_003"]},
]

cv = CrossValidationConfig(splits=custom_folds)
history = pipeline.fit(fold=0, cross_validation=cv, epochs=1000)
```

Explicit folds must partition the same manifest cases in every fold and place
each case in validation exactly once. To check patient/group separation for
explicit folds too, set `groups` on the same `CrossValidationConfig`. Reuse
that config with `pipeline.dataset()` to inspect the corresponding fold's
patches. Generated default splits are saved and reused when their case set and
fold count still match; changing `n_folds` regenerates them. Custom splits are
used as supplied, and the selected fold assignment is recorded in training
provenance for resume checks.

## Intensity Augmentation

The built-in training sampler uses the full intensity recipe by default. After
the spatial warp and final crop, the image-only recipe
applies noise, blur, multiplicative brightness, contrast, simulated low
resolution, and inverted and regular gamma, in that order. Labels and cascade
priors only receive the joint spatial transforms. Validation and prediction
are unchanged, and custom training inputs manage their own augmentation.
Resume pre-release spatial-only runs with the MedicAI revision that created
them. Start a new run in a different `output_path` to use the full recipe.

For datasets that use masked normalization, preprocessing saves the spatial
mask it used for normalization. Patch sampling warps and mirrors it with the
images and zeros out the invalid voxels only in the affected modalities after
augmentation. If the cache predates this change, rerun `preprocess()`; the
incremental rebuild refreshes masked cases without rebuilding unmasked caches.

## Opt-In JAX 3D Training Path

```python
pipeline = nnUNetPipeline(
    input_path=work_dir,
    output_path=work_dir / "outputs_jax_fast",
    jax_fast_training=True,
)
pipeline.set_configuration("3d_fullres")
history = pipeline.fit(fold=0, epochs=100)
```

On JAX, this combines the shuffle decoder with shared-neighbor categorical
voting for center-output training patches. It requires the built-in network
hook and the intensity recipe used in the benchmark. It applies only to
`3d_fullres` plans with stride `(2, 2, 2)` at every decoder stage and no
dummy-2D augmentation. Other plans and backends use the native path.
The shuffle computes learned upsampling with the same transposed-convolution
weights. Plain `UpSampling3D` repeats voxels and would change the decoder's
behavior. Keep this path opt-in until the combined recipe passes matched
held-out quality and cold-start memory checks.

Reuse an existing compatible preprocessed cache. For comparisons, use a
separate `output_path`. Resume with the same training options: the effective
decoder and patch recipe are saved in `training_run.json`. Validation and
inference still use native upsampling, so a saved model can be loaded without
enabling the training option. The [v124 measurements](https://www.kaggle.com/code/ipythonx/medicai-nnunet-brats-three-case-smoke/versions/124)
are a workload-specific baseline, not a speed guarantee for other datasets.

## Current Limitations

- The planner uses dataset spacing and cropped shape to choose a target
  spacing, patch and batch sizes, and a network topology. A preset activation
  estimate guides those choices; the planner does not measure free accelerator
  memory. Plans matched upstream on the audited BraTS, prostate MRI, and Lung
  CT datasets. Broader native 2D, residual-encoder, and extreme anisotropy
  coverage remains open.
- The built-in online augmentation recipe is enabled by default, including
  all seven intensity stages. The larger training crop used before the spatial
  warp and the host memory it needs still require broader comparison against
  upstream, as does native 2D batch augmentation on real data. See the
  [readiness checklist](READINESS.md) for verified cases and remaining gates.
- Source-space evaluation runs one fold at a time. NumPy and TIFF inputs
  export `.npy` hard masks; NIfTI inputs export NIfTI masks.
- The cascade supports held-out training inputs and NIfTI prediction. Matching
  upstream random draws bit for bit is not a workflow requirement.
- ResEnc checkpoints saved before the residual-layer class rename require the
  revision that created them. Keras uses layer class names as weight-file keys.

## Next Steps

- The [matched 3D BraTS benchmark](../../../benchmarks/trainer_benchmark/nnunet/RESULTS.md#brats-3d-on-one-t4)
  compares the supported JAX and TensorFlow recipes. For deeper profiling,
  isolate augmentation cost without enabling unsupported TensorFlow affine JIT.
- Calibrate 3D patch and batch planning against measured allocator usage.
  Validate isotropic and thick-slice plans on each backend before changing
  defaults; keep existing plans and checkpoints reusable.
- Rotation and scaling are independently selected per patch and use one
  resampling pass when combined. The
  [default spatial recipe](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py)
  uses one output-to-input scale across the transformed axes. In dummy-2D
  mode the coarse axis is neither rotated nor scaled.
- Binary, multiclass, and region-based tasks and categorical cascade priors use
  [label membership voting](https://github.com/MIC-DKFZ/batchgeneratorsv2/blob/master/batchgeneratorsv2/transforms/spatial/spatial.py#L319-L346)
  when warped: interpolate label indicators and select the highest-scoring ID.
  A tied nearest label wins. Synthetic crop and warp padding has its own ID
  during voting and becomes background (`0`) before targets or cascade input
  channels are built. User-defined ignore IDs are preserved. Region memberships
  and validity are derived from the resulting categorical map;
  normalization masks still use nearest-neighbor interpolation. Cascade priors
  also use training-only binary morphology and small-component removal.
- The [real thick-slice smoke run](../../../benchmarks/trainer_benchmark/nnunet/RESULTS.md#real-thick-slice-3d-workflow)
  verified coarse-axis resampling, checkpoint reload, and source-space export.
  Prefiltered cubic spline is the default for new plans after the
  [20-case spacing audit](../../../benchmarks/trainer_benchmark/nnunet/nnunet_plan_parity.md#variable-spacing-and-thick-slices).
