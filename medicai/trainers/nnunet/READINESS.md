# nnU-Net Readiness Checklist

Checked items are implemented and verified within the stated scope. Smoke-test
coverage does not constitute full upstream parity or release sign-off.

### Inputs And Planning

- [x] Rename the pre-release manifest fields to ordered `channel_names` and an explicit `class_names` name-to-raw-ID mapping.
- [x] Infer categorical or region-based training from `regions`, without a `task_type` manifest argument. Two-class masks use two softmax channels and preserve raw IDs. Verified synthetic 2D and 3D fits and shared-logit replay against upstream.
- [x] Validate manifest-based binary, multiclass, and overlapping region tasks, with NIfTI geometry and explicit NumPy or 3D TIFF layout/spacing contracts. Reject malformed image and label values with case context.
- [x] Reuse validated fingerprints and invalidate them when the manifest, raw inputs, or fingerprint rules change.
- [x] Plan `2d`, `3d_fullres`, and eligible `3d_lowres` / cascade configurations. Verify representative patch sizes, spacing, and topology on BraTS, prostate MRI, and Lung CT.
- [x] Compare ACDC fingerprints and plans on the shared geometry-checked fixture: per-case geometry and both configurations match; native sampled intensity statistics are not identical.
- [x] Audit synthetic activation-budget and cascade boundaries with plain and ResEnc M presets. Both planners crossed the fixed-budget cascade gates at the same tested depths, but some patch and batch decisions differed near activation-budget boundaries.
- [x] Replay the boundary sweeps with a benchmark-only final-head activation estimate. It matched the recorded upstream decisions at all 137 sampled sweep entries without changing training heads.
- [x] Measure resident-batch GPU fit memory for the larger plain-planner boundary patch and batch. Both fit on a 15 GiB T4 and completed eight measured updates with deep supervision.
- [x] Verify the larger plain-planner boundary plans in synthetic full fits with Grain and the default augmentation recipe. The slice-based 2D and volumetric 3D candidates completed 24 updates each on one T4, with 5.44 and 3.50 GiB of sampled GPU headroom, respectively. This does not change the production estimate.
- [ ] Broaden exact plan comparisons across real native 2D datasets, residual-encoder presets, and additional anisotropic and extreme 3D geometries. Check actual memory headroom separately from the planner's activation estimate.
- [x] Measure native DRIVE and anisotropic ACDC plain and ResEnc M fits on one T4. The larger DRIVE ResEnc M batch admitted by the final-head estimate failed with GPU OOM; retain the production estimate.
- [x] Confirm upstream selects the larger DRIVE ResEnc M batch and fits it on one T4: batch 13 completed three short epochs with 12.08 GiB of sampled peak device use.
- [x] Isolate DRIVE batch-13 loader, training, and validation capacity on JAX. All completed, including validation after training at 10.60 GiB sampled peak. The original full `fit()` failure remains unresolved; keep the production estimate.
- [x] Reproduce the DRIVE batch-13 `fit()` OOM on frozen batches without live sampling or augmentation. Loss synchronization located the failure on the first compiled training step; the exact allocation remains unidentified.
- [x] Test whether disabling model-step JIT or reducing Grain reader concurrency and prefetch prevents the DRIVE batch-13 OOM. Neither change prevented it; the batch-12 control passed.
- [x] Retest DRIVE with Keras Nightly and compare a plain UNet with Grain on TensorFlow, Torch, and JAX. Nightly reproduced the DRIVE OOM; the plain model passed batch 13 on all three backends.

### Preprocessing And Patch Loading

- [x] Preprocess and reuse versioned full-case caches with joint cropping, MRI/CT normalization, cubic-spline image resampling, and label-aware resampling.
- [x] Compare cached MRI and CT outputs against upstream on matched anisotropic grids and a shared CT sampling budget.
- [x] Verify deterministic PyGrain patch sampling, foreground oversampling, deep-supervision targets, and joint image/label spatial augmentation.
- [x] Compare experimental native 2D JAX batch augmentation against keyed per-patch augmentation on local CPU, including target parity, warm loader time, and host RAM.
- [x] Verify native 2D batch augmentation on matched synthetic T4 fits (v2): lower warm epoch time in both recipes, with higher peak loader RSS and matching updates per epoch.
- [x] Enable batch augmentation by default for native 2D JAX training. Keep volumetric and slice-based inputs on the per-patch path.
- [x] Measure the default native 2D batch augmentation path in real DRIVE fits on JAX with the plain and ResEnc M presets.
- [x] Use all seven intensity stages and cubic image resampling by default. Remove the temporary public spatial-only and linear-resampling switches; retain comparison recipes in benchmarks.
- [ ] Sign off the full default recipe on representative real workloads and across backends. Compare pre-warp crop margins, border behavior, and their effect on host memory.
- [ ] Measure compressed-cache miss time and narrower, range-safe label storage before changing the case-cache format.
- [x] Save all 369 labeled BraTS full-resolution caches from a CPU-only run. The saved cache and properties totaled 5.26 GB. Training from a remounted output remains unverified.

### Training And Recovery

- [x] Preserve exact manifest case IDs in splits, cache lookup, and evaluation. Verify four-digit IDs through a JAX fit-to-export smoke test.
- [x] Use float32 final and auxiliary convolutions under mixed precision. Verify 2D softmax and 3D sigmoid parameter updates on JAX and Torch CPU.
- [x] Match upstream-style bias and affine InstanceNorm in a fixed plain U-Net topology check. The changed plain model requires fresh weights.
- [x] Match upstream symmetric padding in plain strided downsampling. Check forward results on a real Heart patch with identical two-channel heads and weights.
- [x] Prevent a fresh fold run from exposing stale best weights; preserve genuine resume.
- [ ] Close the Heart fixed-input multi-step weight gate. Torch CPU passed step 1 and JAX CPU passed steps 1 and 2; both missed the weight tolerance by step 3. Loss, Dice and LR passed.
- [x] Isolate Heart optimizer behavior on Torch and JAX CPU. Resetting upstream state passed all three updates; feeding the exact same gradients passed weights and momentum to FP32 rounding precision.
- [x] Complete a bounded matched Heart fold with the corrected plain U-Net on one T4 per arm. Both native plans matched and all held-out NIfTI exports preserved source geometry. Mean Dice was 0.829 vs. 0.837 upstream; warm epochs were 47.1 s vs. 27.8 s. This verifies the workflow, not speed or training parity.
- [x] Locate the Heart warm-epoch gap on matched T4 runs. Before checkpointing, MedicAI took 44.49 s vs. 28.84 s upstream; 15.4 s of the gap was in training, with under 0.31 s of visible MedicAI training iterator wait.
- [x] Isolate the Heart decoder cost on one T4: shifting four eligible blocks to shuffle cut warm training from 41.17 s to 26.15 s, with the anisotropic block, validation, and augmentation unchanged.
- [x] Compare held-out Heart Dice and source-space exports after six matched epochs. Native vs. eligible-stage shuffle mean Dice was 0.8469 vs. 0.8589 on two cases; warm epochs took 65.32 s vs. 43.82 s. This does not generalize the production default.
- [ ] Verify epoch-varying deterministic validation patches and explicit saved-fold seed handling.
- [ ] Clarify recovery opt-in and measure checkpoint I/O before revisiting backup defaults.
- [x] Consolidate periodic `latest` and validation-selected `best` saves in `nnUNetModelCheckpoint`. Keep their triggers independent and preserve checkpoint aliases, the separate Keras recovery callback, and the post-fit `final` save. Verify cadence and all three checkpoint aliases after resume.
- [x] Support Keras-style compile and fit, trainer extension hooks, independent fold state, and default or user-defined cross-validation splits.
- [x] Support a single whole-dataset refit with `pipeline.fit(fold="all")`, without validation unless explicitly supplied. Verified separate artifacts, epoch-boundary resume, final-checkpoint inference, and cascade refit on JAX CPU. Numbered-fold ensemble discovery excludes the refit.
- [x] Verify checkpoint reload and interrupted-training recovery on isotropic BraTS and thick-slice prostate MRI.
- [x] Verify mixed-precision fresh-process recovery on a paired eight-epoch ACDC 3D fold. The resume restored model and optimizer state exactly and reused all 30 cached volumes.
- [x] Use logits-based cross-entropy for the built-in multiclass U-Net and default training objective. Keep custom loss inputs, metric probabilities, weight layout, and inference outputs unchanged.
- [x] Compute CE/BCE directly from logits in the shared `medicai.losses` Dice+CE classes when `from_logits=True`. Preserve Dice, probability inputs, masking, class selection, and reductions. Verify ordinary and saturated logits, including mixed precision on JAX, TensorFlow, and Torch CPU.
- [x] Compare logits and clipped CE on the same held-out ACDC fold. Mean foreground Dice rose from 0.279 to 0.322; myocardium improved in all ten held-out volumes, but RV stayed at zero.
- [x] Compare ACDC per-class learning from identical initial weights and frozen validation patches. Both completed 512 updates. MedicAI learned RV later but did not collapse: held-out mean Dice was 0.635 vs. 0.601 upstream, and RV Dice was 0.512 vs. 0.633.
- [x] Reproduce the ACDC RV failure from the exact v4 MedicAI start. Both engines completed 512 updates but predicted no RV across eight epochs on the same fixed validation patches; held-out mean Dice was 0.332 vs. 0.297 upstream. The failure was not specific to MedicAI.
- [x] Isolate ACDC initialization sensitivity with reciprocal head swaps. On identical training and validation batches, held-out RV Dice rose from 0.000 to 0.618 with the v5 heads on the v4 body, and to 0.231 with the v5 body alone.
- [x] Compare native MedicAI and upstream starts across three ACDC seed pairs with fixed inputs. Upstream starts had steadier RV Dice, but the mean gain was driven by one poor native start, and MedicAI starts led in mean foreground Dice on the other two seeds.
- [x] Close the ACDC initializer study: all 24 matched runs applied 512 updates. Keras-native upstream-style heads rescued one poor start but introduced a near-total RV failure on the second fold; full upstream starts lowered pooled myocardium Dice. Keep the native initializer.
- [x] Log manifest-named per-class or per-region validation patch Dice in history and CSV from the existing pooled counts. Keep default checkpoint selection on the smoothed foreground mean and preserve custom metric overrides.
- [x] Test logits-based CE in two matched full-network ACDC updates in FP32 and mixed precision. FP32 raw-gradient error fell from 0.539%/0.400% to 0.0734%/0.0485%; AMP retained about 1% error. No updates were skipped, and the benchmark preserved probability outputs.
- [x] Isolate the shared-logit ACDC loss discrepancy. The CE floor affected 731 full-resolution voxel occurrences across two batches. Changing only CE to use logits reduced the compound logit-gradient error from 0.72% and 0.65% to below `8e-8` relative L2.
- [x] Replay two real ACDC batches through both full networks in FP32 from shared weights. The first forward pass differed by at most `5.48e-5`; raw gradients differed by 0.54% in relative L2 before the first update. This is a diagnostic result, not a parity sign-off.
- [x] Audit the native loaders on the corrected ACDC fold. All 128 training and 48 validation full-resolution patches per engine contained RV, myocardium, and LV. Only the coarsest training target lost RV (two MedicAI patches vs. one upstream). Independent crops measure exposure, not voxel-for-voxel parity.
- [x] Repeat the eight-epoch paired ACDC fold after the plain U-Net corrections. The 30-volume plans and patient split matched. MedicAI Dice was 0.000 RV, 0.184 MYO, and 0.676 LV vs. 0.569, 0.691, and 0.809 upstream. The quality gap is still open.
- [x] Provide the opt-in JAX 3D shuffle decoder and shared label voting for eligible plans; preserve the native default and inference path.
- [x] Compare loss, deep-supervision weighting, logit gradients, pooled Dice, and one active-head SGD update on 12 frozen CPU fixtures against upstream 2.8.1.
- [x] Fit and resume a native 2D fold on two virtual JAX CPU devices using Keras `DataParallel` and the built-in Grain streams. Verify that per-device scaling leaves the plan unchanged, preserves optimizer state on resume, and rejects a changed batch policy.
- [x] Verify single-host data-parallel fit and recovery on two real T4s for native 2D. DRIVE ResEnc M completed at global batches 12 and 24, and synthetic native 2D restored exact model and optimizer state.
- [x] Use the planned batch per device by default inside the mesh. Odd planned batches multiply into equal shards without padding. An explicit fixed global batch must divide evenly; neither policy changes the learning-rate schedule.
- [ ] Extend single-host data-parallel coverage to representative 3D workloads, including matched numerical results, recovery, and per-device memory.
- [ ] Verify native 3D BraTS fit on one TPU device with JAX, bfloat16, CPU Grain augmentation, and the unchanged planned batch size before attempting larger TPU meshes.
- [ ] Extend fixed-input checks to matched model fits and mixed-precision recovery separately from RNG parity.
- [ ] Record software versions with run artifacts. Built-in epoch-boundary resume is verified; arbitrary callback and custom RNG state are not covered by that guarantee.
- [ ] Extend representative native 2D, 3D, and cascade training coverage beyond smoke runs and verify the supported backend matrix before release.
- [ ] Run a fresh Spleen fold and refit with the two-channel categorical head. The paired runner passed local preparation; compare held-out Dice and source-space exports on the same real cases, and verify the refit exports a separate reserved image.

### Evaluation, Cascade And Export

- [x] Export held-out predictions, score and select configurations, ensemble folds/configurations, and learn connected-component cleanup from validation results.
- [x] Keep logit aggregation for built-in windows, TTA, and compatible folds of one configuration. Average aligned probabilities across configurations and saved archives. Decode only after aggregation, without voting over hard labels.
- [x] Verify the bounded real Lung CT cascade: low-resolution folds, out-of-fold priors, cascade fit, and cache-free prediction on the original NIfTI grid.
- [x] Restore source-space geometry and verify hard-label decoding against exported probabilities.
- [x] Verify native-patch Lung CT cascade training and export with batch size 1 and narrower networks on Kaggle (v1).
- [x] Compare upstream and MedicAI postprocessing on shared synthetic binary, multiclass, and overlapping-region masks, with disjoint replay cases.
- [x] Compare upstream and MedicAI source-space export on shared synthetic binary, multiclass, and overlapping-region logits, including an anisotropic case and nonidentity axis permutations.
- [x] Verify shared-artifact postprocessing and source-space export on one real upstream BraTS region-based fold, with a disjoint cleanup replay case.
- [x] Retain all tied largest components and verify the tie case locally in 2D/3D. A fresh ACDC fold matched all four class-wise replay masks, with no ties in those real masks.
- [x] Isolate the ACDC probability discrepancy on all ten archived inputs. The FP64 half-pixel reference reproduced upstream logits exactly; softmax alone differed by at most `2.38e-7`.
- [x] Verify the benchmark-only integer-coordinate blend through full source-space export on all ten archived ACDC cases with Keras JAX and Torch: identical masks and geometry, with `3.58e-7` maximum probability error. Synthetic permuted and anisotropic export fixtures also passed with Torch.
- [x] Use integer half-pixel weights for production source-space export. All ten archived ACDC cases pass the `1e-5` probability gate on JAX and Torch CPU (maximum error `3.58e-7`), with identical masks and matching geometry. Keep the cascade alignment grid and preprocessing unchanged.
- [x] Verify sliding-window tile starts, padding, Gaussian weights, and matched float32 logits on a shared synthetic 3D patch model.
- [x] Verify FP32 sliding-window parity on the frozen BraTS fold with no TTA.
- [x] Verify inverse flip/quarter-turn mapping and distinct views for named TTA locally in 2D and 3D.
- [x] Verify GPU tile-level mirror, `rot90`, and combined TTA with an independent inverse/mean on a compatible BraTS grid.
- [x] Verify full-volume GPU mirror, `rot90`, and two-fold aggregation on one held-out BraTS case with trained smoke checkpoints and declared comparison tolerances.
- [x] Complete the paired native-plan ACDC volume workflow for `2d` and `3d_fullres` on one shared, geometry-checked anisotropic fixture. One short epoch verifies workflow, not quality.

### Release Gates And Follow-Ups

- [ ] Deferred native 2D I/O: use an optional OpenCV image reader for PNG/TIFF, keep lossless mask IDs and mixed image/label extensions, and verify end-to-end parity against `.npy` before extending other formats.
- [x] Verify the unmodified Lung CT plan with spatial-only augmentation at batch size 2 and the planned network width on one Kaggle T4 (v2). Measure loader host RAM separately from model VRAM.
- [x] Verify native-plan Lung CT capacity with all seven intensity stages recorded, separate loader and fit memory probes, and cache-free export on one T4 (v3).
- [ ] Investigate the local CPU augmentation OOM without changing the planned output patch or label/prior alignment.
- [ ] Compare warm-epoch throughput, inference time, host RAM, and VRAM on matched workloads separately from startup and smoke-test results.
- [x] Measure the dedicated CPU stitcher and verify exact frozen-logit and same-process replay on T4; do not promote multi-tile batching based on the measured speed and memory tradeoff.
- [x] Compare single-tile eager and compiled inference, allocator retention, and cold/warm time on one T4. Whole-step Keras JIT was slower for the measured BraTS case.
- [x] Isolate resident tile forward and input/host transfer on T4. Bare JAX tile JIT reduced warm window time; the compiled Keras wrapper did not.
- [x] Measure bare JAX tile JIT on trained smoke checkpoints with source-space exports and isolated timing/memory runs. It was 47% faster than direct JAX; both no-TTA cases narrowly missed the region agreement gate.
- [x] Measure the production Keras prediction path with and without mirroring on trained BraTS weights. Bounded single-step `predict()` matched same-process exports but did not reduce warm time and increased host RSS.
- [x] Reproduce the first-call rank error with standalone Keras on CPU, including on nightly. A rank-five initialization call avoids it in the local repro.
- [x] Time initialized grouped prediction on T4 and compare mask-only and probability export. Grouped prediction did not improve warm throughput and increased host RSS; keep per-tile prediction.
- [x] Compare Keras-native GPU and CPU stitching with matched FP32 accumulation and mirror views on trained BraTS checkpoints. Isolated GPU blending was faster, but the compiled volume loop slowed the warm pass; keep production CPU stitching.
- [x] Compare batching two mirror views within each tile on trained BraTS weights. Warm timings and GPU use were similar, and 14 mask voxels changed within tolerance; keep sequential mirror views.
- [x] Compare host-backed and resident inputs through the same production tile predictor. The paired mirror run matched scores exactly and saved only 75 ms in Keras before counting preload time; keep the existing path.
- [x] Separate score-ready execution from full FP32 readback in the production compiled predictor. All four BraTS arms preserved exact in-process scores; resident mirror execution took 6.42 s through the fence and only 0.11 s after it.
- [x] Compare mirror scaling on the same BraTS volume, tile grid, and GPU against upstream and Keras Torch. MedicAI JAX was 5% slower than upstream with eight views; weights, final stride, and stitch precision were not matched.
- [x] Verify a stable post-volume VRAM plateau across 24 synchronized BraTS predictions and isolate upstream no-TTA stitching by replaying frozen resident logits through its native path.
- [ ] Decide whether to select the JAX shuffle/shared-vote path internally or retain the native path alone, then remove the temporary public benchmark switch.
- [ ] Run longer matched folds for quality comparisons, finish the real-data usage examples, and sign off the full single-device workflow before leaving draft.

### Paired Release Checks

Use the same upstream revision, raw case bytes, source geometry, labels,
and fold assignments. The paired cohort matrix is BraTS, ACDC, MSD Spleen,
BTCV abdomen, and MSD Heart for medical volumes; DRIVE, ISIC 2017, and BUSI
ultrasound for native 2D; and Vesuvius for a nonmedical volume with ignored
voxels. First audit bounded labeled cohorts on CPU without fitting a model.
Every cohort must pass the applicable correctness gates below. Existing
bounded checks on individual datasets do not sign off the matrix. Keep
deterministic parity separate from stochastic fit scores and speed.

- [ ] **Before training:** Compare fingerprint geometry, plans (spacing, axes, patches, batch and topology), and cached foreground masks, intensities, and sampling locations. Use shared foreground voxels to compare normalization math; report independent fingerprint sampling and capacity-driven plan differences separately. Compare discrete values exactly and floating-point values at stated tolerances.
- [ ] **No-random and fixed transforms:** Send identical real crops through both native pipelines with random stages disabled, then replay the same explicit spatial and intensity parameters individually. Check images, masks, and auxiliary targets. Synthetic disabled/flip/zoom/rotation comparisons passed on matched-parity crops; real inputs, intensity transforms, and mixed-parity borders remain open.
- [ ] **Training math:** Verify SGD, clipping, polynomial LR at each epoch, loss values and gradients, deep-supervision weights, and pooled Dice on the same batches and update schedule. Account for the documented Dice loss constant offset and different CE input conventions. Extend the passing fixed-logit and one-update checks to matched multi-step trajectories; compare stochastic fits across folds/seeds rather than requiring the same Dice at every epoch.
- [ ] **Masked region BCE:** Confirm whether to adopt the native nnU-Net 2.9.2 reduction (mean over valid voxels and regions). MedicAI currently divides by valid voxels only; the fixed-input audit reports the native difference separately from its scale-matched control.
- [ ] **Inference and cleanup:** Replay the same checkpoint outputs or frozen logits through window aggregation, TTA, source-space export, and postprocessing. Check shared geometry, logits/probabilities, hard masks, and selected cleanup on held-out cases. ACDC production export passes on the archived fold; verify the remaining cohorts and stages separately.
- [ ] **JAX fast-path default:** Before promoting the combined shuffle decoder and shared voting, verify held-out per-region Dice across matched runs plus warm fit speed and cold-start memory. Existing tensor and timing checks are not a full quality comparison.

Fixed-input replay covers all nine real cohorts. Forced zoom and rotation
still differ on mixed-parity crops in production; a benchmark-only affine
center correction matched all 12 archived mixed-parity comparisons on
five cohorts. Same-parity BraTS rotation and Spleen zoom still have small
image-only differences. The shared-projection audit matched 144 JAX JIT
updates against upstream, including clipping and the epoch LR schedule.
These are bounded checks, not a matched full-network training sign-off.

#### Pre-fit And Crop Gaps

- [x] Verify the final-head planning proxy on BTCV and five regression cohorts, and at all 136 sampled plain/ResEnc M boundary entries. The BTCV low-res patch now matches without changing training deep supervision.
- [ ] Close the exact categorical cache gate on sampled Spleen and Vesuvius (one slice-wise and 20 low-res voxels, respectively). The shared-input replay explains all 21 as exact membership ties split by upstream FP64 rounding. Decide how to handle that numerical difference without hiding unrelated label mismatches.
- [x] Verify Vesuvius native CT calibration at both 3D resolutions and slice-wise `2d`. CT statistics match upstream without injecting them; the low-res image max error is `1.43e-6` and the other sampled images match exactly. The ignore ID is still distinct in labels.
- [x] Implement the largest-membership vote, nearest-label tie rule, synthetic padding through resampling, and positive-ID CT calibration. Local regressions preserve source ignore IDs and rebuild stale categorical caches.
- [x] Verify mixed odd/even crop origins on deterministic synthetic JAX JIT fixtures. All 15 fixed augmentation cases passed without changing generic `CenterCrop` behavior.
- [ ] Verify cropped real patches and forced affine behavior on mixed-parity and padded inputs.
- [ ] Verify cache invalidation after fingerprint, plan, or resampling changes. BUSI's benign, malignant and normal samples now pass cache parity; the full per-cohort workflow sign-off remains open.

Multi-host (multiple machines), multi-process training, uneven device
shards, and automatic hardware memory probing are outside the current
checklist. MedicAI will not reproduce the upstream CLI. Matching its public
API or reproducing its RNG bit-for-bit is not a workflow requirement.

## Evidence

- [Public validation summary](../../../docs/misc/nnunet.md)
- [Runnable benchmark index](../../../benchmarks/trainer_benchmark/nnunet/README.md)
- [Planner and preprocessing audits](../../../benchmarks/trainer_benchmark/nnunet/nnunet_plan_parity.md)
- [Native 2D batch augmentation benchmark](../../../benchmarks/trainer_benchmark/nnunet/RESULTS.md#native-2d-batch-augmentation)
- [Real Lung CT cascade smoke test](../../../benchmarks/trainer_benchmark/nnunet/RESULTS.md#native-lung-ct-cascade)
- [Interrupted NIfTI training checks](../../../benchmarks/trainer_benchmark/nnunet/RESULTS.md#interrupted-3d-nifti-training)
- [Real BraTS postprocessing and export comparison](../../../benchmarks/trainer_benchmark/nnunet/RESULTS.md#shared-mask-postprocessing-parity)
- [Shared-patch sliding-window comparison](../../../benchmarks/trainer_benchmark/nnunet/RESULTS.md#shared-patch-sliding-window-parity)
- [Resident forward, transfers, and GPU TTA](../../../benchmarks/trainer_benchmark/nnunet/RESULTS.md#resident-forward-transfers-and-gpu-tta)
- [Trained source-space inference](../../../benchmarks/trainer_benchmark/nnunet/RESULTS.md#trained-source-space-inference)
- [Native-patch Kaggle memory probe](https://www.kaggle.com/code/ipythonx/medicai-nnunet-native-ct-cascade-memory-probe/versions/1)
- [Unmodified-plan Kaggle capacity probe](https://www.kaggle.com/code/ipythonx/medicai-nnunet-native-ct-cascade-memory-probe/versions/2)
- [Full-intensity Kaggle capacity probe](https://www.kaggle.com/code/ipythonx/medicai-nnunet-native-ct-cascade-memory-probe/versions/3)
