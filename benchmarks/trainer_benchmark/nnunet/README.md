# nnU-Net Trainer Benchmarks

Run these developer tools from the repository root. They are not part of the
`medicai` package API. Install `.[dev,nnunet]` and set `KERAS_BACKEND` before
importing Keras. The development extra pins upstream nnU-Net and brings in
PyTorch. It uses [2.9.2](https://pypi.org/project/nnunetv2/2.9.2/) on Python
3.11+ and [2.8.1](https://pypi.org/project/nnunetv2/2.8.1/) on Python 3.10.
Use the recorded versions and revisions to reproduce historical results.
Real-data runs take local data paths; no datasets or trained weights are bundled.

| Folder | Purpose |
| --- | --- |
| `planning/` | Fingerprint, planning, and preprocessing parity and capacity studies |
| `augmentation/` | Patch sampling, transforms, and input pipeline measurements |
| `training/` | Training math, backend performance, and distribution |
| `inference/` | Sliding windows, TTA, export, and postprocessing |
| `workflows/` | End-to-end comparisons and dataset-specific replays, including `workflows/acdc/` |
| `common/` | Shared fixtures, trace helpers, and benchmark-only recipes |
| `tests/` | Parity and performance harness tests; no dataset downloads or full benchmark runs |

Run an entry point with `python -m benchmarks.trainer_benchmark.nnunet.<group>.<name>`
and `--help`. Run the benchmark tests separately from the library suite:

```bash
python -m pytest benchmarks/trainer_benchmark/nnunet/tests
```

Start with fixed-input parity before comparing independent fits. Record the
revision, dataset and fold, plan, precision, TTA, and input digest. Compare
warm inference and training separately from startup, and distinguish process
VRAM from the backend allocator's live and reserved bytes. Use `tta=[]` for
no-TTA comparisons. The [experiment history](RESULTS.md) includes past
protocols, results, and caveats; the [public evidence summary](../../../docs/misc/nnunet.md)
distills the findings independently of any runner.

The fixed-input training audit needs no image data or GPU:

```bash
KERAS_BACKEND=torch python -m benchmarks.trainer_benchmark.nnunet.training.nnunet_training_math \
  --output tmp/nnunet_training_math.json
```

For masked region targets, the current upstream baseline divides BCE by valid
voxels times region count. MedicAI divides by valid voxels. The audit reports
the native head-loss difference and uses an explicitly reweighted upstream
control for loss, gradient, and optimizer comparisons. A matching control does
not establish native parity for these targets.

## Workflow and parity

| Script | Purpose |
| --- | --- |
| [`nnunet_training_math.py`](training/nnunet_training_math.py) | Compare upstream and MedicAI loss, gradients, deep-supervision weighting, pooled Dice, and one SGD update on deterministic inputs. |
| [`nnunet_update_parity.py`](training/nnunet_update_parity.py) | Replay shared batches and initial projection weights for multiple epochs through the production MedicAI trainer and upstream loss/SGD. Record every update, momentum, running loss, pooled Dice, LR, and reference clipping events. This does not compare full-network training quality. |
| [`nnunet_heart_forward_parity.py`](training/nnunet_heart_forward_parity.py) | Compare shared-weight plain U-Net features and every head on an MSD Heart patch, with optional frozen FP32 SGD updates. The shared-state and shared-gradient controls separate numerical accumulation from optimizer behavior. Both arms use matched two-channel heads. |
| [`nnunet_paired_heart.py`](workflows/nnunet_paired_heart.py) | Stage matching MSD Heart or Spleen splits for separate upstream and MedicAI GPU fits. Compare native plans, score held-out NIfTI on the source grid, and report warm epoch time. The Spleen refit can export a reserved case without including it in the training pool. |
| [`nnunet_heart_fit_profile.py`](training/nnunet_heart_fit_profile.py) | Optional `--profile-fit` instruments the paired Heart runners instead of exporting predictions. It records actual iterator waits, train and validation walls, and epoch-end/checkpoint overhead. A separate MedicAI synchronized arm reads one loss scalar per step; the unfenced arm reports host dispatch rather than GPU kernel time. |
| Heart decoder control | In the MedicAI arm of `nnunet_paired_heart.py`, `--decoder shuffle_eligible` changes only compatible 3D decoder stages. Add `--profile-fit synchronized` for timing, or omit profiling to test held-out Dice and source-space exports. The same cases, sampler, weight layout, and native inference path are retained. |
| [`nnunet_plan_parity.py`](planning/nnunet_plan_parity.py) | Compare configurations and optional preprocessing on the same manifest; see the [planning audit](nnunet_plan_parity.md). |
| [`nnunet_prefit_parity.py`](planning/nnunet_prefit_parity.py) | Audit bounded real-data cohorts with both native fingerprints/planners and preprocessed caches (adapters in `nnunet_parity_inputs.py`). Report the first measured difference; compare voxel values only on matching output grids. With `--isolate-preprocessing`, replay the resamplers on identical cropped labels and compare CT images with shared statistics. |
| [`nnunet_label_tie_replay.py`](planning/nnunet_label_tie_replay.py) | Reproduce the residual Spleen and Vesuvius mask differences on their frozen grids. Record output coordinates, exact half-pixel weights, upstream FP64 memberships, nearest IDs, and whether the reconstructed votes explain the native outputs. |
| [`nnunet_real_patch_parity.py`](augmentation/nnunet_real_patch_parity.py) | Archive one shared preprocessed case's deterministic real crops. Compare disabled augmentation, fixed flip/zoom/rotation, brightness/contrast/gamma, and final and auxiliary targets. Includes padded, mixed-parity and ignored crops where applicable; the masked normalization augmentation and native batch staging are not part of this probe. |
| [`nnunet_affine_center_parity.py`](augmentation/nnunet_affine_center_parity.py) | Reuse checksum-verified real-patch archives to compare the production affine with a benchmark-only half-voxel correction. Check image, raw labels, and padding separately without changing integer crops or production transforms. |
| [`nnunet_planner_boundaries.py`](planning/nnunet_planner_boundaries.py) | CPU-only planner sweeps on identical synthetic fingerprints; refine patch-budget and cascade transitions and report the two adjacent inputs. |
| [`nnunet_shared_brats_artifacts.py`](inference/nnunet_shared_brats_artifacts.py) | Train upstream once and freeze held-out logits, masks, geometry, and case identities for reproduction. |
| [`nnunet_sliding_window_parity.py`](inference/nnunet_sliding_window_parity.py) | Run both window plans on the same upstream network and compare stitched scores against an FP32 reference. |
| [`nnunet_export_parity.py`](inference/nnunet_export_parity.py) | Replay frozen logits through both source-space exporters and compare masks, probabilities, and geometry. |
| [`nnunet_postprocessing_parity.py`](inference/nnunet_postprocessing_parity.py) | Fit and replay connected-component rules on shared masks, separating rule selection and replay cases. |
| [`nnunet_cascade.py`](workflows/nnunet_cascade.py) | Verify the BraTS cascade from held-out low-resolution priors to prediction of a new case. |
| [`nnunet_ct_cascade.py`](workflows/nnunet_ct_cascade.py) | Exercise real CT cascade fit, memory, checkpoints, and cache-free source-space prediction. |
| [`nnunet_thick_slice.py`](workflows/nnunet_thick_slice.py) | Run an anisotropic prostate MRI workflow and verify coarse-axis resampling and export. |
| [`nnunet_nifti_resume.py`](workflows/nnunet_nifti_resume.py) | Interrupt and resume a real 3D fit, then reload weights and verify NIfTI export. |

For a bounded Spleen comparison, run `nnunet_paired_heart` with
`--cohort spleen --cases 10 --folds 5 --epochs 3 --steps 24 --val-steps 6`.
Run the `prepare` stage against the MSD source (or let it fetch the pinned
archive when the input directory has no labeled cohort). Then run
`upstream`, `medicai`, and optionally `refit` in separate processes with the
same work directory. Both numbered-fold fits score the same held-out cases.
The MedicAI refit instead validates checkpoint loading, source geometry, and
label IDs on a reserved eleventh image. Differences in native plans remain
visible in the preparation report; such runs do not establish matched speed.

## Training and inference performance

| Script | Purpose |
| --- | --- |
| [`nnunet_batched_sliding_window.py`](inference/nnunet_batched_sliding_window.py) | Compare eager/compiled tile calls and dedicated CPU stitching; isolate blending with frozen tile replay. |
| [`nnunet_inference_stages.py`](inference/nnunet_inference_stages.py) | Run independent upstream, resident forward, transfer, full-window, and GPU TTA checks against a shared preprocessed case. |
| [`nnunet_trained_inference.py`](inference/nnunet_trained_inference.py) | Reuse trained BraTS checkpoints to profile Keras tile calls, device-side stitching and mask-only versus probability export. |
| [`nnunet_mirror_scaling.py`](inference/nnunet_mirror_scaling.py) | Compare one versus eight mirror views using upstream and MedicAI on the same preprocessed BraTS volume and eight-tile grid. |
| [`nnunet_upstream_stitch_profile.py`](inference/nnunet_upstream_stitch_profile.py) | Time native upstream no-TTA prediction and replay frozen resident tile scores through the same stitcher. |
| [`nnunet_acdc_export_replay.py`](workflows/acdc/nnunet_acdc_export_replay.py) | Freeze one upstream ACDC fold's held-out multiclass logits and replay export and patient-disjoint cleanup. |
| [`nnunet_acdc_logit_precision.py`](workflows/acdc/nnunet_acdc_logit_precision.py) | Isolate interpolation errors from softmax on archived ACDC logits. Compare the current export and prior resize grids with an FP64 reference. |
| [`nnunet_keras_stitching.py`](inference/nnunet_keras_stitching.py) | Benchmark-only compiled Keras loop for full-volume FP32 blending; used by the trained inference runner. |
| [`nnunet_workflow_timing.py`](workflows/nnunet_workflow_timing.py) | Compare end-to-end stages on matched upstream CUDA, MedicAI JAX, and MedicAI Torch workflows. |
| [`nnunet_planner_fit_memory.py`](planning/nnunet_planner_fit_memory.py) | Compare sampled GPU memory for current and final-head-estimate boundary plans, using real deep-supervision training steps on resident synthetic inputs. |
| [`nnunet_real_planner_memory.py`](planning/nnunet_real_planner_memory.py) | Sweep real ACDC and native DRIVE fingerprints for patch/batch changes, then profile isolated fits on the selected real-data plans. |
| [`nnunet_drive_distributed.py`](training/nnunet_drive_distributed.py) | Compare one- and two-GPU DRIVE fits at equal step or patch budgets. Select a held-out split with `--fold`. Use `--resume` to measure `BackupAndRestore` separately from best-model saves and `--score-epochs` to evaluate recovery snapshots after training. |
| [`nnunet_drive_time_to_dice.py`](training/nnunet_drive_time_to_dice.py) | Summarize two matched DRIVE reports (`single.json global.json`). Report when each run first reaches the chosen full-image Dice thresholds at a measured snapshot, without interpolating. |
| [`nnunet_drive_resident_batch.py`](training/nnunet_drive_resident_batch.py) | Freeze one real DRIVE batch on the host, then compare Keras resident steps for either six-patch half or the full batch on one GPU, and the same full batch sharded `6 + 6` on two GPUs. Run each device assignment in a fresh process. |
| [`nnunet_drive_upstream.py`](training/nnunet_drive_upstream.py) | Plan the same losslessly staged DRIVE training images in upstream and measure a short native ResEnc M fit on its selected batch. |
| [`nnunet_drive_memory_stages.py`](training/nnunet_drive_memory_stages.py) | Freeze real DRIVE patches and profile loader, model training, validation, and validation after training in separate JAX processes. |
| [`nnunet_drive_fit_replay.py`](training/nnunet_drive_fit_replay.py) | Compare live and frozen Grain streams under the same full DRIVE fit, with and without per-batch synchronization. |
| [`nnunet_planner_full_fit.py`](planning/nnunet_planner_full_fit.py) | Test the same boundary plans through shared volumetric caches, Grain, default augmentation, and `pipeline.fit()`; isolate loader-only RSS. |
| [`nnunet_paired_brats.py`](workflows/nnunet_paired_brats.py) | Compare upstream and MedicAI on bounded matched BraTS folds; common fixture, timing, and provenance utilities. |
| [`nnunet_paired_acdc.py`](workflows/nnunet_paired_acdc.py) | Compare native 2D and 3D plans and small multiclass fits on the same patient-grouped ACDC split. |
| [`nnunet_acdc_long_fold.py`](workflows/acdc/nnunet_acdc_long_fold.py) | Run a longer paired 3D ACDC fold with the same source files and patient split. Use `medicai` for uninterrupted training or `start` and `resume` in separate processes to verify recovery. Run `medicai --ce-mode logits` and `medicai --ce-mode clipped` on one workspace for a held-out loss comparison with separate checkpoints and scores. |
| [`nnunet_acdc_epoch_probe.py`](workflows/acdc/nnunet_acdc_epoch_probe.py) | Freeze one unaugmented batch from every held-out frame. Pass the probe workspace to `nnunet_acdc_long_fold.py --epoch-probe` for `upstream` first and then `medicai` (using the probe's `medicai` subdirectory). Share and verify starting weights; log per-class prediction, target, overlap, Dice, recall, and the confusion matrix on identical patches every epoch while keeping the native training streams. |
| [`nnunet_acdc_frozen_fit.py`](workflows/acdc/nnunet_acdc_frozen_fit.py) | Replay identical ACDC batches and deep-supervision targets through both native training steps. The short probe uses two foreground-complete batches; `--epochs 8 --steps 64 --batches 64` covers all training frames with a shared polynomial schedule, fixed patch validation, and final held-out source-space Dice. |
| [`nnunet_acdc_stream_crossover.py`](workflows/acdc/nnunet_acdc_stream_crossover.py) | Capture both native, augmented ACDC training streams using `capture_medicai` and `capture_upstream`. Run `medicai` and `upstream` each with both `--stream` choices to check whether differences follow the captured inputs or the training engine. |
| [`nnunet_acdc_class_exposure.py`](workflows/acdc/nnunet_acdc_class_exposure.py) | Run `medicai` and `upstream` on the same ACDC fixture and patient split in separate CPU processes. Report trace counts by foreground-forced slot for expanded crops, unwarped centers, final targets, and deep-supervision targets. Crops are independently sampled, not paired voxel by voxel. No model or patch archive is created. |
| [`nnunet_acdc_full_network_replay.py`](workflows/acdc/nnunet_acdc_full_network_replay.py) | Run `freeze`, `upstream`, and `medicai` in order on the corrected ACDC fixture. With `--shared-state`, restore mapped weights and SGD momentum before the second update. Use `--objective logits` on the MedicAI arm for the stable CE control and `--precision mixed_float16` on both arms for AMP, including scale and skipped-update reporting. All reference arrays stay in scratch. |
| [`nnunet_augmentation_parity.py`](augmentation/nnunet_augmentation_parity.py) | Compare native 2D, 3D, and dummy-2D tensors from both libraries on identical synthetic patches. Disable randomness, then force a flip, zoom, and in-plane rotation individually and compare images, masks, and deep-supervision targets. Requires upstream nnU-Net and batchgeneratorsv2. |
| [`nnunet_acdc_cache_audit.py`](workflows/acdc/nnunet_acdc_cache_audit.py) | Compare crop, spacing, and axes before computing voxelwise image error and foreground label agreement on the native ACDC caches. No model fit is required. |
| [`nnunet_acdc_augmentation_ablation.py`](workflows/acdc/nnunet_acdc_augmentation_ablation.py) | Apply no augmentation, MedicAI augmentation, and stock upstream augmentation to copies of the same captured crops. Replay each variant using the same upstream network initialization and schedule. |
| [`nnunet_cuda_trace.py`](training/nnunet_cuda_trace.py) | Summarize kernel activity from an Nsight SQLite export without double-counting overlap. For a warm two-GPU capture, add `--steps N` to pair matching NCCL kernel sequences and separate pre-peer, joint, and tail activity. Use `--resident-nvtx` in the DRIVE runner to mark the replay trial. |
| [`nnunet_resident_step.py`](training/nnunet_resident_step.py) | Measure synchronized forward and update time with matched patches already on the accelerator. |
| [`nnunet_matched_backend.py`](training/nnunet_matched_backend.py) | Compare the same MedicAI network, inputs, and objective across Keras backends. |
| [`nnunet_backend_training.py`](training/nnunet_backend_training.py) | Compare backend training using live Grain or prebuilt batches; can isolate Keras version effects. |
| [`nnunet_backend_comparison.py`](training/nnunet_backend_comparison.py) | Summarize saved backend epoch profiles without rerunning training. |
| [`nnunet_jax_compile_comparison.py`](training/nnunet_jax_compile_comparison.py) | Compare cold compilation, cached execution, and reduced autotuning in JAX. |
| [`nnunet_operator_profile.py`](training/nnunet_operator_profile.py) | Time representative 3D operators and localize model-side bottlenecks. |
| [`nnunet_jax_transpose_control.py`](training/nnunet_jax_transpose_control.py) | Compare Keras and native JAX transpose convolutions, including the explicit-padding control. |
| [`nnunet_jax_decoder_memory.py`](training/nnunet_jax_decoder_memory.py) | Compare cold and warm decoder memory for matched JAX candidates. |
| [`nnunet_jax_padded_fit.py`](training/nnunet_jax_padded_fit.py) | Compare resident JAX training with the native and padded decoders. |
| [`nnunet_jax_padded_quality.py`](training/nnunet_jax_padded_quality.py) | Screen decoder changes using held-out source-space Dice and matched consumed batches. |
| [`nnunet_jax_inference_drift.py`](training/nnunet_jax_inference_drift.py) | Distinguish native repeat variability from decoder candidate output drift. |

For the ACDC historical-start control, first run the `medicai` arm with
`--epoch-probe` and `--capture-epoch-initial` pointing to a JSON file containing
the `initial_state` object from the v4 logits-CE report. The run stops before
its first update and only writes the shared archive if the state matches. Then
run `upstream`, followed by `medicai`, with `--epoch-probe` alone. Without the
capture step, upstream supplies the shared initialization as before.

## Loading, augmentation, and resampling

| Script | Purpose |
| --- | --- |
| [`nnunet_native_2d_batch_augmentation.py`](augmentation/nnunet_native_2d_batch_augmentation.py) | Compare keyed patch augmentation with native 2D batch augmentation, including throughput and host RSS. |
| [`nnunet_loader_stages.py`](augmentation/nnunet_loader_stages.py) | Attribute production Grain input wait, patch preparation, and device staging. |
| [`nnunet_fit_batches.py`](common/nnunet_fit_batches.py) | Record and replay the exact batches consumed by a live training run. |
| [`nnunet_augmentation_profile.py`](augmentation/nnunet_augmentation_profile.py) | Measure matched patch streams with and without intensity augmentation. |
| [`nnunet_augmentation_jit.py`](augmentation/nnunet_augmentation_jit.py) | Compare eager and compiled augmentation on the same JAX CPU inputs. |
| [`nnunet_augmentation_stages.py`](augmentation/nnunet_augmentation_stages.py) | Isolate individual intensity stages on a common JAX patch. |
| [`nnunet_augmentation_kernels.py`](augmentation/nnunet_augmentation_kernels.py) | Profile specific augmentation kernels on deterministic BraTS crops. |
| [`nnunet_spatial_warp.py`](augmentation/nnunet_spatial_warp.py) | Separate image interpolation and categorical voting cost. |
| [`nnunet_center_fit.py`](augmentation/nnunet_center_fit.py) | Assess center-output affine behavior in the real loader and fit. |
| [`nnunet_categorical_vote.py`](augmentation/nnunet_categorical_vote.py) | Compare reference and shared-neighbor label voting with exact mask comparisons. |
| [`nnunet_vote_live.py`](augmentation/nnunet_vote_live.py) | Measure vote candidates in live streams, including input wait and host memory. |
| [`nnunet_resampling_profile.py`](planning/nnunet_resampling_profile.py) | Measure one image resampler in a fresh process, separating setup from warm performance. |
| [`nnunet_spline_reference.py`](planning/nnunet_spline_reference.py) | Validate the Keras cubic-spline experiment against a scikit-image reference. |
| [`recipes.py`](common/recipes.py) | Isolate spatial-only and linear comparison settings from the public pipeline API. |
