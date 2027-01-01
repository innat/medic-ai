import json
import logging
import math
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from pathlib import Path
from typing import Any, Literal

import keras
import numpy as np

from medicai.trainers.nnunet.cascade import (
    _CASCADE,
    _FULLRES,
    _LOWRES,
    cascade_inputs,
    predict_cascade_input,
    prepare_cascade,
)
from medicai.trainers.nnunet.inference.ensembling import average_archives, write_source_segmentation
from medicai.trainers.nnunet.inference.evaluation import evaluate_fold
from medicai.trainers.nnunet.inference.postprocessing import fit_component_rules, replay_recipe
from medicai.trainers.nnunet.inference.predictor import (
    _CHECKPOINT_FILES,
    _NIFTI_EXTENSIONS,
    decode,
    ensemble_contract,
    export_prediction,
    predict_volume,
    prediction_paths,
    prepare_volume,
    resolve_predict_folds,
)
from medicai.trainers.nnunet.inference.selection import select_configuration
from medicai.trainers.nnunet.inference.tta import DEFAULT_TTA, TTAConfig, normalize_tta
from medicai.trainers.nnunet.metadata.analysis import AnalysisReport
from medicai.trainers.nnunet.metadata.fingerprint import (
    fingerprint_dataset,
    fingerprint_source_signature,
)
from medicai.trainers.nnunet.metadata.labels import padding_label_id
from medicai.trainers.nnunet.metadata.manifest import DatasetManifest
from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
from medicai.trainers.nnunet.models.unet import UNet
from medicai.trainers.nnunet.planning.planners import (
    nnUNetPlanner,
    nnUNetPlannerResEncL,
    nnUNetPlannerResEncM,
    nnUNetPlannerResEncXL,
)
from medicai.trainers.nnunet.preprocessing import (
    load_image_channels,
    preprocess_dataset,
    validate_label_alignment,
)
from medicai.trainers.nnunet.sampling.dataset import (
    build_pygrain_dataset,
    nnUNetDataset,
)
from medicai.trainers.nnunet.source_geometry import ArrayGeometry
from medicai.trainers.nnunet.splits import (
    CrossValidationConfig,
    generate_custom_splits,
    generate_splits,
    load_splits,
    save_splits,
    validate_splits,
)
from medicai.trainers.nnunet.training.distribution import (
    BatchPolicy,
    active_data_parallel,
    host_sampling_scope,
    resolve_training_batch,
)
from medicai.trainers.nnunet.training.provenance import (
    snapshot_training_inputs,
    snapshot_validation_sources,
)
from medicai.trainers.nnunet.training.specs import clone_callbacks, clone_compile_value
from medicai.trainers.nnunet.training.trainer import NetworkContext, nnUNetTrainer
from medicai.trainers.nnunet.transforms import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.transforms.spatial.axes import dummy_2d_axes
from medicai.trainers.nnunet.utils.config import (
    _LABEL_RESAMPLING_VERSION,
    _LEGACY_NORMALIZATION_VERSION,
    DatasetFingerprint,
    NetworkConfig,
    PreprocessedCaseProperties,
    TrainingConfig,
    nnUNetPlan,
)
from medicai.trainers.nnunet.utils.io import (
    collapse_single_channel,
    load_medical_image,
    normalize_layout_and_spacing,
    save_npz,
)

logger = logging.getLogger(__name__)
_DEFAULT_STEPS_PER_EPOCH = 250
_DEFAULT_VALIDATION_STEPS = 50
_DEFAULT_NUM_THREADS = 4
_DEFAULT_SEED = 12345


class nnUNetPipeline:
    """
    High-level API to run the end-to-end nnU-Net segmentation pipeline.
    """

    def __init__(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        manifest_file: str | Path | None = None,
        trainer: type[nnUNetTrainer] | nnUNetTrainer = nnUNetTrainer,
        *,
        # TODO(release-cleanup): Revisit the default after matched held-out quality
        # and cold-start memory checks of the combined decoder and voting path.
        jax_fast_training: bool = False,
    ) -> None:
        """Set up dataset paths and the built-in training recipe.

        Args:
            input_path: Workspace containing the manifest, plan, and cache.
            output_path: Output directory. Defaults to ``input_path / "outputs"``.
            manifest_file: Manifest path. Defaults to ``input_path / "manifest.json"``.
            trainer: Trainer subclass or a model-free trainer recipe instance.
            jax_fast_training: Use the shuffle decoder and shared label voting
                on JAX with supported 3D full-resolution plans and the built-in network hook.
                Unsupported plans and backends keep their native training path.
        """
        if not isinstance(jax_fast_training, bool):
            raise TypeError("jax_fast_training must be a boolean.")

        self._jax_fast_training = jax_fast_training
        self.input_path = Path(input_path)
        self.output_path = Path(output_path) if output_path else self.input_path / "outputs"

        self.manifest_file = (
            Path(manifest_file) if manifest_file else self.input_path / "manifest.json"
        )
        self.configuration = "3d_fullres"
        self._configuration_explicit = False

        if isinstance(trainer, type):
            if not issubclass(trainer, nnUNetTrainer):
                raise TypeError("trainer must be nnUNetTrainer or one of its subclasses.")
        elif not isinstance(trainer, nnUNetTrainer) or not getattr(trainer, "_recipe_mode", False):
            raise TypeError(
                "trainer must be an nnUNetTrainer subclass or a recipe instance "
                "created without a model."
            )

        self._compiled_trainer = None
        self._compile_kwargs = {}
        self._trainer_class = trainer if isinstance(trainer, type) else type(trainer)
        if (
            jax_fast_training
            and self._trainer_class.create_network is not nnUNetTrainer.create_network
        ):
            raise ValueError("jax_fast_training requires the built-in create_network hook.")

        self._trainer_recipe = trainer if isinstance(trainer, nnUNetTrainer) else None
        self.template_model = None

        self.fingerprint_path = self.input_path / "dataset_fingerprint.json"
        self.plan_path = self.input_path / "nnunet_plans.json"
        self.preprocessed_dir = self.input_path / "preprocessed"
        self._analyzed_fingerprint: DatasetFingerprint | None = None

    def set_configuration(self, configuration: str) -> None:
        """Select a saved planner configuration and invalidate model state.

        Configuration selection is a pipeline decision, not a Keras compile
        option. Changing it discards the template and compiled model because
        their input shape, output structure, and loss contract may change.
        """
        if not self.plan_path.is_file():
            raise FileNotFoundError(f"Plan not found: {self.plan_path}")

        plan = nnUNetPlan.from_json(self.plan_path)
        if configuration not in plan.configurations:
            raise ValueError(
                f"Configuration {configuration!r} is not in the saved plan; "
                f"available configurations: {', '.join(plan.configurations)}."
            )

        if configuration != self.configuration:
            self.configuration = configuration
            self.template_model = None
            self._compiled_trainer = None
            self._compile_kwargs = {}
        self._configuration_explicit = True

    def build(self):
        """Build and return an uncompiled plan-derived template model.

        The template is intended for inspection, shape validation, and model
        summaries. It is never used as a fold-training model; :meth:`fit`
        creates a fresh model and trainer state for each fold.
        """
        if not self.plan_path.is_file():
            raise FileNotFoundError(f"Plan not found: {self.plan_path}")
        plan = nnUNetPlan.from_json(self.plan_path)
        self._sync_configuration(plan)
        train_config = TrainingConfig(
            n_epochs=1000,
            iters_per_epoch=_DEFAULT_STEPS_PER_EPOCH,
            checkpoint_dir=str(self.output_path),
        )
        template_trainer = self._create_trainer(
            plan=plan,
            train_config=train_config,
            fold=0,
        )
        self.template_model = template_trainer.model
        return self.template_model

    def _uses_jax_fast_training(self, configuration: str, cfg: NetworkConfig) -> bool:
        return (
            self._jax_fast_training
            and configuration == _FULLRES
            and keras.config.backend() == "jax"
            and cfg.spatial_dims == 3
            and cfg.n_pooling > 0
            and not dummy_2d_axes(cfg.patch_size, cfg.target_spacing)
            and all(tuple(strides) == (2, 2, 2) for strides in cfg.pool_op_kernel_sizes)
        )

    def _create_trainer(
        self,
        *,
        plan,
        train_config,
        fold: int | Literal["all"],
    ) -> nnUNetTrainer:
        """Create a fresh trainer and route network construction through it."""
        plan_config = plan.get_configuration(self.configuration)
        default_model = build_unet_from_config(plan_config)
        if self._trainer_recipe is not None:
            trainer = self._trainer_recipe.create_runtime(
                model=default_model,
                train_dataset=None,
                val_dataset=None,
                plan=plan,
                train_config=train_config,
                fold=fold,
                configuration=self.configuration,
            )
        else:
            trainer = self._trainer_class(
                model=default_model,
                train_dataset=None,
                val_dataset=None,
                plan=plan,
                train_config=train_config,
                fold=fold,
                configuration=self.configuration,
                compile_kwargs=None,
                auto_compile=False,
            )
        context = NetworkContext(
            plan=plan,
            plan_config=plan_config,
            configuration=self.configuration,
            jax_shuffle_upsampling=self._uses_jax_fast_training(self.configuration, plan_config),
        )
        trainer.model = trainer.create_network(context)
        trainer.network_context = context
        trainer.architecture = trainer.architecture_config(context)
        trainer.output_spec = trainer.derive_output_spec()
        return trainer

    def setup(self) -> None:
        self.plan()
        self.preprocess()

    def analyze(self) -> AnalysisReport:
        """Validate a manifest-backed dataset and compute a non-persisted fingerprint.

        This method reads source images and labels but does not write into the
        dataset directory. Invalid cases are collected into the report; a
        fingerprint is computed only when all validation checks pass. A later
        ``plan()`` call can reuse the result if the sources have not changed.
        """
        manifest = self._read_manifest_for_analysis()
        return self._analyze_manifest(manifest, fingerprint_source_signature(manifest))

    def _read_manifest_for_analysis(self) -> DatasetManifest:
        if not self.manifest_file.is_file():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_file}")
        return DatasetManifest.from_json(self.manifest_file)

    def _analyze_manifest(
        self, manifest: DatasetManifest, source_signature: str | None
    ) -> AnalysisReport:
        self._analyzed_fingerprint = None
        errors = []
        warnings = []
        declared_label_ids = set(manifest.task.class_names.values())
        allowed_label_ids = declared_label_ids | set(manifest.ignore_class_ids)
        class_voxel_counts = {label_id: 0 for label_id in declared_label_ids}
        region_voxel_counts = {name: 0 for name in manifest.task.regions}
        labeled_voxel_count = 0

        for item in manifest.items:
            missing_images = [path for path in item.images if not Path(path).is_file()]
            if missing_images:
                errors.append(f"Case {item.case_id}: missing image file(s): {missing_images}.")
                continue
            if not Path(item.label).is_file():
                errors.append(f"Case {item.case_id}: missing label file: {item.label}.")
                continue

            try:
                images, spacing, shape, spatial_dims, affine = load_image_channels(
                    item.images,
                    original_spacing_override=item.spacing,
                    image_layout=item.image_layout or manifest.image_layout,
                )
                if manifest.spatial_dims == 2 and (
                    spatial_dims != 2 or len(images) != len(manifest.channel_names)
                ):
                    raise ValueError("Native 2D image channels must match TaskSpec.channel_names.")
                validate_label_alignment(
                    label_path=item.label,
                    image_shape=shape,
                    image_affine=affine,
                    spatial_dims=spatial_dims,
                    original_spacing=spacing,
                    original_spacing_override=item.spacing,
                    label_layout=item.label_layout or manifest.label_layout,
                )
            except Exception as exc:
                errors.append(f"Case {item.case_id}: {exc}")
                continue

            try:
                label, _, _, label_spacing = load_medical_image(item.label)
                label, _ = normalize_layout_and_spacing(
                    label,
                    spatial_dims,
                    spacing=item.spacing if item.spacing is not None else label_spacing,
                    layout=item.label_layout or manifest.label_layout,
                )
                label = collapse_single_channel(label, spatial_dims)
                if not np.issubdtype(label.dtype, np.number) or not np.all(np.isfinite(label)):
                    raise ValueError("label values must be finite numeric values.")
                if not np.all(label == np.floor(label)):
                    raise ValueError("categorical label maps must contain integer-valued IDs.")
                label_ids, label_counts = np.unique(label, return_counts=True)
                case_label_counts = {
                    int(label_id): int(count)
                    for label_id, count in zip(label_ids, label_counts, strict=True)
                }
                actual_label_ids = set(case_label_counts)
                unexpected = sorted(actual_label_ids - allowed_label_ids)
                if unexpected:
                    errors.append(
                        f"Case {item.case_id}: label {item.label} contains undeclared "
                        f"label ID(s) {unexpected}; declared IDs are "
                        f"{sorted(allowed_label_ids)}."
                    )
                elif not (actual_label_ids - {0, *manifest.ignore_class_ids}):
                    warnings.append(f"Case {item.case_id}: label contains no foreground voxels.")
                if not unexpected:
                    labeled_voxel_count += sum(
                        count
                        for label_id, count in case_label_counts.items()
                        if label_id not in manifest.ignore_class_ids
                    )
                    for label_id, count in case_label_counts.items():
                        if label_id in class_voxel_counts:
                            class_voxel_counts[label_id] += count
                    if manifest.task.task_type == "region_based":
                        for name, member_ids in manifest.task.regions.items():
                            region_voxel_counts[name] += sum(
                                count
                                for label_id, count in case_label_counts.items()
                                if label_id in member_ids
                            )
            except Exception as exc:
                errors.append(f"Case {item.case_id}: unable to validate label values: {exc}")

        fingerprint = None
        recommendations = []
        if labeled_voxel_count:
            missing_classes = [
                name
                for name, label_id in manifest.task.class_names.items()
                if label_id != 0 and class_voxel_counts[label_id] == 0
            ]
            if missing_classes:
                warnings.append(
                    "No train/validation voxels found for declared class(es): "
                    f"{missing_classes}."
                )
            missing_regions = [name for name, count in region_voxel_counts.items() if count == 0]
            if missing_regions:
                warnings.append(
                    "No train/validation voxels found for declared region(s): "
                    f"{missing_regions}."
                )
        if not errors:
            try:
                if source_signature is None:
                    raise OSError("Unable to verify the contents of the dataset source files.")
                fingerprint = fingerprint_dataset(manifest=manifest)
                fingerprint.source_signature = source_signature
                self._analyzed_fingerprint = deepcopy(fingerprint)
                if fingerprint.is_anisotropic:
                    recommendations.append(
                        "The dataset is anisotropic; compare the planned 2D and 3D configurations."
                    )
                if manifest.task.task_type == "region_based":
                    recommendations.append(
                        "Inspect per-region validation metrics and preserve overlapping region probabilities."
                    )
            except Exception as exc:
                errors.append(f"Fingerprint computation failed: {exc}")

        return AnalysisReport(
            errors=errors,
            warnings=warnings,
            recommendations=recommendations,
            fingerprint=fingerprint,
            class_prevalence={
                name: class_voxel_counts[label_id] / max(labeled_voxel_count, 1)
                for name, label_id in manifest.task.class_names.items()
            },
            region_prevalence={
                name: count / max(labeled_voxel_count, 1)
                for name, count in region_voxel_counts.items()
            },
        )

    def fingerprint(self) -> DatasetFingerprint:
        """Revalidate the manifest's raw cases and save their dataset fingerprint.

        Returns:
            Fingerprint computed from the task and cases in the manifest.

        Raises:
            ValueError: If dataset validation fails.
            RuntimeError: If analysis does not produce a fingerprint.
        """
        report = self.analyze()
        report.raise_if_errors()
        fingerprint = report.fingerprint
        if fingerprint is None:
            raise RuntimeError("Dataset analysis did not produce a fingerprint.")
        fingerprint.to_json(self.fingerprint_path)
        return fingerprint

    def _fingerprint_for_plan(self, manifest: DatasetManifest) -> DatasetFingerprint:
        source_signature = fingerprint_source_signature(manifest)
        if source_signature is not None and self.fingerprint_path.is_file():
            saved = DatasetFingerprint.from_json(self.fingerprint_path)
            if saved.source_signature == source_signature and saved.task_type == manifest.task_type:
                return saved

        fingerprint = self._analyzed_fingerprint
        if (
            source_signature is None
            or fingerprint is None
            or fingerprint.source_signature != source_signature
            or fingerprint.task_type != manifest.task_type
        ):
            report = self._analyze_manifest(manifest, source_signature)
            report.raise_if_errors()
            fingerprint = report.fingerprint
        if fingerprint is None:
            raise RuntimeError("Dataset analysis did not produce a fingerprint.")
        fingerprint.to_json(self.fingerprint_path)
        return fingerprint

    def plan(self, planner: str | None = None) -> nnUNetPlan:
        """Derive and save every suitable configuration for this dataset.

        Preprocessing caches all planned configurations by default. Planning
        reuses a validated fingerprint only when the manifest and raw file
        contents still match; otherwise it runs analysis before writing a plan.

        Args:
            planner: Registered planner name. Defaults to ``"nnUNetPlanner"``.

        Returns:
            The saved plan, including the image interpolation recipe. Run
            preprocessing again after changing that recipe.

        Raises:
            ValueError: If dataset validation fails or a planner option is unknown.
        """
        manifest = self._read_manifest_for_analysis()
        fp = self._fingerprint_for_plan(manifest)
        planners_map = {
            "nnUNetPlanner": nnUNetPlanner,
            "nnUNetPlannerResEncM": nnUNetPlannerResEncM,
            "nnUNetPlannerResEncL": nnUNetPlannerResEncL,
            "nnUNetPlannerResEncXL": nnUNetPlannerResEncXL,
        }
        planner_name = planner or "nnUNetPlanner"
        try:
            planner_class = planners_map[planner_name]
        except KeyError as exc:
            raise ValueError(
                f"Unknown planner {planner_name!r}; available planners: {', '.join(planners_map)}."
            ) from exc
        # TODO: Add backend/device-aware memory estimation when reliable
        # discovery is available across GPU, TPU, and other accelerators.
        planner_instance = planner_class(fingerprint=fp)
        plan = planner_instance.plan()
        plan.regions = manifest.task.regions
        plan.regions_class_order = manifest.task.regions_class_order
        if {_LOWRES, _FULLRES} <= plan.configurations.keys():
            cascade = copy(plan.plan_3d_fullres)
            cascade.cascade_labels = sorted(set(manifest.task.class_names.values()) - {0})
            plan.plan_3d_cascade_fullres = cascade
        preferred = plan.network_type
        if preferred == "3d_cascade":
            preferred = "3d_fullres"
        if preferred not in plan.configurations:
            preferred = next(iter(plan.configurations))
        self.configuration = preferred
        plan.selected_configuration = preferred
        plan.to_json(self.plan_path)
        self._compiled_trainer = None
        return plan

    def _sync_configuration(self, plan: nnUNetPlan) -> None:
        """Use the configuration saved in the plan across pipeline restarts."""
        if self.manifest_file.is_file():
            task = DatasetManifest.from_json(self.manifest_file).task
            plan.task_type = task.task_type
            plan.regions = task.regions
            plan.regions_class_order = task.regions_class_order
        selected = plan.selected_configuration
        if selected is None:
            selected = plan.network_type
            if selected == "3d_cascade":
                selected = "3d_fullres"
        if selected not in plan.configurations:
            raise ValueError(
                f"Plan selects unavailable configuration {selected!r}; "
                f"available configurations: {', '.join(plan.configurations)}."
            )
        if not self._configuration_explicit:
            self.configuration = selected
        # Keep subsequent stages aligned with the configuration saved in the plan.

    def preprocess(
        self,
        configurations: str | list[str] | None = None,
        incremental: bool = True,
        num_workers: int | None = None,
    ) -> dict[str, Any]:
        """Preprocess selected plan configurations and report cache actions.

        Cache entries are reused only when source-file hashes and all
        preprocessing-relevant settings match the saved per-case properties.
        Older foreground sampling pools can be refreshed without rewriting the
        arrays; those cases appear in ``refreshed_sampling_cases`` and ``skipped_cases``.
        ``3d_cascade_fullres`` reuses the ``3d_fullres`` image cache and is
        reported under that name; its masks come from :meth:`prepare_cascade`.
        """
        if not self.plan_path.exists():
            raise FileNotFoundError(f"Plan not found: {self.plan_path}")

        fp = DatasetFingerprint.from_json(self.fingerprint_path)
        plan = nnUNetPlan.from_json(self.plan_path)
        self._sync_configuration(plan)
        if configurations is None:
            selected_configurations = list(plan.configurations)
        elif isinstance(configurations, str):
            selected_configurations = [configurations]
        else:
            selected_configurations = list(configurations)
        if not selected_configurations:
            raise ValueError("Select at least one configuration to preprocess.")
        invalid = [name for name in selected_configurations if name not in plan.configurations]
        if invalid:
            raise ValueError(
                f"Unavailable configuration(s) {invalid}; "
                f"available configurations: {', '.join(plan.configurations)}."
            )

        reports = {}
        cache_configurations = dict.fromkeys(
            _FULLRES if name == _CASCADE else name for name in selected_configurations
        )
        for configuration in cache_configurations:
            reports[configuration] = preprocess_dataset(
                manifest_file=self.manifest_file,
                fingerprint=fp,
                plan=plan,
                output_dir=self.preprocessed_dir,
                configuration=configuration,
                incremental=incremental,
                max_cases=None,
                num_workers=num_workers,
            )
        return {"configurations": reports}

    def prepare_cascade(
        self,
        *,
        checkpoint: Literal["best", "final", "latest"] = "final",
        tta: Sequence[str] = DEFAULT_TTA,
    ) -> dict[str, Any]:
        """Cache out-of-fold low-resolution predictions on the full-resolution grid.

        Preprocess ``3d_lowres`` and ``3d_fullres`` and train all low-resolution
        folds first. Each case is predicted only by the fold that held it out.
        Predictions are saved as hard label maps in planned ``(D, H, W)`` order,
        without changing the active configuration or recompiling its model.

        Args:
            checkpoint: Named checkpoint to use for every low-resolution fold.
            tta: Low-resolution test-time views: ``"mirror"`` (default) or
                ``"rot90"``. Use ``[]`` for no augmentation.

        Returns:
            Artifact manifest keyed by case ID, with source fold, checkpoint
            digest, and cache signatures for the two resolutions.

        Raises:
            FileNotFoundError: If a required plan, checkpoint, or cache is missing.
            ValueError: If the plan, folded coverage, or case geometry is incompatible.
        """
        if checkpoint not in _CHECKPOINT_FILES:
            raise ValueError("Cascade preparation requires a named checkpoint.")
        plan = nnUNetPlan.from_json(self.plan_path)
        if not {_LOWRES, _FULLRES} <= plan.configurations.keys():
            raise ValueError("Cascade preparation requires 3d_lowres and 3d_fullres plans.")
        source = self._lowres_pipeline()
        return prepare_cascade(
            manifest=DatasetManifest.from_json(self.manifest_file),
            fingerprint=DatasetFingerprint.from_json(self.fingerprint_path),
            plan=plan,
            cache_dir=self.preprocessed_dir,
            checkpoint_dir=source._configuration_directory(plan),
            checkpoint=checkpoint,
            tta=normalize_tta(tta),
            load_model=source._load_fold_model,
        )

    def _lowres_pipeline(self) -> "nnUNetPipeline":
        source = nnUNetPipeline(
            input_path=self.input_path,
            manifest_file=self.manifest_file,
            output_path=self.output_path,
            trainer=self._trainer_recipe or self._trainer_class,
        )
        source.set_configuration(_LOWRES)
        return source

    def _read_cascade_inputs(self, plan):
        return cascade_inputs(
            self.preprocessed_dir,
            plan,
            DatasetManifest.from_json(self.manifest_file),
            DatasetFingerprint.from_json(self.fingerprint_path),
        )

    def _training_augmentation_config(self, ignore_class_ids: Sequence[int]) -> AugmentationConfig:
        return AugmentationConfig(
            intensity_augmentation=True, label_fill_value=padding_label_id(ignore_class_ids)
        )

    def _build_datasets(
        self,
        plan,
        train_cfg,
        *,
        cross_validation=None,
        configuration=None,
        num_threads=_DEFAULT_NUM_THREADS,
        seed=_DEFAULT_SEED,
        validation_batches=None,
        cascade_inputs=None,
        effective_batch_size: int | None = None,
        refit: bool = False,
    ):
        if validation_batches is None:
            validation_batches = _DEFAULT_VALIDATION_STEPS
        if type(validation_batches) is not int or validation_batches < 1:
            raise ValueError("validation_steps must be a positive integer for internal validation.")
        configuration = configuration or self.configuration
        cache_configuration = _FULLRES if configuration == _CASCADE else configuration
        prep_dir = self.preprocessed_dir / cache_configuration
        if configuration == _CASCADE and cascade_inputs is None:
            cascade_inputs = self._read_cascade_inputs(plan)
        previous_stage, cascade_contract = cascade_inputs or (None, None)
        manifest = DatasetManifest.from_json(self.manifest_file)
        cached = {path.stem: path for path in prep_dir.glob("*.npz") if path.is_file()}
        manifest_ids = sorted(case.id for case in manifest.cases)
        missing = [case_id for case_id in manifest_ids if case_id not in cached]
        if missing:
            raise FileNotFoundError(
                f"Preprocessed cases missing in {prep_dir}: {missing}. "
                f"Run pipeline.preprocess(configurations={configuration!r}) first."
            )
        case_files = [cached[case_id] for case_id in manifest_ids]
        properties_dir = prep_dir / plan.preprocessed_properties_dirname
        identity = list(range(len(plan.transpose_forward)))
        separate_coarse_axis = plan.uses_separate_coarse_axis(configuration)
        cases_with_masks = set()
        for case_id in manifest_ids:
            path = properties_dir / f"{case_id}.json"
            try:
                properties = PreprocessedCaseProperties.from_json(path) if path.is_file() else None
                order = properties.transpose_forward if properties else identity
            except (OSError, ValueError, TypeError) as exc:
                raise ValueError(f"Unable to read preprocessed geometry: {path}.") from exc
            if order != plan.transpose_forward:
                raise ValueError(
                    f"Preprocessed case {case_id!r} uses a different planned axis order. "
                    f"Run pipeline.preprocess(configurations={configuration!r}) again."
                )
            if (
                getattr(properties, "separate_coarse_axis", False) != separate_coarse_axis
                or getattr(properties, "label_aware_resampling", False)
                != plan.label_aware_resampling
                or getattr(properties, "image_resampling", "linear") != plan.image_resampling
                or (
                    plan.label_aware_resampling
                    and getattr(properties, "label_resampling_version", 0)
                    != _LABEL_RESAMPLING_VERSION
                )
            ):
                raise ValueError(
                    f"Preprocessed case {case_id!r} uses a different resampling policy. "
                    f"Run pipeline.preprocess(configurations={configuration!r}) again."
                )
            cached_normalization = getattr(
                properties, "normalization_version", _LEGACY_NORMALIZATION_VERSION
            )
            if cached_normalization != plan.normalization_version:
                raise ValueError(
                    f"Preprocessed case {case_id!r} uses a different normalization recipe. "
                    f"Run pipeline.preprocess(configurations={configuration!r}) again."
                )
            if getattr(properties, "has_normalization_mask", False):
                cases_with_masks.add(cached[case_id])
        splits = (
            []
            if refit
            else self._resolve_training_splits(
                plan,
                manifest_ids,
                cross_validation,
                cascade_contract["splits"] if cascade_contract is not None else None,
            )
        )

        net_cfg = plan.get_configuration(configuration)
        patch_size = net_cfg.patch_size
        batch_size = net_cfg.batch_size if effective_batch_size is None else effective_batch_size
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if num_threads < 1:
            raise ValueError("num_threads must be positive.")

        augmentation_config = self._training_augmentation_config(plan.ignore_class_ids)
        mask_channels = ()
        if augmentation_config.intensity_augmentation:
            fingerprint = DatasetFingerprint.from_json(self.fingerprint_path)
            mask_channels = tuple(
                index
                for index, modality in enumerate(fingerprint.modalities)
                if fingerprint.use_mask_for_norm.get(modality, False)
            )
        if plan.task_type == "binary":
            label_ids = (0, 1, *plan.ignore_class_ids)
        else:
            label_ids = (*manifest.task.class_names.values(), *plan.ignore_class_ids)
        with host_sampling_scope():
            augmentor = AugmentationPipeline(
                augmentation_config,
                patch_size=patch_size,
                spacing=net_cfg.target_spacing,
                seed=seed,
                cascade=previous_stage is not None,
                normalization_mask_channels=mask_channels,
                label_ids=label_ids,
                previous_stage_ids=(
                    (0, *net_cfg.cascade_labels) if previous_stage is not None else None
                ),
                center_output=configuration == "3d_fullres",
                shared_neighbor_vote=self._uses_jax_fast_training(configuration, net_cfg),
            )

        validation_cfg = copy(train_cfg)
        validation_cfg.iters_per_epoch = validation_batches

        @host_sampling_scope()
        def create_dataset(file_list, augment=True, *, num_epochs=1, start_epoch=0):
            if augment and mask_channels:
                missing_masks = [path.stem for path in file_list if path not in cases_with_masks]
                if missing_masks:
                    raise ValueError(
                        f"Intensity augmentation requires normalization masks for {missing_masks}. "
                        f"Run pipeline.preprocess(configurations={cache_configuration!r}) to refresh the cache."
                    )
            patch_dataset = nnUNetDataset(
                case_files=list(file_list),
                batch_size=batch_size,
                patch_size=augmentor.initial_patch_size,
                augmentor=augmentor,
                train_cfg=train_cfg if augment else validation_cfg,
                net_cfg=net_cfg,
                task_type=plan.task_type,
                augment=augment,
                final_patch_size=patch_size,
                ignore_class_ids=plan.ignore_class_ids,
                previous_stage=previous_stage,
                regions=manifest.regions,
                properties_dirname=plan.preprocessed_properties_dirname,
                source_spatial_dims=len(plan.transpose_forward),
            )
            return build_pygrain_dataset(
                patch_dataset,
                shuffle=augment,
                seed=seed,
                num_threads=num_threads,
                num_epochs=num_epochs,
                start_epoch=start_epoch,
            )

        return case_files, splits, create_dataset, augmentor

    def _resolve_training_splits(self, plan, manifest_ids, cross_validation, cascade_splits):
        splits_path = self.plan_path.parent / plan.splits_file

        if cross_validation is not None and not isinstance(cross_validation, CrossValidationConfig):
            raise TypeError("cross_validation must be a CrossValidationConfig.")

        cv = cross_validation or CrossValidationConfig(splits=cascade_splits)
        n_folds, splits, splitter, groups = (
            cv.n_folds,
            cv.splits,
            cv.splitter,
            cv.groups,
        )

        if splits is not None:
            splits = validate_splits(splits, manifest_ids, groups=groups)
        elif splitter is not None:
            splits = generate_custom_splits(manifest_ids, splitter, groups=groups)
        else:
            requested_n_folds = 5 if n_folds is None else n_folds
            if isinstance(requested_n_folds, bool) or not isinstance(requested_n_folds, int):
                raise ValueError("n_folds must be an integer of at least 2.")
            if requested_n_folds < 2:
                raise ValueError("n_folds must be an integer of at least 2.")
            splits = None
            if splits_path.exists():
                try:
                    cached_splits = validate_splits(load_splits(splits_path), manifest_ids)
                    if len(cached_splits) == requested_n_folds:
                        splits = cached_splits
                    else:
                        logger.info(
                            "Regenerating saved cross-validation splits: requested %d folds, "
                            "found %d.",
                            requested_n_folds,
                            len(cached_splits),
                        )
                except (OSError, TypeError, ValueError) as exc:
                    logger.warning("Ignoring invalid saved splits at %s: %s", splits_path, exc)
            if splits is None:
                splits = generate_splits(manifest_ids, n_folds=requested_n_folds, seed=cv.seed)
                if cascade_splits is None:
                    save_splits(splits, splits_path)

        if cascade_splits is not None and splits != cascade_splits:
            raise ValueError("Cascade training must use the recorded low-resolution folds.")

        if n_folds is not None and len(splits) != n_folds:
            raise ValueError(
                f"n_folds={n_folds} does not match the {len(splits)} supplied cross-validation folds."
            )
        return splits

    def compile(self, **kwargs: Any) -> None:
        """Build and compile the planned segmentation model.

        Args:
            **kwargs: Arguments forwarded to :meth:`keras.Model.compile`, such
                as ``optimizer``, ``loss``, ``metrics``, ``jit_compile``, and
                ``run_eagerly``. Supplied ``optimizer``, ``loss``, and
                ``metrics`` replace the trainer defaults. Omitted values use
                the trainer selected when this pipeline was constructed.

        Raises:
            FileNotFoundError: If no saved plan is available.
            ValueError: If an unsupported compile option is supplied.
        """
        self._compile_for_fold(0, **kwargs)

    def _compile_for_fold(self, fold: int | Literal["all"], **kwargs: Any) -> None:
        if not self.plan_path.is_file():
            raise FileNotFoundError(f"Plan not found: {self.plan_path}")
        plan = nnUNetPlan.from_json(self.plan_path)
        self._sync_configuration(plan)
        if "configuration" in kwargs:
            raise TypeError(
                "configuration is selected with pipeline.set_configuration(), "
                "not pipeline.compile()."
            )
        if "trainer_class" in kwargs:
            raise TypeError(
                "trainer_class is selected when constructing nnUNetPipeline, "
                "not pipeline.compile()."
            )

        train_config = TrainingConfig(
            n_epochs=1000,
            iters_per_epoch=_DEFAULT_STEPS_PER_EPOCH,
            checkpoint_dir=str(self.output_path),
        )
        compile_kwargs = dict(kwargs)
        if compile_kwargs.get("optimizer") is None:
            compile_kwargs.pop("optimizer", None)
        if compile_kwargs.get("loss") is None:
            compile_kwargs.pop("loss", None)
        self._compile_kwargs = dict(compile_kwargs)
        runtime_compile_kwargs = {
            key: clone_compile_value(value) for key, value in compile_kwargs.items()
        }
        self.build()
        # Keep the template uncompiled. Training receives its own model below.
        self._compiled_trainer = self._create_trainer(
            plan=plan,
            train_config=train_config,
            fold=fold,
        )
        self._compiled_trainer.compile(**runtime_compile_kwargs)

    def dataset(
        self,
        *,
        split: str = "train",
        fold: int = 0,
        cross_validation: CrossValidationConfig | None = None,
        configuration: str | None = None,
        num_threads: int = _DEFAULT_NUM_THREADS,
        seed: int = _DEFAULT_SEED,
    ) -> Any:
        """Create a PyGrain patch stream from preprocessed cases.

        Batch size is fixed by the selected plan. The sampler exposes the
        nnU-Net training iteration count as its finite epoch length. The
        selected configuration must already have a preprocessed cache.
        On JAX, native 2D training batches are augmented after stacking;
        volumes and slices from volumes retain per-patch augmentation.

        Args:
            split: ``"train"`` for augmented patches or ``"validation"`` for
                unaugmented patches.
            fold: Cross-validation fold index.
            cross_validation: Shared fold-generation strategy. Reuse the same
                configuration passed to :meth:`fit` to inspect its fold.
            configuration: Planned configuration such as ``"3d_fullres"``.
            num_threads: PyGrain reader threads.
            seed: Seed for patch selection, augmentation, and training shuffle order.

        Returns:
            PyGrain iterator yielding ``(image_batch, label_batch)`` pairs.

        Raises:
            FileNotFoundError: If no plan or preprocessed cache is available.
            ImportError: If PyGrain is not installed.
            ValueError: If the split or fold settings are invalid.
        """
        if split not in {"train", "validation"}:
            raise ValueError("split must be 'train' or 'validation'.")
        if not self.plan_path.is_file():
            raise FileNotFoundError(f"Plan not found: {self.plan_path}")

        plan = nnUNetPlan.from_json(self.plan_path)
        if configuration is None and self._compiled_trainer is not None:
            selected_configuration = self._compiled_trainer.configuration
        else:
            self._sync_configuration(plan)
            selected_configuration = configuration or self.configuration
        if selected_configuration not in plan.configurations:
            raise ValueError(f"Configuration {selected_configuration!r} is not in the saved plan.")

        train_cfg = TrainingConfig(
            iters_per_epoch=_DEFAULT_STEPS_PER_EPOCH,
            checkpoint_dir=str(self.output_path),
        )
        case_files, splits, create_dataset, _ = self._build_datasets(
            plan,
            train_cfg,
            cross_validation=cross_validation,
            configuration=selected_configuration,
            num_threads=num_threads,
            seed=seed,
        )

        if fold < 0 or fold >= len(splits):
            raise ValueError(f"Requested fold {fold}, but only {len(splits)} splits exist.")
        split_key = "val" if split == "validation" else "train"
        ids = set(splits[fold][split_key])
        selected_files = [f for f in case_files if f.stem in ids]
        if not selected_files:
            raise ValueError(f"Fold {fold} has no cases in the {split!r} split.")
        return create_dataset(selected_files, augment=split == "train")

    def fit(
        self,
        fold: int | Literal["all"] = 0,
        cross_validation: CrossValidationConfig | None = None,
        epochs: int = 1000,
        callbacks=None,
        resume: bool = False,
        x=None,
        validation_data=None,
        *,
        batch_policy: BatchPolicy | None = None,
        **fit_kwargs: Any,
    ) -> dict[str, Any]:
        """Fit one cross-validation fold or refit on every labeled case.

        Use ``fold="all"`` to train on the entire manifest without generating
        a split. This mode uses the built-in training stream and has no
        validation unless ``validation_data`` is supplied. Without validation,
        load the final checkpoint with ``load_model(fold="all")``.

        The patch batch size and steps per epoch are determined internally by
        the plan and nnU-Net sampler. Grain shuffles and repeats the built-in
        training stream for the requested epochs. Keras shuffling defaults to
        ``False``. Keras ``Model.fit`` options such as ``verbose``,
        ``initial_epoch`` and ``validation_freq`` may be forwarded with
        ``fit_kwargs``. The default console shows running aggregate Dice and
        per-region or per-class Dice at epoch end. It omits per-head losses,
        but history, new CSV logs, and callbacks still receive them. Pass a
        Keras ``ProgbarLogger`` callback to show the full console output. Use
        :meth:`compile` to customize optimizer, loss, metrics, or compilation options.

        For ``3d_cascade_fullres``, prepare the previous-stage predictions
        first with :meth:`prepare_cascade`. The cascade uses the recorded
        low-resolution folds and requires the internal patch streams.

        To fit on multiple devices on one host, enter a Keras
        ``DataParallel.scope()`` before compiling or fitting on JAX. Keep
        preprocessing and full-volume evaluation or prediction outside that
        scope. This path requires the built-in Grain streams. The plan,
        epoch length and learning-rate schedule are not changed.

        Args:
            fold: Numbered cross-validation fold, or ``"all"`` for a final refit.
            cross_validation: Fold-generation strategy. Defaults to deterministic
                five-fold KFold; use explicit folds or a custom splitter for
                dataset-specific partitioning.
            epochs: Maximum number of training epochs.
            callbacks: Keras callbacks, including learning-rate and user checkpoint callbacks.
            resume: Resume an interrupted run at the saved epoch boundary. The
                built-in patch stream also starts at that epoch. Enable this
                on the initial call to create the training-state backup.
            x: Optional custom Keras training input. If omitted, the selected
                training pool is sampled internally. Not supported for a refit.
            validation_data: Optional external validation batches. Numbered
                folds default to held-out patches; a refit defaults to no validation.
            batch_policy: How to interpret the planned batch on a JAX mesh.
                By default, each selected device gets the planned size and
                Grain emits their combined batch. Specify ``"global"`` to
                keep the planned total; it must divide evenly across the mesh.
                Outside a mesh, the default uses the planned size unchanged.
                Restore interrupted training with the same policy and mesh.
            **fit_kwargs: Additional supported Keras ``Model.fit`` keyword
                arguments. ``batch_size`` and ``steps_per_epoch`` are managed
                internally and cannot be overridden. The built-in streams
                default to 250 training and 50 validation batches per epoch.
                ``validation_steps`` can change the validation count.

        Returns:
            dict: Keras training history keyed by metric name.

        Raises:
            ValueError: If fold, epoch, resume, or fit options are invalid.
        """
        forbidden_fit_args = {"batch_size", "steps_per_epoch", "callbacks", "epochs"}
        invalid_fit_args = forbidden_fit_args.intersection(fit_kwargs)
        if invalid_fit_args:
            names = ", ".join(sorted(invalid_fit_args))
            raise TypeError(f"{names} are managed by nnUNetPipeline.fit().")

        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer.")
        refit = isinstance(fold, str) and fold == "all"
        if not refit and (isinstance(fold, bool) or not isinstance(fold, int) or fold < 0):
            raise ValueError('fold must be a non-negative integer or "all".')
        if refit and (x is not None or cross_validation is not None):
            raise ValueError(
                "A whole-dataset refit requires the built-in training stream without cross_validation."
            )
        if cross_validation is not None and not isinstance(cross_validation, CrossValidationConfig):
            raise TypeError("cross_validation must be a CrossValidationConfig.")
        if not isinstance(resume, bool):
            raise ValueError("resume must be a boolean.")
        distribution = active_data_parallel(batch_policy)
        if distribution is not None and (x is not None or validation_data is not None):
            raise ValueError("Distributed nnU-Net fit requires the built-in Grain patch streams.")
        if x is not None and self._jax_fast_training:
            raise ValueError("jax_fast_training requires the built-in training patch stream.")

        # Every fold gets a fresh model and compile-time state. The plan and
        # preprocessed cache are reusable, but optimizer/loss/metric objects
        # must not leak state from a previous fold.
        if refit:
            self._compile_for_fold("all", **self._compile_kwargs)
        else:
            self.compile(**self._compile_kwargs)
        trainer = self._compiled_trainer
        plan = trainer.plan
        configuration = self.configuration
        train_config = trainer.cfg
        train_config.n_epochs = epochs
        train_config.iters_per_epoch = _DEFAULT_STEPS_PER_EPOCH
        net_config = plan.configurations[configuration]
        batch_size, distribution_metadata = resolve_training_batch(
            net_config.batch_size, batch_policy, distribution
        )

        external_x = x is not None
        cascade_inputs = None
        if configuration == _CASCADE:
            if external_x or validation_data is not None:
                raise ValueError(
                    "Cascade training requires the built-in training and validation streams."
                )
            cascade_inputs = self._read_cascade_inputs(plan)
            trainer.run_metadata["cascade"] = cascade_inputs[1]
        if external_x and cross_validation is not None:
            raise ValueError(
                "cross_validation cannot be combined with custom x; "
                "provide already-split x and validation_data instead."
            )
        fold_split = None
        if x is None:
            case_files, splits, create_dataset, augmentor = self._build_datasets(
                plan=plan,
                train_cfg=train_config,
                cross_validation=cross_validation,
                num_threads=_DEFAULT_NUM_THREADS,
                seed=_DEFAULT_SEED,
                cascade_inputs=cascade_inputs,
                effective_batch_size=batch_size,
                validation_batches=(
                    fit_kwargs.get("validation_steps")
                    if validation_data is None and not refit
                    else None
                ),
                refit=refit,
            )
            if refit:
                train_files = case_files
                fold_split = {"train": [path.stem for path in train_files], "val": []}
                trainer.run_metadata["validation_mode"] = (
                    "external" if validation_data is not None else "none"
                )
            else:
                if fold >= len(splits):
                    raise ValueError(f"Requested fold {fold}, but only {len(splits)} splits exist.")
                fold_split = splits[fold]
                train_ids = set(fold_split["train"])
                train_files = [f for f in case_files if f.stem in train_ids]

            def training_stream(start_epoch):
                return create_dataset(train_files, num_epochs=epochs, start_epoch=start_epoch)

            trainer._training_stream = training_stream
            x = training_stream(0)
            val_files = []
            if validation_data is None and not refit:
                val_ids = set(fold_split["val"])
                val_files = [f for f in case_files if f.stem in val_ids]
                validation_data = create_dataset(val_files, augment=False)
            if resume:
                trainer.run_metadata["training_data"] = snapshot_training_inputs(
                    self.manifest_file,
                    [*train_files, *val_files],
                    plan.preprocessed_properties_dirname,
                )
        elif validation_data is None:
            raise ValueError("Provide validation_data when supplying a custom x dataset.")

        if not external_x:
            # The repeated training iterator spans all epochs, not one epoch.
            inferred_steps = train_config.iters_per_epoch
        elif isinstance(x, (tuple, list)) and x and hasattr(x[0], "shape"):
            inferred_steps = math.ceil(int(x[0].shape[0]) / batch_size)
        elif hasattr(x, "shape"):
            inferred_steps = math.ceil(int(x.shape[0]) / batch_size)
        else:
            try:
                inferred_steps = len(x)
            except (TypeError, AttributeError):
                raise ValueError(
                    "Custom training data must have a known finite batch count; "
                    "steps_per_epoch is intentionally managed internally."
                ) from None
        if inferred_steps < 1:
            raise ValueError("Training data must contain at least one batch.")
        train_config.iters_per_epoch = inferred_steps
        if (isinstance(x, (tuple, list)) and x and hasattr(x[0], "shape")) or hasattr(x, "shape"):
            fit_kwargs["batch_size"] = batch_size

        trainer.fold = fold
        trainer.run_metadata["trainer_class"] = (
            f"{type(trainer).__module__}.{type(trainer).__qualname__}"
        )
        trainer.train_dataset = x
        trainer.val_dataset = validation_data
        trainer.output_dir = (
            Path(train_config.checkpoint_dir)
            / plan.dataset_name
            / plan.network_type
            / configuration
            / f"fold_{fold}"
        )
        trainer.run_metadata.update(
            {
                "n_folds": len(splits) if fold_split is not None and not refit else None,
                "steps_per_epoch": train_config.iters_per_epoch,
                "batch_size": batch_size,
            }
        )
        if distribution_metadata is not None:
            trainer.run_metadata["distribution"] = distribution_metadata
        if self._uses_jax_fast_training(configuration, net_config):
            trainer.run_metadata["jax_shuffle_decoder"] = "all_stages_v1"
        if fold_split is not None:
            trainer.run_metadata.update(
                {
                    "fold_train_cases": fold_split["train"],
                    "fold_validation_cases": fold_split["val"],
                    "inference_mirror_axes": list(augmentor.mirror_axes),
                    "augmentation_seed_strategy": "epoch_slot_v1",
                }
            )
            if augmentor.intensity_recipe is not None:
                trainer.run_metadata["intensity_augmentation"] = augmentor.intensity_recipe
            manifest = DatasetManifest.from_json(self.manifest_file)
            trainer._validation_task = manifest.task
            if val_files:
                trainer.run_metadata["validation_sources"] = snapshot_validation_sources(
                    manifest, val_files, plan.preprocessed_properties_dirname
                )
            if self.fingerprint_path.is_file():
                trainer.run_metadata["ensemble_contract"] = ensemble_contract(
                    manifest,
                    plan,
                    DatasetFingerprint.from_json(self.fingerprint_path),
                    configuration,
                )
        elif self.manifest_file.is_file():
            trainer._validation_task = DatasetManifest.from_json(self.manifest_file).task
        history = trainer.run(
            callbacks=clone_callbacks(callbacks),
            resume=resume,
            fit_kwargs=fit_kwargs,
        )
        trainer.has_run = True
        return history

    def load_model(
        self, fold: int | Literal["all"] = 0, checkpoint: str | Path | None = None
    ) -> keras.Model:
        """Load one fold or the whole-dataset refit's uncompiled patch-level model.

        This method rebuilds the network through the selected trainer's
        ``create_network`` hook and loads weights only. It does not perform
        sliding-window inference, preprocessing, geometry restoration,
        postprocessing, or fold ensembling; those policies remain in
        :meth:`predict`.

        Args:
            fold: Numbered fold, or ``"all"`` for the whole-dataset refit.
            checkpoint: ``"best"``, ``"final"``, or ``"latest"``; a path may
                also be supplied for an explicit weights file. Defaults to
                ``"best"`` for numbered folds or ``"final"`` for the refit.

        Returns:
            An uncompiled Keras model. ``model.nnunet_output_spec`` contains
            basic output names and channel metadata for downstream callers.
        """
        if checkpoint is None:
            checkpoint = "final" if isinstance(fold, str) and fold == "all" else "best"
        model, _, _ = self._load_fold_model(fold, checkpoint)
        return model

    def _load_fold_model(self, fold: int | Literal["all"], checkpoint: str | Path):
        refit = isinstance(fold, str) and fold == "all"
        if not refit and (isinstance(fold, bool) or not isinstance(fold, int) or fold < 0):
            raise ValueError('fold must be a non-negative integer or "all".')
        if not self.plan_path.is_file():
            raise FileNotFoundError(f"Plan not found: {self.plan_path}")
        plan = nnUNetPlan.from_json(self.plan_path)
        self._sync_configuration(plan)
        checkpoint_path = (
            Path(_CHECKPOINT_FILES[checkpoint])
            if isinstance(checkpoint, str) and checkpoint in _CHECKPOINT_FILES
            else Path(checkpoint)
        )
        if not checkpoint_path.is_absolute():
            checkpoint_path = self._configuration_directory(plan) / f"fold_{fold}" / checkpoint_path
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Weights not found: {checkpoint_path}")
        trainer = self._create_trainer(
            plan=plan,
            train_config=TrainingConfig(checkpoint_dir=str(self.output_path)),
            fold=fold,
        )
        provenance = self._validate_checkpoint_provenance(
            checkpoint_path=checkpoint_path,
            trainer=trainer,
            plan=plan,
            fold=fold,
        )

        if type(trainer.model) is UNet:
            output_names = trainer.output_spec.names
            output_channels = dict(trainer.output_spec.channels)
        else:
            net_cfg = plan.configurations[self.configuration]
            dummy = np.zeros((1, *net_cfg.patch_size, net_cfg.input_channels), dtype=np.float32)
            outputs = trainer.model(dummy, training=False)
            if isinstance(outputs, dict):
                output_names = tuple(outputs)
                output_channels = {name: int(output.shape[-1]) for name, output in outputs.items()}
            elif isinstance(outputs, (list, tuple)):
                output_names = tuple(
                    getattr(trainer.model, "output_names", ())
                    or ("final", *(f"aux_{i}" for i in range(len(outputs) - 1)))
                )
                output_channels = {
                    name: int(output.shape[-1])
                    for name, output in zip(output_names, outputs, strict=True)
                }
            else:
                output_names = ("final",)
                output_channels = {"final": int(outputs.shape[-1])}
        trainer.model.load_weights(str(checkpoint_path))
        trainer.model.nnunet_output_spec = {
            "names": output_names,
            "channels": output_channels,
            "configuration": self.configuration,
            "fold": fold,
        }
        return trainer.model, checkpoint_path, provenance

    def _configuration_directory(self, plan: nnUNetPlan, configuration: str | None = None) -> Path:
        return (
            self.output_path
            / plan.dataset_name
            / plan.network_type
            / (self.configuration if configuration is None else configuration)
        )

    @staticmethod
    def _validate_checkpoint_provenance(*, checkpoint_path, trainer, plan, fold):
        """Reject weights that cannot be proven compatible with this recipe."""
        provenance_path = checkpoint_path.parent / "training_run.json"
        if not provenance_path.is_file():
            raise ValueError(
                f"Checkpoint provenance is missing: {provenance_path}. "
                "Only MedicAI nnU-Net checkpoints with training_run.json can be loaded."
            )
        try:
            with provenance_path.open(encoding="utf-8") as stream:
                provenance = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to read checkpoint provenance: {provenance_path}") from exc

        expected_trainer = f"{type(trainer).__module__}.{type(trainer).__qualname__}"
        saved_trainer = provenance.get("trainer") or provenance.get("run_metadata", {}).get(
            "trainer_class"
        )
        if saved_trainer != expected_trainer:
            raise ValueError(
                "Checkpoint trainer identity does not match the current pipeline: "
                f"saved={saved_trainer!r}, current={expected_trainer!r}."
            )
        expected = {
            "dataset": plan.dataset_name,
            "network": plan.network_type,
            "configuration": trainer.configuration,
            "fold": fold,
            "architecture": trainer._json_safe(getattr(trainer, "architecture", None)),
            "output_spec": trainer._json_safe(
                trainer.output_spec.to_dict()
                if getattr(trainer, "output_spec", None) is not None
                else None
            ),
        }
        mismatches = {
            key: (provenance.get(key), value)
            for key, value in expected.items()
            if provenance.get(key) != value
        }
        order = getattr(plan, "transpose_forward", [0, 1, 2])
        saved_order = provenance.get("transpose_forward", list(range(len(order))))
        if saved_order != order:
            mismatches["transpose_forward"] = (saved_order, order)
        separate_coarse_axis = plan.uses_separate_coarse_axis(trainer.configuration)
        saved_resampling = provenance.get("separate_coarse_axis", False)
        if saved_resampling != separate_coarse_axis:
            mismatches["separate_coarse_axis"] = (saved_resampling, separate_coarse_axis)
        saved_label_resampling = provenance.get("label_aware_resampling", False)
        if saved_label_resampling != plan.label_aware_resampling:
            mismatches["label_aware_resampling"] = (
                saved_label_resampling,
                plan.label_aware_resampling,
            )
        saved_image_resampling = provenance.get("image_resampling", "linear")
        if saved_image_resampling != plan.image_resampling:
            mismatches["image_resampling"] = (saved_image_resampling, plan.image_resampling)
        saved_normalization = provenance.get("normalization_version", _LEGACY_NORMALIZATION_VERSION)
        if saved_normalization != plan.normalization_version:
            mismatches["normalization_version"] = (saved_normalization, plan.normalization_version)
        if mismatches:
            raise ValueError(
                "Checkpoint provenance is incompatible with the current pipeline: " f"{mismatches}."
            )
        return provenance

    def evaluate(
        self,
        *,
        fold: int = 0,
        checkpoint: str | Path = "final",
        output_path: str | Path | None = None,
        save_probabilities: bool = False,
        tta: Sequence[str] = DEFAULT_TTA,
    ) -> dict[str, Any]:
        """Predict and score the full volumes held out by a trained fold.

        The checkpoint's saved split selects the cases; the matching training
        manifest provides the raw NIfTI, NumPy, or TIFF images and labels. This
        does not use sampled validation patches or recompute cross-validation.
        If preprocessing recorded the held-out sources, evaluation checks their
        file contents, source layouts, and spacing before writing predictions.
        Scoring uses the exported source-space hard map. Overlapping regions
        are measured by their declared label memberships, even when separate
        probability volumes are also saved. Ignored reference voxels are
        excluded, and an empty prediction and reference yields an undefined
        Dice and IoU (``None``, omitted from averages).

        Args:
            fold: Trained fold whose held-out volumes to score.
            checkpoint: Weight selector or explicit checkpoint path, as in
                :meth:`load_model`. Defaults to the final checkpoint.
            output_path: Directory for predictions and ``summary.json``.
                Defaults to ``validation`` alongside the checkpoint.
            save_probabilities: Also export source-space probabilities, with
                trailing channels, per case.
            tta: Test-time views: ``"mirror"`` (default) or ``"rot90"``. Use
                ``[]`` for the original window only. The report records the policy.

        Returns:
            A JSON-compatible report with per-case foreground metrics, their
            per-target means, and macro-average foreground Dice and IoU.

        Raises:
            ValueError: If the checkpoint lacks a compatible recorded split
                or the recorded raw data, reference geometry, or labels do not match.
            FileNotFoundError: If a checkpoint, case, or training artifact is missing.
        """
        if isinstance(fold, str) and fold == "all":
            raise ValueError("A whole-dataset refit has no held-out cases for fold evaluation.")
        model, checkpoint_path, provenance = self._load_fold_model(fold, checkpoint)
        plan = nnUNetPlan.from_json(self.plan_path)
        manifest = DatasetManifest.from_json(self.manifest_file)
        fingerprint = DatasetFingerprint.from_json(self.fingerprint_path)
        previous_stage = None
        if self.configuration == _CASCADE:
            previous_stage, dependency = self._read_cascade_inputs(plan)
            if provenance.get("run_metadata", {}).get("cascade") != dependency:
                raise ValueError(
                    "The cascade inputs differ from those used to train this checkpoint."
                )
        return evaluate_fold(
            model=model,
            checkpoint_path=checkpoint_path,
            manifest=manifest,
            plan=plan,
            fingerprint=fingerprint,
            configuration=self.configuration,
            fold=fold,
            provenance=provenance,
            output_path=Path(output_path) if output_path is not None else None,
            save_probabilities=save_probabilities,
            tta=normalize_tta(tta),
            previous_stage=previous_stage,
        )

    def select_best_configuration(
        self,
        configurations: Sequence[str] | None = None,
        *,
        reports: Mapping[str, Sequence[str | Path]] | None = None,
        output_path: str | Path | None = None,
        ensembles: bool = False,
    ) -> dict[str, Any]:
        """Rank planned configurations by pooled out-of-fold foreground Dice.

        Each candidate must have one scored prediction for every manifest case,
        with matched held-out fold assignments, reference checksums, and inference
        policy. Scores are averaged across cases first, then across foreground
        targets with defined scores. Ties follow the saved plan's configuration
        order. The method does not change the active configuration; use
        :meth:`set_configuration` to apply the recommendation.

        Args:
            configurations: Planned configurations to compare in their default
                fold validation directories. Defaults to all planned configurations.
            reports: Optional mapping from configuration to ``evaluate()``
                summary paths, for reports saved to custom directories. Do not
                also pass ``configurations``.
            output_path: Destination JSON path. Defaults to
                ``configuration_selection.json`` under the dataset run directory.
            ensembles: Also score every pair of configurations using the saved
                probabilities for matching held-out cases. Report the winning
                candidate separately from the best standalone configuration.

        Returns:
            A JSON-compatible report with the recommendation, ranking, per-target
            means, and source report paths.

        Raises:
            ValueError: If no candidates are selected, the reports
                are incomplete or incompatible, or no defined Dice is available.
            FileNotFoundError: If a required plan, manifest, or report is missing.
        """
        plan = nnUNetPlan.from_json(self.plan_path)
        available = plan.configurations
        if reports is not None and configurations is not None:
            raise ValueError("Pass configurations or explicit reports, not both.")
        requested = reports if reports is not None else configurations
        if isinstance(requested, (str, bytes)):
            raise ValueError("Pass a sequence of configuration names, not one string.")
        names = list(available if requested is None else requested)
        if not names or any(not isinstance(name, str) for name in names):
            raise ValueError("Select at least one planned configuration.")
        if len(set(names)) != len(names) or not set(names) <= available.keys():
            raise ValueError(f"Expected distinct planned configurations from {list(available)}.")

        paths_by_configuration = {}
        for name in available:
            if name not in names:
                continue
            if reports is None:
                directory = self._configuration_directory(plan, name)
                paths = sorted(directory.glob("fold_*/validation/summary.json"))
            else:
                if isinstance(reports[name], (str, bytes, Path)):
                    raise ValueError(f"Pass a sequence of report paths for {name!r}.")
                paths = [Path(path) for path in reports[name]]
            paths_by_configuration[name] = paths

        destination = (
            Path(output_path)
            if output_path is not None
            else self.output_path
            / plan.dataset_name
            / plan.network_type
            / "configuration_selection.json"
        )
        if destination.suffix.lower() != ".json":
            raise ValueError("Configuration selection output_path must end in .json.")
        return select_configuration(
            DatasetManifest.from_json(self.manifest_file),
            paths_by_configuration,
            destination,
            ensembles=ensembles,
        )

    def ensemble_predictions(
        self,
        probability_paths: Sequence[str | Path],
        output_path: str | Path,
        *,
        probabilities_path: str | Path | None = None,
    ) -> Path:
        """Average compatible source-space probability archives and decode a hard map.

        Args:
            probability_paths: Archives for the same case with matching spatial
                shape and task channel names. NIfTI archives must match in affine
                and array archives must match in layout and spacing. Channels are last.
            output_path: Destination hard map, ``.nii`` or ``.nii.gz`` for
                NIfTI and ``.npy`` for array-backed inputs.
            probabilities_path: Optional destination ``.npz`` for the merged probabilities.

        Returns:
            Path to the ensembled segmentation, without postprocessing.
        """
        manifest = DatasetManifest.from_json(self.manifest_file)
        paths = [Path(path) for path in probability_paths]
        if probabilities_path is not None:
            probabilities_path = Path(probabilities_path)
            if probabilities_path.suffix != ".npz":
                raise ValueError("probabilities_path must end in .npz.")
            if probabilities_path.resolve() in {path.resolve() for path in paths}:
                raise ValueError("The merged probability output cannot overwrite an input archive.")
        probabilities, geometry = average_archives(paths, manifest.task)
        labels, names = decode(probabilities, manifest.task)
        output = Path(output_path)
        if output.resolve() in {
            Path(path).resolve()
            for case in manifest.cases
            for path in (*case.image_paths, case.label)
        }:
            raise ValueError("The ensemble output cannot overwrite raw manifest data.")
        write_source_segmentation(labels, geometry, output)
        if probabilities_path is not None:
            metadata = (
                geometry.to_dict() if isinstance(geometry, ArrayGeometry) else {"affine": geometry}
            )
            save_npz(
                {"probabilities": probabilities, "channel_names": names, **metadata},
                probabilities_path,
            )
        return output

    def fit_postprocessing(
        self, selection_path: str | Path | None = None, *, output_path: str | Path | None = None
    ) -> dict[str, Any]:
        """Fit largest-component cleanup on the selected candidate's held-out maps.

        Args:
            selection_path: Configuration selection report. Defaults to the
                dataset run's ``configuration_selection.json``.
            output_path: Directory for the fitted JSON recipe and cleaned maps.
                Defaults to ``postprocessing`` under the dataset run directory.

        Returns:
            JSON-compatible rules and Dice/IoU summaries before and after cleanup.
            No rules are selected if the validation scores do not improve.
        """
        plan = nnUNetPlan.from_json(self.plan_path)
        root = self.output_path / plan.dataset_name / plan.network_type
        path = (
            Path(selection_path)
            if selection_path is not None
            else root / "configuration_selection.json"
        )
        manifest = DatasetManifest.from_json(self.manifest_file)
        with path.open(encoding="utf-8") as stream:
            selection = json.load(stream)
        if selection.get("dataset") != manifest.name:
            raise ValueError("The selection report does not belong to this manifest dataset.")
        if selection.get("task", manifest.task.to_dict()) != manifest.task.to_dict():
            raise ValueError("The selection report does not match the manifest task.")
        winner = selection.get("selected_candidate", selection["selected_configuration"])
        if winner in selection.get("ensembles", {}):
            summaries = [selection["ensembles"][winner]["summary"]]
        else:
            summaries = selection["configurations"][winner]["reports"]
        records = []
        for summary in summaries:
            with Path(summary).open(encoding="utf-8") as stream:
                records.extend(json.load(stream)["metric_per_case"])
        output = Path(output_path) if output_path is not None else root / "postprocessing"
        return fit_component_rules(manifest, records, output, winner)

    def apply_postprocessing(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        recipe_path: str | Path | None = None,
    ) -> Path:
        """Apply a fitted cleanup recipe to a source-space hard map.

        Args:
            input_path: Predicted 3D NIfTI or 2D/3D NumPy hard segmentation.
            output_path: Destination of the matching format, distinct from the input.
            recipe_path: Optional fitted JSON recipe. Defaults to the dataset
                run's ``postprocessing/postprocessing.json``.

        Returns:
            Path to the cleaned segmentation in the input geometry.
        """
        if recipe_path is None:
            plan = nnUNetPlan.from_json(self.plan_path)
            recipe_path = (
                self.output_path
                / plan.dataset_name
                / plan.network_type
                / "postprocessing/postprocessing.json"
            )
        manifest = DatasetManifest.from_json(self.manifest_file)
        with Path(recipe_path).open(encoding="utf-8") as stream:
            recipe = json.load(stream)
        return replay_recipe(Path(input_path), Path(output_path), manifest, recipe)

    def predict(
        self,
        input_path: str | Path | Sequence[str | Path] | Mapping[str, str | Path],
        output_path: str | Path,
        *,
        folds: int | Sequence[int] | Literal["all", "refit"] = 0,
        checkpoint: str | Path | None = None,
        probabilities_path: str | Path | None = None,
        overlap: float = 0.5,
        mode: str = "gaussian",
        padding_mode: str = "constant",
        cval: float = 0.0,
        tta: Sequence[str] = DEFAULT_TTA,
        input_layout: str | None = None,
        spacing: Sequence[float] | None = None,
    ) -> Path:
        """Predict a NIfTI, NumPy, or TIFF case using trained folds.

        The selected plan controls normalization, spacing, axes, and patch size.
        The 2D configuration uses slices for volumes and 2D windows for native
        images. The 3D configuration uses volumetric windows. Predictions are
        restored to the source array shape and, for NIfTI, affine. For built-in
        models, windows, mirrors, and folds are combined as logits. Probabilities
        are computed after resampling the merged scores to the source grid.
        Custom models without ``predict_logits()`` use probability aggregation.
        All folds in one ensemble must use the same score space. The new
        case needs no label or cache. A cascade first ensembles the recorded
        low-resolution folds, then passes their aligned foreground masks into
        the full-resolution network. The low-resolution stage reuses the TTA
        policy recorded when its cascade inputs were prepared.

        Args:
            input_path: One path per modality in manifest order, or a mapping
                from modality to path. Native 2D can also use one packed
                channel array in manifest order. All modalities must be aligned.
            output_path: Destination ``.nii[.gz]`` for NIfTI or ``.npy`` for array inputs.
            folds: One fold ID, a sequence of distinct IDs, or ``"all"`` to
                discover available numbered checkpoints. Use ``"refit"`` to
                predict with the single model from ``fit(fold="all")``.
                Ensembles require matching training data contracts.
            checkpoint: ``"best"``, ``"final"``, or ``"latest"`` for all requested
                folds. Defaults to ``"best"`` for numbered folds or ``"final"``
                for the refit. A custom weights path is supported for one model.
            probabilities_path: Optional ``.npz`` for source-order ``(X, Y, Z, C)``
                probabilities in [0, 1] for NIfTI, or source array axes followed
                by channels. Includes ``channel_names`` and contributing
                ``folds``, with NIfTI ``affine`` or array ``spacing`` and
                ``spatial_layout``. A refit archive records ``["all"]`` in ``folds``.
                Region channels remain separate even where they overlap.
            overlap: Nominal overlap in [0, 1). Tile starts are spaced evenly
                between the first and last image edges, so actual overlap can be larger.
            mode: Window blending, ``"gaussian"`` or ``"constant"``.
            padding_mode: NumPy padding mode for inputs smaller than the patch.
            cval: Constant padding value in normalized image space.
            tta: Test-time views for the selected configuration. ``"mirror"``
                (default) uses the checkpoint's recorded spatial flip axes.
                ``"rot90"`` uses quarter turns in a square, near-isotropic H/W
                plane. Combine names to use both, or pass ``[]`` to disable TTA.
            input_layout: NumPy/TIFF layout, such as ``"HWC"`` or ``"HWDC"``.
                Defaults to the manifest layout or ``"HW"`` for native 2D.
            spacing: Array spacing in source spatial axis order. Defaults to
                unit spacing for NumPy. TIFF needs spacing or a JSON sidecar.
                NIfTI uses its header and accepts neither array argument.

        Returns:
            Path to the source-space segmentation.

        Raises:
            ValueError: If input modalities, their geometry, or output paths are invalid.
            FileNotFoundError: If a source file or required training artifact is missing.
        """
        tta = normalize_tta(tta)
        output_path = Path(output_path)
        plan = nnUNetPlan.from_json(self.plan_path)
        self._sync_configuration(plan)
        manifest = DatasetManifest.from_json(self.manifest_file)
        paths, array_input = prediction_paths(
            input_path, manifest.channel_names, len(plan.transpose_forward)
        )
        if array_input:
            if output_path.suffix.lower() != ".npy":
                raise ValueError("output_path must end in .npy for array inputs.")
        elif not output_path.name.lower().endswith(_NIFTI_EXTENSIONS):
            raise ValueError("output_path must end in .nii or .nii.gz.")
        elif input_layout is not None or spacing is not None:
            raise ValueError("input_layout and spacing are only for NumPy/TIFF prediction.")
        if probabilities_path is not None:
            probabilities_path = Path(probabilities_path)
            if probabilities_path.suffix != ".npz":
                raise ValueError("probabilities_path must end in .npz.")
        if checkpoint is None:
            checkpoint = "final" if isinstance(folds, str) and folds == "refit" else "best"
        fold_ids = resolve_predict_folds(folds, checkpoint, self._configuration_directory(plan))
        fingerprint = DatasetFingerprint.from_json(self.fingerprint_path)
        network = plan.configurations[self.configuration]
        if output_path.resolve() in {path.resolve() for path in paths}:
            raise ValueError("output_path cannot overwrite an input modality.")
        volume = prepare_volume(
            paths,
            manifest=manifest,
            plan=plan,
            network=network,
            fingerprint=fingerprint,
            configuration=self.configuration,
            spacing=spacing,
            input_layout=input_layout,
        )
        contract = (
            ensemble_contract(manifest, plan, fingerprint, self.configuration)
            if len(fold_ids) > 1
            else None
        )
        prediction = None
        cascade_dependency = None
        for fold in fold_ids:
            model, _, provenance = self._load_fold_model(fold, checkpoint)
            metadata = provenance.get("run_metadata", {})
            recorded = metadata.get("ensemble_contract")
            if contract is not None and recorded != contract:
                raise ValueError(
                    f"Fold {fold} has a missing or incompatible ensemble contract. "
                    "Train the requested folds with the same manifest and preprocessing plan."
                )
            policy = TTAConfig.resolve(tta, network, provenance)
            if self.configuration == _CASCADE:
                dependency = metadata.get("cascade")
                if cascade_dependency is None:
                    volume = predict_cascade_input(
                        self._lowres_pipeline(),
                        volume,
                        paths,
                        plan=plan,
                        manifest=manifest,
                        fingerprint=fingerprint,
                        dependency=dependency,
                        spacing=spacing,
                        input_layout=input_layout,
                    )
                    cascade_dependency = dependency
                elif dependency != cascade_dependency:
                    raise ValueError(
                        "Cascade checkpoints must share the same low-resolution dependencies."
                    )
            fold_prediction = predict_volume(
                model,
                volume.image,
                network,
                overlap=overlap,
                mode=mode,
                padding_mode=padding_mode,
                cval=cval,
                tta=policy,
            )
            if prediction is None:
                prediction = fold_prediction
            else:
                prediction.add(fold_prediction)
            del model, fold_prediction

        if len(fold_ids) > 1:
            prediction.values[...] /= len(fold_ids)
        export_prediction(
            volume, prediction, manifest.task, output_path, probabilities_path, folds=fold_ids
        )
        return output_path
