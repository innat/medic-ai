import json
from pathlib import Path

_DEFAULT_IMAGE_RESAMPLING = "cubic_spline"
# TODO(release-cleanup): Retire the v1 normalization reader and missing-version
# defaults after regenerating pre-release fingerprints, caches, and checkpoints.
_LEGACY_NORMALIZATION_VERSION = 1
_NORMALIZATION_VERSION = 2


def _validate_image_resampling(method: str) -> str:
    if method not in ("linear", "cubic_spline"):
        raise ValueError("image_resampling must be 'linear' or 'cubic_spline'.")
    return method


def _validate_normalization_version(version: int) -> int:
    if type(version) is not int or version not in (
        _LEGACY_NORMALIZATION_VERSION,
        _NORMALIZATION_VERSION,
    ):
        raise ValueError("Unsupported nnU-Net normalization version.")
    return version


class IntensityStats:
    """Per-modality intensity statistics."""

    def __init__(
        self,
        mean=0.0,
        std=1.0,
        min_val=0.0,
        max_val=1.0,
        percentile_00_5=0.0,
        percentile_99_5=1.0,
    ):
        self.mean = mean
        self.std = std
        self.min = min_val
        self.max = max_val
        self.percentile_00_5 = percentile_00_5
        self.percentile_99_5 = percentile_99_5

    def to_dict(self):
        return vars(self)


class DatasetFingerprint:
    """
    Summary statistics extracted from a raw dataset.

    ``source_signature``, when present, identifies the resolved manifest and
    raw files validated by the pipeline before these statistics were computed.
    """

    def __init__(
        self,
        dataset_name="unknown",
        n_cases=0,
        n_classes=2,
        class_names=None,
        modalities=None,
        spacings=None,
        sizes=None,
        median_spacing=None,
        median_size=None,
        intensity_stats=None,
        class_stats=None,
        anisotropy_ratio=1.0,
        is_anisotropic=False,
        image_type="CT",
        task_type="multi-class",
        ignore_class_ids=None,
        target_class_ids=None,
        output_channels=None,
        spatial_dims=3,
        use_mask_for_norm=None,
        source_signature: str | None = None,
    ):
        self.dataset_name = dataset_name
        self.n_cases = n_cases
        self.n_classes = n_classes
        self.class_names = (
            class_names
            if class_names is not None
            else [
                "background",
                "foreground",
            ]
        )
        self.modalities = modalities if modalities is not None else ["CT"]

        self.spacings = spacings if spacings is not None else []
        self.sizes = sizes if sizes is not None else []
        self.median_spacing = median_spacing if median_spacing is not None else [1.0, 1.0, 1.0]
        self.median_size = median_size if median_size is not None else [128, 128, 128]

        self.intensity_stats = intensity_stats if intensity_stats is not None else {}
        self.class_stats = class_stats if class_stats is not None else {}

        self.anisotropy_ratio = anisotropy_ratio
        self.is_anisotropic = is_anisotropic
        self.image_type = image_type

        self.task_type = task_type
        self.ignore_class_ids = ignore_class_ids if ignore_class_ids is not None else []
        self.target_class_ids = target_class_ids if target_class_ids is not None else []
        self.output_channels = (
            output_channels if output_channels is not None else self._default_output_channels()
        )
        self.spatial_dims = spatial_dims
        self.use_mask_for_norm = (
            use_mask_for_norm
            if use_mask_for_norm is not None
            else {m: False for m in self.modalities}
        )
        self.source_signature = source_signature

    def _default_output_channels(self):
        if self.task_type == "binary":
            return 1
        if self.task_type == "multi-label":
            if self.target_class_ids:
                return len(self.target_class_ids)
            return max(1, len(self.class_names) - 1)
        return self.n_classes

    def to_dict(self):
        return vars(self)

    def to_json(self, path):
        save_json(self.to_dict(), path)

    @classmethod
    def from_json(cls, path):
        data = load_json(path)
        return cls(**data)


class NetworkConfig:
    """Architecture parameters for one U-Net configuration.

    ``pool_op_kernel_sizes`` contains one stride per downsampling stage.
    ``conv_kernel_sizes``, when supplied, includes the bottleneck kernel too.
    Both follow the planned spatial axis order.
    ``n_modalities`` counts raw image channels; ``cascade_labels`` lists the
    foreground IDs appended as previous-stage channels for a cascade model.
    ``encoder_blocks_per_stage`` selects a residual encoder, including its
    highest-resolution stage and bottleneck. Otherwise the encoder is plain.
    """

    def __init__(
        self,
        spatial_dims=3,
        patch_size=None,
        batch_size=2,
        n_pooling=5,
        base_filters=32,
        max_filters=320,
        kernel_size=None,
        pool_op_kernel_sizes=None,
        conv_per_stage=2,
        deep_supervision=True,
        n_classes=2,
        n_modalities=1,
        output_activation="softmax",
        target_spacing=None,
        conv_kernel_sizes=None,
        cascade_labels=None,
        encoder_blocks_per_stage: list[int] | None = None,
    ):
        self.spatial_dims = spatial_dims
        self.patch_size = patch_size if patch_size is not None else [128, 128, 128]
        self.batch_size = batch_size
        self.n_pooling = n_pooling
        self.base_filters = base_filters
        self.max_filters = max_filters
        self.kernel_size = kernel_size if kernel_size is not None else [3, 3, 3]
        self.pool_op_kernel_sizes = pool_op_kernel_sizes if pool_op_kernel_sizes is not None else []
        self.conv_per_stage = conv_per_stage
        self.deep_supervision = deep_supervision
        self.n_classes = n_classes
        self.n_modalities = n_modalities
        self.output_activation = output_activation
        self.target_spacing = target_spacing
        self.conv_kernel_sizes = conv_kernel_sizes
        self.cascade_labels = list(cascade_labels or [])
        self.encoder_blocks_per_stage = (
            list(encoder_blocks_per_stage) if encoder_blocks_per_stage is not None else None
        )
        if self.encoder_blocks_per_stage is not None and (
            len(self.encoder_blocks_per_stage) != n_pooling + 1
            or any(type(count) is not int or count < 1 for count in self.encoder_blocks_per_stage)
            or conv_per_stage != 1
        ):
            raise ValueError(
                "A residual encoder requires one positive block count per stage and "
                "conv_per_stage=1 for the decoder."
            )

    @property
    def input_channels(self) -> int:
        """Return the modality count plus one channel per cascade foreground label."""
        return self.n_modalities + len(self.cascade_labels)

    def to_dict(self):
        config = vars(self).copy()
        if self.conv_kernel_sizes is None:
            config.pop("conv_kernel_sizes")
        if not self.cascade_labels:
            config.pop("cascade_labels")
        if self.encoder_blocks_per_stage is None:
            config.pop("encoder_blocks_per_stage")
        return config


class PreprocessedCaseProperties:
    """
    Metadata required to invert preprocessing and drive patch sampling.

    Original shape, spacing and bounding box use the reader's spatial axes.
    The source affine is kept in file order. Resampled and cropped shapes,
    target spacing and class locations use the axes specified by
    ``transpose_forward``.
    ``label_aware_resampling`` identifies caches generated by interpolating
    categorical memberships instead of nearest-neighbor label resampling.
    ``image_resampling`` records the separate interpolation policy for intensities.
    ``has_normalization_mask`` indicates a spatial boolean mask stored in the case archive.
    ``normalization_version`` identifies the intensity and mask recipe used by the archive.
    ``foreground_sampling_version`` tracks how class locations were sampled,
    independently of the full-case cache signature.
    """

    def __init__(
        self,
        case_id,
        original_spacing,
        target_spacing,
        original_shape,
        shape_after_resampling,
        shape_after_cropping,
        bbox,
        modalities,
        normalization_schemes,
        image_files,
        label_file=None,
        class_locations=None,
        item_type="multi-class",
        spatial_dims=3,
        source_affine=None,
        source_layout=None,
        source_spacing=None,
        source_hashes=None,
        cache_signature=None,
        transpose_forward=None,
        separate_coarse_axis: bool = False,
        label_aware_resampling: bool = False,
        image_resampling: str = "linear",
        has_normalization_mask: bool = False,
        foreground_sampling_version: int = 0,
        normalization_version: int = _LEGACY_NORMALIZATION_VERSION,
    ):
        self.case_id = case_id
        self.original_spacing = original_spacing
        self.target_spacing = target_spacing
        self.original_shape = original_shape
        self.shape_after_resampling = shape_after_resampling
        self.shape_after_cropping = shape_after_cropping
        self.bbox = bbox
        self.modalities = modalities
        self.normalization_schemes = normalization_schemes
        self.image_files = image_files
        self.label_file = label_file
        self.class_locations = class_locations if class_locations is not None else {}
        self.foreground_sampling_version = foreground_sampling_version
        self.item_type = item_type
        self.spatial_dims = spatial_dims
        self.source_affine = source_affine
        self.source_layout = source_layout
        self.source_spacing = source_spacing
        self.source_hashes = source_hashes if source_hashes is not None else {}
        self.cache_signature = cache_signature
        self.separate_coarse_axis = separate_coarse_axis
        self.label_aware_resampling = label_aware_resampling
        self.image_resampling = _validate_image_resampling(image_resampling)
        self.has_normalization_mask = has_normalization_mask
        self.normalization_version = _validate_normalization_version(normalization_version)
        self.transpose_forward = _spatial_permutation(transpose_forward, spatial_dims)

    def to_dict(self):
        return vars(self)

    def to_json(self, path):
        save_json(self.to_dict(), path)

    @classmethod
    def from_json(cls, path):
        data = load_json(path)
        return cls(**data)


def _spatial_permutation(
    order: list[int] | tuple[int, ...] | None, rank: int
) -> list[int]:
    identity = list(range(rank))
    if order is None:
        return identity
    if (
        len(order) != rank
        or any(type(axis) is not int for axis in order)
        or sorted(order) != identity
    ):
        raise ValueError(f"Expected a permutation of {identity}, got {order}.")
    return list(order)


class nnUNetPlan:
    """Serializable data-driven plan with configuration alternatives.

    ``configurations`` maps names such as ``"2d"`` and ``"3d_fullres"`` to
    their network settings. ``selected_configuration`` is the choice used by
    subsequent pipeline stages; alternatives remain available for comparison.
    ``transpose_forward`` maps reader array axes to planning axes, and
    ``transpose_backward`` reverses that operation on prediction export.
    ``target_spacing`` follows the planning axes.
    New plans select separate coarse-axis resampling for 3D configurations.
    They also select label-aware interpolation before encoding training targets.
    ``image_resampling`` is shared by training and prediction preprocessing.
    The planner selects cubic spline for new plans; a saved plan without
    this field uses its original linear interpolation.
    ``normalization_version`` fixes the normalization recipe for both training
    and prediction. Missing versions in saved plans use the original recipe.
    """

    def __init__(
        self,
        dataset_name="unknown",
        network_type="3d_fullres",
        target_spacing=None,
        plan_3d_fullres=None,
        plan_3d_lowres=None,
        plan_2d=None,
        use_cascade=False,
        normalization_schemes=None,
        splits_file="splits_final.json",
        preprocessed_properties_dirname="properties",
        task_type="multi-class",
        ignore_class_ids=None,
        target_class_ids=None,
        output_channels=None,
        selected_configuration=None,
        regions=None,
        regions_class_order=None,
        transpose_forward=None,
        transpose_backward=None,
        plan_3d_cascade_fullres=None,
        separate_coarse_axis: bool = False,
        label_aware_resampling: bool = False,
        image_resampling: str = "linear",
        planner: str | None = None,
        normalization_version: int = _LEGACY_NORMALIZATION_VERSION,
    ):
        self.dataset_name = dataset_name
        self.network_type = network_type
        self.target_spacing = target_spacing if target_spacing is not None else [1.0, 1.0, 1.0]
        rank = len(self.target_spacing)
        self.transpose_forward = _spatial_permutation(transpose_forward, rank)
        self.transpose_backward = [self.transpose_forward.index(i) for i in range(rank)]
        if transpose_backward is not None and (
            _spatial_permutation(transpose_backward, rank) != self.transpose_backward
        ):
            raise ValueError("transpose_backward must be the inverse of transpose_forward.")

        self.plan_3d_fullres = plan_3d_fullres
        self.plan_3d_lowres = plan_3d_lowres
        self.plan_2d = plan_2d
        self.plan_3d_cascade_fullres = plan_3d_cascade_fullres

        self.use_cascade = use_cascade
        self.normalization_schemes = (
            normalization_schemes if normalization_schemes is not None else ["z_score"]
        )
        self.splits_file = splits_file
        self.preprocessed_properties_dirname = preprocessed_properties_dirname
        self.task_type = task_type
        self.ignore_class_ids = ignore_class_ids if ignore_class_ids is not None else []
        self.target_class_ids = target_class_ids if target_class_ids is not None else []
        self.output_channels = output_channels
        self.selected_configuration = selected_configuration
        self.regions = regions if regions is not None else {}
        self.regions_class_order = regions_class_order
        self.separate_coarse_axis = separate_coarse_axis
        self.label_aware_resampling = label_aware_resampling
        self.image_resampling = _validate_image_resampling(image_resampling)
        self.planner = planner
        self.normalization_version = _validate_normalization_version(normalization_version)

    def uses_separate_coarse_axis(self, configuration: str) -> bool:
        """Return whether this configuration selects anisotropic resampling."""
        return self.separate_coarse_axis and configuration != "2d"

    @property
    def configurations(self) -> dict[str, NetworkConfig]:
        """Available network configurations keyed by their stable names."""
        return {
            name: config
            for name, config in {
                "2d": self.plan_2d,
                "3d_fullres": self.plan_3d_fullres,
                "3d_lowres": self.plan_3d_lowres,
                "3d_cascade_fullres": self.plan_3d_cascade_fullres,
            }.items()
            if config is not None
        }

    def get_configuration(self, name: str) -> NetworkConfig:
        """Return one planned configuration or raise with available choices."""
        try:
            return self.configurations[name]
        except KeyError as exc:
            available = ", ".join(self.configurations) or "none"
            raise ValueError(
                f"Unknown configuration {name!r}; available configurations: {available}."
            ) from exc

    def to_dict(self):
        d = vars(self).copy()
        if self.planner is None:
            d.pop("planner")
        if self.plan_3d_fullres:
            d["plan_3d_fullres"] = self.plan_3d_fullres.to_dict()
        if self.plan_3d_lowres:
            d["plan_3d_lowres"] = self.plan_3d_lowres.to_dict()
        if self.plan_2d:
            d["plan_2d"] = self.plan_2d.to_dict()
        if self.plan_3d_cascade_fullres is not None:
            d["plan_3d_cascade_fullres"] = self.plan_3d_cascade_fullres.to_dict()
        else:
            d.pop("plan_3d_cascade_fullres")
        return d

    def to_json(self, path):
        save_json(self.to_dict(), path)

    @classmethod
    def from_json(cls, path):
        data = load_json(path)
        for key in ("plan_3d_fullres", "plan_3d_lowres", "plan_2d", "plan_3d_cascade_fullres"):
            if data.get(key) is not None:
                data[key] = NetworkConfig(**data[key])
        return cls(**data)


class TrainingConfig:
    """
    Hyperparameters and paths for the training pipeline.
    """

    def __init__(
        self,
        optimizer="sgd",
        lr=1e-2,
        weight_decay=3e-5,
        momentum=0.99,
        nesterov=True,
        lr_schedule="poly",
        poly_exp=0.9,
        n_epochs=1000,
        iters_per_epoch=250,
        gradient_accumulation_steps=1,
        deep_supervision=True,
        ds_loss_weights=None,
        use_ema=False,
        ema_momentum=0.9999,
        use_fg_oversampling=True,
        checkpoint_dir="outputs",
        save_every_n_epochs=50,
        # TODO(release-cleanup): Drop the unused do_* and val_every_n_epochs
        # fields once old training configs are no longer replayed.
        do_rotation=True,
        do_scaling=True,
        do_elastic=True,
        do_mirror=True,
        do_gamma=True,
        do_gaussian_noise=True,
        val_every_n_epochs=1,
    ):
        self.optimizer = optimizer
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.nesterov = nesterov

        self.lr_schedule = lr_schedule
        self.poly_exp = poly_exp

        self.n_epochs = n_epochs
        self.iters_per_epoch = iters_per_epoch
        self.gradient_accumulation_steps = gradient_accumulation_steps

        self.deep_supervision = deep_supervision
        self.ds_loss_weights = ds_loss_weights if ds_loss_weights is not None else []

        self.use_ema = use_ema
        self.ema_momentum = ema_momentum

        self.use_fg_oversampling = use_fg_oversampling

        self.checkpoint_dir = checkpoint_dir
        self.save_every_n_epochs = save_every_n_epochs

        self.do_rotation = do_rotation
        self.do_scaling = do_scaling
        self.do_elastic = do_elastic
        self.do_mirror = do_mirror
        self.do_gamma = do_gamma
        self.do_gaussian_noise = do_gaussian_noise

        self.val_every_n_epochs = val_every_n_epochs

    def to_dict(self):
        return vars(self)

    def to_json(self, path):
        save_json(self.to_dict(), path)

    @classmethod
    def from_json(cls, path):
        data = load_json(path)
        # TODO(release-cleanup): Remove the obsolete-key shim once training
        # configs from pre-release runs are no longer replayed.
        for legacy_key in (
            "use_mixed_precision",
            "use_wandb",
            "wandb_project",
            "wandb_run_name",
            "early_stopping_patience",
        ):
            data.pop(legacy_key, None)
        return cls(**data)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)
