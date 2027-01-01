import copy
import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import keras

from medicai.losses import SparseDiceCELoss
from medicai.trainers.nnunet.metadata.manifest import TaskSpec, canonical_task_type
from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
from medicai.trainers.nnunet.models.unet import UNet
from medicai.trainers.nnunet.training.checkpoints import nnUNetModelCheckpoint, read_backup_epoch
from medicai.trainers.nnunet.training.objectives import nnUNetDiceCELoss
from medicai.trainers.nnunet.training.optimizer import nnUNetSGD
from medicai.trainers.nnunet.training.provenance import require_same_training_inputs
from medicai.trainers.nnunet.training.specs import OutputSpec
from medicai.trainers.nnunet.training.validation import (
    PatchDiceLogger,
    nnUNetForegroundDice,
)
from medicai.trainers.nnunet.utils.config import _LEGACY_NORMALIZATION_VERSION

_BUILTIN_COMPILE_TYPES = (nnUNetSGD, nnUNetDiceCELoss, nnUNetForegroundDice)


@dataclass(frozen=True)
class NetworkContext:
    """Immutable planner and training execution context for network hooks.

    Args:
        plan: Full dataset plan.
        plan_config: Network geometry for the selected configuration.
        configuration: Selected configuration name.
        jax_shuffle_upsampling: Use the training-only JAX shuffle decoder when
            building the standard network. Does not change its weight layout.
    """

    plan: object
    plan_config: object
    configuration: str
    jax_shuffle_upsampling: bool = False


class TrainingProgressLogger(keras.callbacks.ProgbarLogger):
    """Show succinct Dice and loss names without changing saved logs."""

    async_safe = True  # Uses the standard Keras progress logger with filtered copies.

    def __init__(self, dice_logger: PatchDiceLogger | None = None) -> None:
        super().__init__()
        self._aliases = {}
        self._validation_monitor = None
        self._validation_dice_keys = frozenset()
        if dice_logger is not None:
            self._aliases = {dice_logger.training_monitor: "dice", dice_logger.monitor: "val_dice"}
            self._validation_monitor = dice_logger.monitor
            self._validation_dice_keys = frozenset(dice_logger.columns.values())

    def on_train_batch_end(self, batch: int, logs: dict[str, Any] | None = None) -> None:
        """Print batch progress without per-head losses."""
        super().on_train_batch_end(batch, self._display_logs(logs))

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Print the compact training and validation summary."""
        super().on_epoch_end(epoch, self._display_logs(logs))

    def _display_logs(self, logs: dict[str, Any] | None) -> dict[str, Any]:
        logs = logs or {}
        display = {}
        for name, value in logs.items():
            if name in self._validation_dice_keys and self._validation_monitor not in logs:
                continue
            metric = name.removeprefix("val_")
            head, _, suffix = metric.partition("_")
            if head == "aux" and suffix.partition("_")[0].isdigit():
                continue
            if metric != "final_loss" and name != "val_foreground_dice_ema":
                alias = self._aliases.get(name, name)
                display[name if alias in logs else alias] = value
        return dict(sorted(display.items(), key=lambda item: item[0].startswith("val_")))


class TrainingCSVLogger(keras.callbacks.CSVLogger):
    """Keep CSV columns aligned across skipped validation and resumed fits."""

    def __init__(
        self,
        filename: str,
        *,
        append: bool = False,
        dice_columns: Mapping[str, str] | None = None,
        include_validation: bool = True,
    ) -> None:
        super().__init__(filename, append=append)
        self._dice_columns = dict(dice_columns or {})
        self._dice_keys = frozenset(self._dice_columns.values())
        self._include_validation = include_validation

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        """On append, reuse the existing header instead of inferring a new schema."""
        super().on_train_begin(logs)
        if self.append and not self.append_header:
            with Path(self.filename).open(newline="", encoding="utf-8") as stream:
                self.keys = next(csv.reader(stream))[1:]

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Keep headers consistent for training-only and scheduled validation runs."""
        if logs and self.keys is None and not self._include_validation:
            # Keras infers val_* columns when given only training metrics.
            self.keys = sorted(name for name in logs if not name.startswith("val_"))
        if logs and self._dice_columns:
            validation = {name for name in logs if name.startswith("val_")}
            if self.keys is None and validation and validation <= self._dice_keys:
                # Keras normally infers these columns if there are no validation keys yet.
                logs = {
                    **logs,
                    **{
                        f"val_{name}": "NA"
                        for name in logs
                        if not name.startswith("val_") and f"val_{name}" not in logs
                    },
                }
            elif self.keys is not None:
                # An existing numbered CSV keeps its header; History still uses names.
                aliases = {
                    column: logs[name]
                    for column, name in self._dice_columns.items()
                    if column in self.keys and column not in logs and name in logs
                }
                if aliases:
                    logs = {**logs, **aliases}
        super().on_epoch_end(epoch, logs)


# Trainer


class nnUNetTrainer:
    """Manage nnU-Net compilation and the Keras training loop.

    Subclass this trainer to customize the defaults used by
    :meth:`nnUNetPipeline.compile`. The supported extension methods are
    :meth:`create_loss` and :meth:`create_metrics`. Call the parent method
    when extending a default; direct ``loss``, ``metrics``, or ``optimizer``
    arguments passed to ``pipeline.compile`` replace the corresponding
    trainer result. The default optimizer is internal and is replaced directly
    through ``pipeline.compile(optimizer=...)``.

    A trainer can be constructed without ``model`` as a reusable recipe. The
    pipeline clones that recipe into a fresh runtime trainer for each fold.

    Parameters
    ----------
    model         : compiled or uncompiled Keras model; omit for a recipe
    train_dataset : iterable yielding (image, label) batches
                    image: [B, *spatial, C], label: [B, *spatial]
    val_dataset   : same format, used for validation
    plan          : nnUNetPlan (provides n_classes, patch_size, …)
    train_config  : TrainingConfig (hyperparameters)
    fold          : numbered cross-validation fold, or "all" for a whole-dataset refit
    configuration : which plan entry to use ('3d_fullres', '2d', …)
    loss          : custom loss function or list of losses (will be summed)
    metrics       : list of custom metric functions/objects
    """

    def __init__(
        self,
        model=None,
        train_dataset=None,
        val_dataset=None,
        plan=None,
        train_config=None,
        fold=0,
        configuration="3d_fullres",
        loss=None,
        metrics=None,
        run_metadata=None,
        compile_kwargs=None,
        auto_compile=True,
    ):
        self._validation_task: TaskSpec | None = None
        # A trainer constructed without runtime objects is a reusable recipe.
        # Subclasses can attach architecture options before the pipeline clones
        # the recipe into a fold-specific runtime trainer.
        if model is None:
            self._recipe_mode = True
            return

        self._recipe_mode = False
        self.model = model
        self.train_dataset = train_dataset
        self._training_stream = None
        self.val_dataset = val_dataset
        self.plan = plan
        self.cfg = train_config
        self.fold = fold
        self.configuration = configuration
        self.run_metadata = run_metadata or {}

        # Resolve network config for this configuration
        self.net_cfg = plan.configurations.get(configuration)
        self.n_classes = self.net_cfg.n_classes if self.net_cfg else 2
        self.task_type = getattr(plan, "task_type", "multi_class")

        # Output directory
        self.output_dir = (
            Path(train_config.checkpoint_dir)
            / plan.dataset_name
            / plan.network_type
            / configuration
            / f"fold_{fold}"
        )
        self.custom_loss_fn = loss
        self.custom_metrics = metrics
        self.compile_kwargs = dict(compile_kwargs or {})
        self.use_default_lr_schedule = "optimizer" not in self.compile_kwargs

        if auto_compile:
            self.compile()

    def create_runtime(
        self,
        *,
        model,
        train_dataset,
        val_dataset,
        plan,
        train_config,
        fold=0,
        configuration="3d_fullres",
    ):
        """Clone this recipe into an uncompiled fold-specific trainer.

        Recipe attributes, including subclass constructor options, are copied
        before runtime state is attached. The returned trainer has no shared
        model, optimizer, loss, metric, or training state with another fold.
        """
        if not getattr(self, "_recipe_mode", False):
            raise ValueError("create_runtime() requires a recipe trainer created without a model.")
        runtime = copy.deepcopy(self)
        runtime._recipe_mode = False
        runtime.model = model
        runtime.train_dataset = train_dataset
        runtime.val_dataset = val_dataset
        runtime.plan = plan
        runtime.cfg = train_config
        runtime.fold = fold
        runtime.configuration = configuration
        runtime.run_metadata = {}
        runtime.net_cfg = plan.configurations.get(configuration)
        runtime.n_classes = runtime.net_cfg.n_classes if runtime.net_cfg else 2
        runtime.task_type = getattr(plan, "task_type", "multi_class")
        runtime.output_dir = (
            Path(train_config.checkpoint_dir)
            / plan.dataset_name
            / plan.network_type
            / configuration
            / f"fold_{fold}"
        )
        runtime.custom_loss_fn = None
        runtime.custom_metrics = None
        runtime.compile_kwargs = {}
        runtime.use_default_lr_schedule = True
        return runtime

    def compile(self, **kwargs):
        """Compile the trainer's model with Keras-compatible options.

        Omitted ``optimizer``, ``loss``, and ``metrics`` values use the
        trainer defaults. Supplied values replace those defaults. Composition
        with the defaults belongs in :meth:`create_loss` and
        :meth:`create_metrics` overrides.
        """
        self.compile_kwargs = dict(kwargs)
        self.use_default_lr_schedule = "optimizer" not in self.compile_kwargs
        self._compile_model()

    def create_network(self, network_context: NetworkContext):
        """Create the plan-compatible network for a pipeline configuration.

        Subclasses may replace this method to customize the network while
        retaining the planner-derived context. The default implementation
        builds MedicAI's dynamic U-Net from the selected ``NetworkConfig``.
        Network creation is fold-independent; fold-specific initialization
        belongs to a later trainer lifecycle hook.
        """
        return build_unet_from_config(
            network_context.plan_config,
            jax_shuffle_upsampling=network_context.jax_shuffle_upsampling,
        )

    def architecture_config(self, network_context: NetworkContext):
        """Return serializable architecture provenance for the network hook."""
        return {
            "family": (
                "medicai_residual_encoder_unet"
                if network_context.plan_config.encoder_blocks_per_stage is not None
                else "medicai_dynamic_unet"
            ),
            **(
                {"plain_block_revision": 3}
                if type(self.model) is UNet and self.model.encoder_blocks_per_stage is None
                else {}
            ),
            "configuration": network_context.configuration,
            "network_config": network_context.plan_config.to_dict(),
        }

    def derive_output_spec(self) -> OutputSpec:
        """Build the model and validate its planned input and output contract.

        The built-in U-Net infers output shapes from a symbolic channel-last
        patch. Custom models keep their concrete probe so data-dependent call
        logic and custom output validation behave as before.
        """
        if self.net_cfg is None:
            raise ValueError(f"No network configuration for {self.configuration!r}.")
        input_shape = (1, *self.net_cfg.patch_size, self.net_cfg.input_channels)
        builtin = type(self.model) is UNet
        probe = (
            keras.Input(batch_shape=input_shape, dtype="float32")
            if builtin
            else keras.ops.zeros(input_shape, dtype="float32")
        )
        outputs = self.model(probe, training=True)
        if isinstance(outputs, dict):
            output_map = outputs
            if builtin:
                # Abstract tracing may sort dict keys; checkpoint specs use final-first order.
                names = ("final", *(f"aux_{index}" for index in range(self.model.n_pooling - 1)))
                output_map = {name: outputs[name] for name in names}
        elif isinstance(outputs, (list, tuple)):
            names = getattr(self.model, "output_names", None) or (
                "final",
                *(f"aux_{index}" for index in range(len(outputs) - 1)),
            )
            output_map = dict(zip(names, outputs, strict=True))
        else:
            output_map = {"final": outputs}

        if "final" not in output_map:
            raise ValueError("The network output contract must contain a 'final' output.")
        expected_channels = self.net_cfg.n_classes
        expected_output_rank = len(self.net_cfg.patch_size) + 1
        final_shape = tuple(int(value) for value in output_map["final"].shape[1:])
        if len(final_shape) != expected_output_rank:
            raise ValueError(
                f"Network output rank {len(final_shape) + 1} is incompatible with "
                f"{self.configuration!r} input rank {len(self.net_cfg.patch_size) + 2}."
            )
        if final_shape[:-1] != tuple(self.net_cfg.patch_size):
            raise ValueError(
                "The network final output spatial shape "
                f"{final_shape[:-1]} does not match the planned patch size "
                f"{tuple(self.net_cfg.patch_size)}."
            )
        final_channels = final_shape[-1]
        if final_channels != expected_channels:
            raise ValueError(
                f"The network final output has {final_channels} channels; "
                f"the plan requires {expected_channels}."
            )

        final_spatial = final_shape[:-1]
        scales = {}
        channels = {}
        for name, output in output_map.items():
            shape = tuple(int(value) for value in output.shape[1:])
            if len(shape) != expected_output_rank or shape[-1] != expected_channels:
                raise ValueError(
                    f"Output {name!r} has incompatible shape {shape}; expected "
                    f"{expected_channels} channels and {len(final_spatial)} spatial dimensions."
                )
            scales[name] = tuple(
                dimension / final_dimension
                for dimension, final_dimension in zip(shape[:-1], final_spatial, strict=True)
            )
            channels[name] = shape[-1]

        target_encoding = (
            "region"
            if self.task_type == "region_based"
            else "binary" if self.task_type == "binary" else "categorical"
        )
        return OutputSpec(
            names=tuple(output_map),
            scales=scales,
            channels=channels,
            activation=self.net_cfg.output_activation,
            target_encoding=target_encoding,
        )

    def _checkpoint_metric(self) -> Any:
        metrics = self.metrics
        if isinstance(metrics, dict):
            metrics = metrics.get("final")
        if isinstance(metrics, (list, tuple)):
            return metrics[0] if metrics else None
        return metrics

    def _metric_monitor_name(self) -> str:
        """Return the final-output validation monitor or the total loss."""
        metric = self._checkpoint_metric()
        metric_name = metric if isinstance(metric, str) else getattr(metric, "name", None)
        metric_name = metric_name or getattr(metric, "__name__", None)
        if metric_name is None:
            return "val_loss"
        use_ds = (
            self.cfg.deep_supervision
            and self.net_cfg is not None
            and self.net_cfg.deep_supervision
            and self.net_cfg.n_pooling > 1
        )
        if use_ds:
            return f"val_final_{metric_name}"
        return f"val_{metric_name}"

    def _default_optimizer(self) -> nnUNetSGD:
        """Create standard nnU-Net SGD using Keras optimizer state management."""
        cfg = self.cfg
        optimizer_kwargs = {
            # Run signatures should not depend on Keras' process-local name counter.
            "name": "nnunet_sgd",
            "learning_rate": cfg.lr,
            "momentum": cfg.momentum,
            "nesterov": cfg.nesterov,
            "coupled_weight_decay": cfg.weight_decay,
            "global_clipnorm": 12.0,
            "use_ema": cfg.use_ema,
            "ema_momentum": cfg.ema_momentum,
        }
        # Keras treats gradient accumulation as disabled by default; when set,
        # gradient_accumulation_steps must be at least 2.
        if cfg.gradient_accumulation_steps > 1:
            optimizer_kwargs["gradient_accumulation_steps"] = cfg.gradient_accumulation_steps
        elif cfg.gradient_accumulation_steps != 1:
            raise ValueError("gradient_accumulation_steps must be 1 (disabled) or an integer >= 2.")
        return nnUNetSGD(**optimizer_kwargs)

    def create_loss(self) -> tuple[Any, dict[str, float] | None]:
        """Create default losses and weights; override to compose them.

        With deep supervision, weights halve at each lower resolution. The
        coarsest auxiliary head has zero weight and the remaining weights sum
        to one. A lone final head keeps its full weight.
        """
        cfg = self.cfg
        task_type = canonical_task_type(self.task_type)

        # Custom loss
        if self.custom_loss_fn is not None:
            base_loss = self.custom_loss_fn
        elif task_type in {"binary", "region_based"} or (
            task_type == "multi_class" and not self.plan.target_class_ids
        ):
            batch_dice = self.configuration in {"2d", "3d_cascade_fullres"} or (
                self.configuration == "3d_fullres" and self.plan.plan_3d_lowres is not None
            )
            base_loss = nnUNetDiceCELoss(
                task_type=task_type,
                num_classes=self.n_classes,
                batch_dice=batch_dice,
                ignore_class_ids=self.plan.ignore_class_ids,
                name=(
                    "sparse_dice_crossentropy"
                    if task_type == "multi_class"
                    else "binary_dice_crossentropy"
                ),
            )
        else:
            # Explicit class subsets keep the MedicAI selection contract.
            base_loss = SparseDiceCELoss(
                from_logits=False,
                num_classes=self.n_classes,
                target_class_ids=self.plan.target_class_ids or None,
                ignore_class_ids=self.plan.ignore_class_ids or None,
            )

        # Deep supervision setup
        if cfg.deep_supervision and self.net_cfg and self.net_cfg.deep_supervision:
            names = ["final", *(f"aux_{i}" for i in range(self.net_cfg.n_pooling - 1))]
            raw_weights = [0.5**i for i in range(len(names))]
            if len(names) > 1:
                raw_weights[-1] = 0.0
            total = sum(raw_weights)
            loss_weights = {
                name: weight / total for name, weight in zip(names, raw_weights, strict=True)
            }
            losses = base_loss if isinstance(base_loss, dict) else dict.fromkeys(names, base_loss)
            return losses, loss_weights

        return base_loss, None

    def create_metrics(self) -> list[Any]:
        """Create pooled foreground Dice, or override to customize the metrics."""
        if self.custom_metrics is not None:
            if isinstance(self.custom_metrics, (list, tuple)):
                return list(self.custom_metrics)
            return [self.custom_metrics]

        return [
            nnUNetForegroundDice(
                task_type=self.task_type,
                num_classes=self.n_classes,
                target_class_ids=self.plan.target_class_ids,
                ignore_class_ids=self.plan.ignore_class_ids,
            )
        ]

    def _metrics_for_model_outputs(self, metrics):
        """Route flat metric lists to the final deep-supervision output only."""
        use_deep_supervision = (
            self.cfg.deep_supervision and self.net_cfg is not None and self.net_cfg.deep_supervision
        )
        if not use_deep_supervision or metrics is None:
            return metrics

        output_names = [
            "final",
            *(f"aux_{index}" for index in range(self.net_cfg.n_pooling - 1)),
        ]
        if isinstance(metrics, dict):
            unexpected_outputs = set(metrics) - set(output_names)
            if unexpected_outputs:
                raise ValueError(
                    "Metric mapping contains unknown model output(s): "
                    f"{sorted(unexpected_outputs)}. Expected keys from {output_names}."
                )
            return {name: metrics.get(name, []) for name in output_names}

        metric_list = list(metrics) if isinstance(metrics, (list, tuple)) else [metrics]
        return {name: metric_list if name == "final" else [] for name in output_names}

    def _compile_model(self):
        """Compile the Keras model using resolved components."""
        default_loss, default_loss_weights = self.create_loss()
        if (
            type(self.model) is UNet
            and self.model.output_activation == "softmax"
            and canonical_task_type(self.task_type) == "multi_class"
            and not self.plan.target_class_ids
            and self.custom_loss_fn is None
            and "loss" not in self.compile_kwargs
            and type(self).create_loss is nnUNetTrainer.create_loss
        ):
            # Custom losses, including recipes that compose create_loss(), keep probabilities.
            default_loss = keras.tree.map_structure(
                lambda loss: nnUNetDiceCELoss.from_config(
                    {**loss.get_config(), "from_logits": True}
                ),
                default_loss,
            )
        default_metrics = self.create_metrics()
        compile_args = {
            "optimizer": self._default_optimizer(),
            "loss": default_loss,
            "loss_weights": default_loss_weights,
            "metrics": default_metrics,
        }
        compile_args.update(self.compile_kwargs)
        compile_args["metrics"] = self._metrics_for_model_outputs(compile_args.get("metrics"))
        self.model.compile(**compile_args)
        self.optimizer = self.model.optimizer
        self.losses = compile_args["loss"]
        self.loss_weights = compile_args.get("loss_weights")
        self.metrics = compile_args.get("metrics") or []

    @staticmethod
    def _json_safe(value):
        """Convert common configuration values to stable JSON-compatible data."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple)):
            return [nnUNetTrainer._json_safe(item) for item in value]
        if isinstance(value, dict):
            config = {str(key): nnUNetTrainer._json_safe(item) for key, item in value.items()}
            registered = config.get("registered_name")
            # Keras wrappers serialize inner objects inside get_config().
            if isinstance(registered, str) and "class_name" in config:
                cls = keras.saving.get_registered_object(registered)
                if cls in _BUILTIN_COMPILE_TYPES:
                    config["class_name"] = registered.split(">", 1)[-1].removeprefix("_")
            return config
        if hasattr(value, "get_config"):
            cls = type(value)
            # Use stable Keras identifiers for the built-in compile objects in run metadata.
            name = cls.__qualname__
            if cls in _BUILTIN_COMPILE_TYPES:
                name = keras.saving.get_registered_name(cls).split(">", 1)[-1]
            return {
                "class": f"{cls.__module__}.{name}",
                "config": nnUNetTrainer._json_safe(value.get_config()),
            }
        return {
            "class": f"{type(value).__module__}.{type(value).__qualname__}",
            "repr": repr(value),
        }

    def _run_signature(self):
        cfg = self.cfg.to_dict()
        cfg.pop("checkpoint_dir", None)
        weights = self.loss_weights
        if isinstance(weights, dict) and weights == {"final": 1.0}:
            weights = None  # A unit weight on a lone output changes no objective.
        return self._json_safe(
            {
                "dataset": self.plan.dataset_name,
                "network": self.plan.network_type,
                "transpose_forward": self.plan.transpose_forward,
                **(
                    {"separate_coarse_axis": True}
                    if self.plan.uses_separate_coarse_axis(self.configuration)
                    else {}
                ),
                **({"label_aware_resampling": True} if self.plan.label_aware_resampling else {}),
                **(
                    {"image_resampling": self.plan.image_resampling}
                    if self.plan.image_resampling != "linear"
                    else {}
                ),
                **(
                    {"normalization_version": self.plan.normalization_version}
                    if self.plan.normalization_version != _LEGACY_NORMALIZATION_VERSION
                    else {}
                ),
                "trainer": f"{type(self).__module__}.{type(self).__qualname__}",
                "configuration": self.configuration,
                "fold": self.fold,
                "network_config": self.net_cfg.to_dict() if self.net_cfg else None,
                "architecture": self._json_safe(getattr(self, "architecture", None)),
                "output_spec": self._json_safe(
                    getattr(self, "output_spec", None).to_dict()
                    if getattr(self, "output_spec", None) is not None
                    else None
                ),
                "task_type": self.task_type,
                "target_class_ids": self.plan.target_class_ids,
                "ignore_class_ids": self.plan.ignore_class_ids,
                "training_config": cfg,
                "run_metadata": self.run_metadata,
                "compile_config": self._json_safe(
                    {
                        "optimizer": self.optimizer,
                        "loss": self.losses,
                        **({"loss_weights": weights} if weights is not None else {}),
                        "metrics": self.metrics,
                        "compile_kwargs": self.compile_kwargs,
                    }
                ),
            }
        )

    def run(self, callbacks=None, resume=False, fit_kwargs=None):
        """
        Execute the full training loop using model.fit().

        Returns
        -------
        dict with training history
        """
        cfg = self.cfg
        if callbacks is None:
            callbacks = []
        else:
            callbacks = list(callbacks)
        fit_kwargs = dict(fit_kwargs or {})
        callback_signature = []
        for callback in callbacks:
            try:
                config = callback.get_config()
            except (AttributeError, NotImplementedError):
                config = None
            callback_signature.append(
                {
                    "class": f"{type(callback).__module__}.{type(callback).__qualname__}",
                    "config": self._json_safe(config),
                }
            )
        self.run_metadata["fit_kwargs"] = self._json_safe(fit_kwargs)
        self.run_metadata["callbacks"] = callback_signature
        self.output_dir.mkdir(parents=True, exist_ok=True)

        monitor_name = self._metric_monitor_name()
        checkpoint_metric = self._checkpoint_metric()
        backup_dir = self.output_dir / "training_backup"
        run_config_path = self.output_dir / "training_run.json"
        run_signature = self._run_signature()

        has_backup = backup_dir.exists() and any(backup_dir.iterdir())
        if not resume and has_backup:
            raise ValueError(
                "An interrupted training backup already exists. Pass resume=True to restore it, "
                "or choose a new output directory for a fresh run."
            )
        if resume and run_config_path.exists():
            with run_config_path.open(encoding="utf-8") as stream:
                previous_signature = json.load(stream)
            current_inputs = self.run_metadata.get("training_data")
            if has_backup and current_inputs is not None:
                previous_metadata = previous_signature.get("run_metadata", {})
                require_same_training_inputs(previous_metadata.get("training_data"), current_inputs)
                if "validation_sources" in self.run_metadata:
                    # A byte-identical cache can supply source hashes to older backups.
                    previous_metadata.setdefault(
                        "validation_sources", self.run_metadata["validation_sources"]
                    )
            previous_compile = previous_signature.get("compile_config", {})
            if (
                "loss_weights" in run_signature["compile_config"]
                and isinstance(previous_compile, dict)
                and "loss_weights" not in previous_compile
            ):
                # Earlier signatures only recorded weights explicitly supplied to compile().
                explicit_weights = previous_compile.get("compile_kwargs", {}).get("loss_weights")
                if explicit_weights is not None:
                    previous_compile["loss_weights"] = explicit_weights
            if previous_signature != run_signature:
                raise ValueError(
                    "Cannot resume because training settings differ from the interrupted run. "
                    "Keep epochs, steps_per_epoch, batch size, patch size, optimizer, learning "
                    "rate schedule, loss weights, dataset split, augmentation, and distribution "
                    "unchanged. "
                    "Use a new output directory if the previous effective weights were not saved."
                )
        elif resume and has_backup:
            raise ValueError(
                "A training backup exists without its run configuration; refusing to resume "
                "with an unverifiable schedule."
            )
        if self._training_stream is not None:
            start_epoch = (
                read_backup_epoch(backup_dir, cfg.n_epochs)
                if resume and has_backup
                else fit_kwargs.get("initial_epoch", 0)
            )
            if type(start_epoch) is not int or not 0 <= start_epoch <= cfg.n_epochs:
                raise ValueError("initial_epoch must be an integer in [0, epochs].")
            if start_epoch:
                # Keras can inspect one batch even if the final epoch already finished.
                self.train_dataset = self._training_stream(min(start_epoch, cfg.n_epochs - 1))
        with run_config_path.open("w", encoding="utf-8") as stream:
            json.dump(run_signature, stream, indent=2, sort_keys=True)

        # Internally required callbacks
        internal_callbacks = [
            nnUNetModelCheckpoint(
                self.output_dir,
                monitor=monitor_name,
                smooth=isinstance(checkpoint_metric, nnUNetForegroundDice),
                restore=resume and has_backup,
                save_every_n_epochs=cfg.save_every_n_epochs,
            ),
        ]
        dice_logger = None
        if (
            isinstance(checkpoint_metric, nnUNetForegroundDice)
            and self.custom_metrics is None
            and "metrics" not in self.compile_kwargs
        ):
            dice_logger = PatchDiceLogger(
                checkpoint_metric,
                monitor_name,
                task=self._validation_task,
                include_validation=self.val_dataset is not None,
            )
            internal_callbacks.append(dice_logger)
        internal_callbacks.append(
            TrainingCSVLogger(
                str(self.output_dir / "training_log.csv"),
                append=resume,
                dice_columns=dice_logger.columns if dice_logger is not None else None,
                include_validation=self.val_dataset is not None,
            )
        )

        if resume:
            internal_callbacks.append(
                keras.callbacks.BackupAndRestore(
                    backup_dir=str(backup_dir),
                    save_freq="epoch",
                )
            )

        if cfg.use_ema:
            internal_callbacks.append(keras.callbacks.SwapEMAWeights(swap_on_epoch=True))

        custom_lr_schedule = any(
            isinstance(
                callback,
                (keras.callbacks.LearningRateScheduler, keras.callbacks.ReduceLROnPlateau),
            )
            for callback in callbacks
        )
        if self.use_default_lr_schedule and cfg.lr_schedule == "poly" and not custom_lr_schedule:
            internal_callbacks.append(
                keras.callbacks.LearningRateScheduler(
                    lambda epoch, _lr: cfg.lr
                    * max(0.0, 1.0 - epoch / max(cfg.n_epochs, 1)) ** cfg.poly_exp
                )
            )

        all_callbacks = internal_callbacks + callbacks
        verbose = fit_kwargs.pop("verbose", 1)
        if verbose != 0 and not any(
            isinstance(callback, keras.callbacks.ProgbarLogger) for callback in callbacks
        ):
            all_callbacks.append(TrainingProgressLogger(dice_logger))

        # Execute training
        fit_history = self.model.fit(
            self.train_dataset,
            validation_data=self.val_dataset,
            epochs=cfg.n_epochs,
            steps_per_epoch=cfg.iters_per_epoch,
            callbacks=all_callbacks,
            shuffle=fit_kwargs.pop("shuffle", False),
            verbose=verbose,
            **fit_kwargs,
        )

        self.history = fit_history.history
        self._save_checkpoint("final_model.weights.h5")
        return self.history

    def _save_checkpoint(self, filename):
        path = self.output_dir / filename
        self.model.save_weights(str(path))

    def load_best_checkpoint(self):
        """Load the best stored weights into the model."""
        path = self.output_dir / "best_model.weights.h5"
        if path.exists():
            self.model.load_weights(str(path))
