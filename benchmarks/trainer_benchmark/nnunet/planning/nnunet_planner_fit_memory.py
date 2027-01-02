"""Measure GPU fit capacity at the two audited plain-planner boundaries."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import keras
import numpy as np

from benchmarks.trainer_benchmark.nnunet.planning.nnunet_planner_boundaries import (
    LABELS,
    Scenario,
    plan_medicai,
    save_json,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_brats import _profile_fit
from medicai.trainers.nnunet.models.dynamic_unet import build_unet_from_config
from medicai.trainers.nnunet.sampling.dataset import nnUNetDataset
from medicai.trainers.nnunet.training.trainer import nnUNetTrainer
from medicai.trainers.nnunet.utils.config import NetworkConfig, TrainingConfig, nnUNetPlan

PROFILES = {
    "2d": Scenario((56, 320, 320), (5.0, 0.8, 0.8)),
    "3d_fullres": Scenario((192, 256, 256), (1.0, 1.0, 1.0), 10.125),
}
ARMS = {
    "2d_current": ("2d", False),
    "2d_final_head": ("2d", True),
    "3d_current": ("3d_fullres", False),
    "3d_final_head": ("3d_fullres", True),
}
SEED = 19


def network_pair(configuration: str, *, smoke: bool = False) -> tuple[NetworkConfig, NetworkConfig]:
    """Rebuild the current and final-head-budget plans without changing training heads."""
    configs = []
    for final_head in (False, True):
        plan = plan_medicai(PROFILES[configuration], "plain", final_head_only=final_head)
        if plan["lowres_decision"] == "retained":
            raise ValueError("This capacity probe requires standalone, non-cascade plans.")
        row = plan["configurations"][configuration]
        patch_size = row["patch"]
        rank = len(patch_size)
        batch = row["batch"]
        strides, kernels = row["strides"][1:], row["kernels"]
        base, ceiling = row["features"][0], row["features"][-1]
        if smoke:
            patch_size = [24, 24] if rank == 2 else [24 if final_head else 16, 24, 24]
            batch = (3 if final_head else 2) if rank == 2 else 2
            strides, kernels = [[2] * rank] * 3, [[3] * rank] * 4
            base, ceiling = 4, 24
        configs.append(
            NetworkConfig(
                spatial_dims=rank,
                patch_size=patch_size,
                batch_size=batch,
                n_pooling=len(strides),
                base_filters=base,
                max_filters=ceiling,
                pool_op_kernel_sizes=strides,
                deep_supervision=True,
                n_classes=len(LABELS),
                n_modalities=1,
                output_activation="softmax",
                target_spacing=row["spacing"],
                conv_kernel_sizes=kernels,
            )
        )
    return configs[0], configs[1]


def synthetic_batch(
    pair: tuple[NetworkConfig, NetworkConfig], active: NetworkConfig
) -> tuple[np.ndarray, np.ndarray, str]:
    """Crop batch slots and patch extents from one common seeded channel-last input."""
    batch = max(config.batch_size for config in pair)
    spatial = tuple(max(axis) for axis in zip(*(c.patch_size for c in pair), strict=True))
    rng = np.random.default_rng(SEED)
    labels = np.zeros(spatial, dtype=np.int32)
    grid = np.ogrid[tuple(slice(n) for n in spatial)]
    center_distance = sum(
        ((axis - size * 0.45) / (size * 0.32)) ** 2
        for axis, size in zip(grid, spatial, strict=True)
    )
    labels[center_distance < 1] = 1
    labels[center_distance < 0.32] = 2
    labels = np.broadcast_to(labels[None, ..., None], (batch, *spatial, 1))
    image = rng.standard_normal(labels.shape, dtype=np.float32)
    image += 0.8 * labels
    digest = sha256(image.view(np.uint8))
    digest.update(np.ascontiguousarray(labels).view(np.uint8))
    crop = (slice(active.batch_size), *(slice(n) for n in active.patch_size), slice(None))
    return np.ascontiguousarray(image[crop]), np.ascontiguousarray(labels[crop]), digest.hexdigest()


def run_probe(
    arm: str, output: Path, *, on_gpu: bool, smoke: bool, warmup: int, steps: int
) -> None:
    """Fit real trainer steps against resident inputs and save sampled phase peaks."""
    configuration, final_head = ARMS[arm]
    pair = network_pair(configuration, smoke=smoke)
    config = pair[int(final_head)]
    policy = "mixed_float16" if on_gpu else "float32"
    report: dict[str, Any] = {
        "arm": arm,
        "stage": "setup",
        "smoke": smoke,
        "keras_version": keras.__version__,
        "medicai_version": version("medicai"),
        "backend": keras.config.backend(),
        "backend_version": version(keras.config.backend()),
        "device": "gpu:0" if on_gpu else "cpu",
        "precision": policy,
        "jit_compile": on_gpu,
        "planner_reference_gib": PROFILES[configuration].budget_gib,
        "network": config.to_dict(),
        "memory_phases": {},
    }

    def profile(name):
        report["stage"] = name
        save_json(output, report)
        phase = report["memory_phases"].setdefault(name, {})
        if on_gpu:
            return _profile_fit(phase, sample_interval_seconds=0.02, monitor_host=True)
        return nullcontext()

    try:
        if on_gpu and not keras.distribution.list_devices("gpu"):
            raise RuntimeError("No GPU is visible to Keras; do not report CPU fallback as GPU.")
        keras.utils.set_random_seed(SEED)
        keras.mixed_precision.set_global_policy(policy)

        with keras.device(report["device"]):
            with profile("setup"):
                patch, labels, digest = synthetic_batch(pair, config)
                plan = nnUNetPlan(
                    dataset_name="PlannerBoundaryMemory",
                    network_type=configuration,
                    task_type="multi_class",
                    plan_2d=config if configuration == "2d" else None,
                    plan_3d_fullres=config if configuration == "3d_fullres" else None,
                    selected_configuration=configuration,
                )
                training = TrainingConfig(iters_per_epoch=steps)
                # Use the sampler's target builder, but never iterate a dataset.
                sampler = nnUNetDataset(
                    [output.with_name("synthetic-only.npz")],
                    config.batch_size,
                    config.patch_size,
                    None,
                    training,
                    config,
                    augment=False,
                )
                targets = sampler._make_deep_supervision_targets(labels)
                report["shared_input_sha256"] = digest
                report["targets"] = {name: list(value.shape) for name, value in targets.items()}
                x = keras.ops.convert_to_tensor(patch)
                y = {key: keras.ops.convert_to_tensor(value) for key, value in targets.items()}
                del patch, labels, targets
                model = build_unet_from_config(config)
                trainer = nnUNetTrainer(
                    model=model,
                    plan=plan,
                    train_config=training,
                    configuration=configuration,
                    auto_compile=False,
                )
                trainer.output_spec = trainer.derive_output_spec()
                if set(trainer.output_spec.names) != set(y):
                    raise ValueError("Deep-supervision targets do not match the planned outputs.")
                trainer.compile(jit_compile=on_gpu)
                report["parameters"] = model.count_params()
                report["loss_weights"] = trainer.create_loss()[1]

            def updates():
                return int(keras.ops.convert_to_numpy(model.optimizer.iterations))

            def step():
                start = perf_counter()
                loss = float(model.train_on_batch(x, y, return_dict=True)["loss"])
                elapsed = perf_counter() - start
                if not np.isfinite(loss):
                    raise ValueError("Training produced a nonfinite loss.")
                return elapsed, loss

            with profile("first_step"):
                report["first_step_seconds"], report["first_loss"] = step()

            with profile("warmup"):
                # Let default mixed-precision loss scaling settle before the timed steps.
                n = 0
                while n < warmup or (updates() == 0 and n < warmup + 12):
                    step()
                    n += 1
                report["warmup_steps_after_first"] = n

            with profile("steady"):
                before = updates()
                timings = [step() for _ in range(steps)]
                report["steady_step_seconds"] = [seconds for seconds, _ in timings]
                report["median_steady_seconds"] = median(report["steady_step_seconds"])
                report["steady_optimizer_updates"] = updates() - before
                report["final_loss"] = timings[-1][1]
                if report["steady_optimizer_updates"] == 0:
                    raise RuntimeError("No optimizer update completed during the measured steps.")
        report["stage"] = "complete"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save_json(output, report)


def main() -> None:
    """Run one isolated training arm with the requested device."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=tuple(ARMS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--smoke", action="store_true", help="Use small synthetic patches and widths."
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 1:
        parser.error("Use positive warmup and measured step counts.")
    run_probe(
        args.arm,
        args.output,
        on_gpu=args.device == "gpu",
        smoke=args.smoke,
        warmup=args.warmup,
        steps=args.steps,
    )


if __name__ == "__main__":
    main()
