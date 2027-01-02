"""Compare eager and compiled nnU-Net patch augmentation on JAX CPU."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import keras
import numpy as np

from medicai.trainers.nnunet.transforms.augmentation import (
    AugmentationConfig,
    AugmentationPipeline,
)
from medicai.trainers.nnunet.transforms.random.random_intensity import image_transforms
from medicai.transforms import Compose, RandomContrast, RandomGamma, TensorBundle

_SHARED_CONTROLS = {
    "contrast": RandomContrast,
    "gamma": RandomGamma,
    "inverted_gamma": RandomGamma,
}
_LABEL_IDS = (0, 1, 2, 4)
_RTOL, _ATOL = 1e-4, 2e-5


class _NoBarrierCompose(Compose):
    def apply(self, bundle: TensorBundle) -> TensorBundle:
        # Compose honors an apply override instead of inserting CPU barriers.
        return super().apply(bundle)


class _StagedCompose(Compose):
    def __init__(self, transforms: list):
        super().__init__(transforms, jit_compile=True)
        self.stages = tuple(Compose([transform], jit_compile=True) for transform in transforms)

    def __call__(self, inputs, meta=None) -> TensorBundle:
        if not self.stages:
            return super().__call__(inputs, meta)
        result = self.stages[0](inputs, meta)
        for stage in self.stages[1:]:
            result = stage(result)
        return result


def _boundary_compose(transforms: list, mode: str) -> Compose:
    if mode == "barrier_jit":
        return Compose(transforms, jit_compile=True)
    if mode == "no_barrier_jit":
        return _NoBarrierCompose(transforms, jit_compile=True)
    if mode == "staged_jit":
        return _StagedCompose(transforms)
    raise ValueError(f"Unknown JIT boundary mode: {mode!r}.")


_BOUNDARY_REFERENCES = {"no_barrier_jit": "barrier_jit", "staged_jit": "barrier_jit"}


def _timed_call(call: Callable, step: int) -> tuple[float, np.ndarray | tuple]:
    start = perf_counter()
    result = jax.block_until_ready(call(step))
    elapsed_ms = (perf_counter() - start) * 1000
    return elapsed_ms, jax.device_get(result)


def _measure(
    arms: dict[str, Callable],
    pairs: dict[str, str],
    warmup: int,
    iterations: int,
    image_shape: tuple[int, ...],
    *,
    unchanged_image: np.ndarray | None = None,
) -> dict:
    first = {}
    warm = {name: [] for name in arms}
    changed = {name: [] for name in arms}
    checks = {name: {"calls": 0, "mismatch_calls": 0, "max_abs_image_error": 0.0} for name in pairs}
    for step in range(1 + warmup + iterations):
        # Rotate the order so one arm does not always follow the others in warm timing.
        names = list(arms)
        offset = step % len(names)
        results = {}
        for name in names[offset:] + names[:offset]:
            elapsed_ms, result = _timed_call(arms[name], step)
            image, label = result if isinstance(result, tuple) else (result, None)
            if image.shape != image_shape or not np.isfinite(image).all():
                raise RuntimeError(f"{name}: invalid augmented image at call {step}.")
            if label is not None and (
                label.shape != image_shape[:-1] or not np.isin(label, _LABEL_IDS).all()
            ):
                raise RuntimeError(f"{name}: invalid augmented labels at call {step}.")
            if step == 0:
                first[name] = elapsed_ms
            elif step > warmup:
                warm[name].append(elapsed_ms)
                if unchanged_image is not None and not np.array_equal(image, unchanged_image):
                    changed[name].append(elapsed_ms)
            results[name] = image, label

        for name, reference in pairs.items():
            image, label = results[name]
            expected_image, expected_label = results[reference]
            comparison = checks[name]
            comparison["calls"] += 1
            comparison["mismatch_calls"] += int(
                not np.allclose(image, expected_image, rtol=_RTOL, atol=_ATOL)
                or not np.array_equal(label, expected_label)
            )
            comparison["max_abs_image_error"] = max(
                comparison["max_abs_image_error"], float(np.max(np.abs(image - expected_image)))
            )

    timing = {}
    for name, times in warm.items():
        timing[name] = {
            "first_call_ms": first[name],
            "warm_median_ms": median(times),
            "warm_p95_ms": float(np.percentile(times, 95)),
        }
        if unchanged_image is not None:
            timing[name]["changed_warm_calls"] = len(changed[name])
            timing[name]["changed_warm_median_ms"] = (
                median(changed[name]) if changed[name] else None
            )
    comparisons = {name: {"reference": pairs[name], **check} for name, check in checks.items()}
    result = {"timing": timing, "comparisons": comparisons}
    if "eager" in timing:
        result["eager_over_jit"] = (
            timing["eager"]["warm_median_ms"] / timing["jit"]["warm_median_ms"]
        )
    if "barrier_jit" in warm:
        ratios = {}
        for name, reference in _BOUNDARY_REFERENCES.items():
            paired = [x / y for x, y in zip(warm[name], warm[reference], strict=True)]
            ratios[name] = {"median": median(paired), "faster_calls": sum(x < 1.0 for x in paired)}
        result["paired_warm_ratios_over_barrier_jit"] = ratios
    return result


def _image_call(compose: Compose, image: jax.Array) -> Callable:
    return lambda _: compose({"image": image})["image"]


def _intensity_report(
    image: np.ndarray, args: argparse.Namespace, *, boundaries: bool = False
) -> dict:
    layout = "HWC" if image.ndim == 3 else "DHWC"
    tensor = jax.device_put(image).block_until_ready()
    config = AugmentationConfig(intensity_augmentation=True)

    def recipe() -> tuple[list, list[dict]]:
        stages, settings = image_transforms(config, layout, (), args.seed)
        if args.force_active:
            for stage, options in zip(stages, settings, strict=True):
                stage.prob = options["prob"] = 1.0
                if "channel_prob" in options:
                    stage.channel_prob = options["channel_prob"] = 1.0
        return stages, settings

    if boundaries:
        arms = {
            mode: _image_call(_boundary_compose(recipe()[0], mode), tensor)
            for mode in ("barrier_jit", *_BOUNDARY_REFERENCES)
        }
        return _measure(
            arms,
            _BOUNDARY_REFERENCES,
            args.warmup,
            args.iterations,
            image.shape,
            unchanged_image=image,
        )

    eager_stages, settings = recipe()
    jit_stages, _ = recipe()
    report = {}
    for index, (eager, jit, setting) in enumerate(
        zip(eager_stages, jit_stages, settings, strict=True)
    ):
        name = setting["transform"]
        arms = {
            "eager": _image_call(Compose([eager]), tensor),
            "jit": _image_call(Compose([jit], jit_compile=True), tensor),
        }
        pairs = {"jit": "eager"}
        if name in _SHARED_CONTROLS:
            options = {key: value for key, value in setting.items() if key != "transform"}
            # The recipe has all seven stages enabled, so index is the original seed offset.
            for key, compile_enabled in (("shared_eager", False), ("shared_jit", True)):
                shared = _SHARED_CONTROLS[name](
                    "image", input_layout=layout, seed=args.seed + index, **options
                )
                arms[key] = _image_call(Compose([shared], jit_compile=compile_enabled), tensor)
            pairs.update(shared_eager="eager", shared_jit="jit")
        result = _measure(
            arms, pairs, args.warmup, args.iterations, image.shape, unchanged_image=image
        )
        if "shared_jit" in arms:
            timing = result["timing"]
            result["shared_jit_over_nnunet_jit"] = (
                timing["shared_jit"]["warm_median_ms"] / timing["jit"]["warm_median_ms"]
            )
        report[name] = {"implementation": type(eager).__name__, "recipe": setting, **result}

    arms = {
        "eager": _image_call(Compose(recipe()[0]), tensor),
        "jit": _image_call(Compose(recipe()[0], jit_compile=True), tensor),
    }
    report["intensity_compose"] = _measure(
        arms, {"jit": "eager"}, args.warmup, args.iterations, image.shape, unchanged_image=image
    )
    return report


def _patch_report(
    patch_size: tuple[int, ...], args: argparse.Namespace, *, boundaries: bool = False
) -> dict:
    report = {}
    modes = ("barrier_jit", *_BOUNDARY_REFERENCES) if boundaries else ("eager", "jit")
    pairs = _BOUNDARY_REFERENCES if boundaries else {"jit": "eager"}
    for intensity in (False, True):
        augmentors = {
            key: AugmentationPipeline(
                AugmentationConfig(intensity_augmentation=intensity),
                patch_size=patch_size,
                label_ids=_LABEL_IDS,
                seed=args.seed,
                jit_compile=key != "eager",
            )
            for key in modes
        }
        if boundaries:
            for key in _BOUNDARY_REFERENCES:
                augmentor = augmentors[key]
                # Reuse this arm's transform objects so patch-key seeding stays intact.
                augmentor.transform = _boundary_compose(augmentor.transform.transforms, key)
                if augmentor.patch_transform is not None:
                    augmentor.patch_transform = _boundary_compose(
                        augmentor.patch_transform.transforms, key
                    )
        source_shape = augmentors[modes[0]].initial_patch_size
        rng = np.random.default_rng(args.seed)
        image = rng.standard_normal((*source_shape, args.channels), dtype=np.float32)
        label = rng.choice(np.asarray(_LABEL_IDS, dtype=np.int32), size=source_shape)

        def patch_call(augmentor: AugmentationPipeline) -> Callable:
            return lambda step: augmentor(image, label, patch_key=(args.seed, step, 0))

        name = "spatial_and_intensity" if intensity else "spatial_only"
        report[name] = {
            "source_shape": image.shape,
            **_measure(
                {key: patch_call(augmentor) for key, augmentor in augmentors.items()},
                pairs,
                args.warmup,
                args.iterations,
                (*patch_size, args.channels),
            ),
        }
    return report


def main() -> None:
    """Run a seeded, dataset-free 2D or 3D comparison and emit JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-size", type=int, nargs="+", default=(32, 32, 32))
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument(
        "--suite", choices=("intensity", "patch", "boundaries", "all"), default="all"
    )
    parser.add_argument(
        "--force-active", action="store_true", help="Force isolated intensity gates."
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if keras.config.backend() != "jax" or jax.default_backend() != "cpu":
        parser.error("Set KERAS_BACKEND=jax and JAX_PLATFORMS=cpu for this benchmark.")
    patch_size = tuple(args.patch_size)
    if len(patch_size) not in (2, 3) or min(*patch_size, args.channels, args.iterations) < 1:
        parser.error(
            "Specify two or three positive patch dimensions and positive channel/iteration counts."
        )
    if args.warmup < 0 or args.seed < 0:
        parser.error("Warmup and seed must be non-negative.")

    shape = (*patch_size, args.channels)
    report = {
        "jax_version": jax.__version__,
        "keras_version": keras.__version__,
        "device": "cpu",
        "patch_shape": shape,
        "seed": args.seed,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "parity_tolerance": {"rtol": _RTOL, "atol": _ATOL},
    }
    with keras.device("cpu"):
        if args.suite in ("intensity", "all"):
            image = np.random.default_rng(args.seed).standard_normal(shape, dtype=np.float32)
            report["intensity_force_active"] = args.force_active
            report["intensity"] = _intensity_report(image, args)
        if args.suite in ("patch", "all"):
            report["patch"] = _patch_report(patch_size, args)
        if args.suite == "boundaries":
            image = np.random.default_rng(args.seed).standard_normal(shape, dtype=np.float32)
            report["boundaries"] = {
                "intensity_force_active": args.force_active,
                "intensity_compose": _intensity_report(image, args, boundaries=True),
                "patch": _patch_report(patch_size, args, boundaries=True),
            }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
