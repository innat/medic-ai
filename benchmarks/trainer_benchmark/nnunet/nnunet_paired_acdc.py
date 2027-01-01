"""Run independent MedicAI and upstream ACDC smoke fits on one shared patient split."""

import argparse
import gzip
import json
import os
import random
import re
import shutil
import subprocess
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import nibabel as nib
import numpy as np

CONFIGS = ("2d", "3d_fullres")
GROUPS = ("DCM", "HCM", "MINF", "NOR", "RV")
LABELS = {"background": 0, "RV": 1, "MYO": 2, "LV": 3}
DATASET = "Dataset927_ACDCSmoke"
DATASET_ID = "927"
TRAINER = "ACDCSmokeTrainer"
SEED = 1234
GEOMETRY_ATOL = 1e-4


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checksum(path):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def nifti_file(folder, stem):
    files = [folder / (stem + suffix) for suffix in (".nii", ".nii.gz")]
    existing = []
    for path in files:
        if path.is_file():
            existing.append(path)
        elif path.is_dir():
            # The Kaggle copy wraps some frames in NIfTI-named directories.
            existing.extend(
                child
                for child in path.iterdir()
                if child.is_file() and child.name.endswith((".nii", ".nii.gz"))
            )
    if len(existing) != 1:
        raise ValueError(f"Expected exactly one NIfTI file for {folder / stem}: {existing}.")
    return existing[0]


def cohort(dataset_root, patients_per_group=3):
    """Select equal diagnostic groups from training only and keep ED/ES together."""
    roots = {
        path.parent
        for path in dataset_root.rglob("patient001")
        if path.is_dir() and path.parent.name == "training" and (path / "Info.cfg").is_file()
    }
    if len(roots) != 1 or patients_per_group < 2:
        raise ValueError(f"Expected a single labeled training tree and at least 2 folds: {roots}.")
    buckets = {key: [] for key in GROUPS}
    for folder in sorted(roots.pop().iterdir()):
        if not folder.is_dir() or not re.fullmatch(r"patient\d{3}", folder.name):
            continue
        info = dict(
            (key.strip(), value.strip())
            for key, value in (
                line.split(":", 1)
                for line in (folder / "Info.cfg").read_text(encoding="utf-8-sig").splitlines()
                if ":" in line
            )
        )
        buckets[info["Group"]].append((folder, info))

    rng = random.Random(SEED)
    cases = {}
    for group, patients in buckets.items():
        if len(patients) < patients_per_group:
            raise ValueError(f"Not enough {group} patients for the balanced cohort.")
        for fold, (folder, info) in enumerate(rng.sample(patients, patients_per_group)):
            if info["ED"] == info["ES"]:
                raise ValueError(f"ED and ES refer to the same frame in {folder.name}.")
            for phase in ("ED", "ES"):
                case_id = f"{folder.name}_frame{int(info[phase]):02d}"
                image = nifti_file(folder, case_id)
                label = nifti_file(folder, case_id + "_gt")
                header = nib.load(image)
                cases[case_id] = {
                    "patient": folder.name,
                    "group": group,
                    "phase": phase,
                    "fold": fold,
                    "image": str(image),
                    "label": str(label),
                    "image_sha256": checksum(image),
                    "label_sha256": checksum(label),
                    "shape_xyz": list(header.shape),
                    "spacing_xyz_mm": [float(v) for v in header.header.get_zooms()[:3]],
                }
                if len(header.shape) != 3:
                    raise ValueError(f"Expected a 3D ED/ES volume for {case_id}.")
    ids = sorted(cases)
    folds = [
        {
            "train": [i for i in ids if cases[i]["fold"] != fold],
            "val": [i for i in ids if cases[i]["fold"] == fold],
        }
        for fold in range(patients_per_group)
    ]
    return cases, folds


def as_gzip(source, destination):
    if source.name.endswith(".nii.gz"):
        shutil.copyfile(source, destination)
    else:
        copy_with_header(source, destination)


def copy_with_header(source: Path, destination: Path, affine: np.ndarray | None = None) -> None:
    """Copy a NIfTI to deterministic gzip, rewriting only the header if requested."""
    with (
        nib.openers.ImageOpener(source, "rb") as stream,
        destination.open("wb") as output,
        gzip.GzipFile(filename="", fileobj=output, mode="wb", compresslevel=1, mtime=0) as zipped,
    ):
        if affine is not None:
            # Reading the on-disk header retains the original offset and scaling.
            header = nib.Nifti1Header.from_fileobj(stream, check=False)
            header.set_qform(affine, code=2, strip_shears=False)
            header.set_sform(affine, code=2)
            header.write_to(zipped)
        shutil.copyfileobj(stream, zipped)


def acdc_affine(path: Path) -> tuple[np.ndarray, bool, tuple[int, ...]]:
    """Resolve a consistent affine or the Kaggle copy's uncoded-qform, unit-sform case."""
    image = nib.load(path)
    if type(image) is not nib.Nifti1Image or image.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI-1 file for {path}.")
    affine = image.affine
    qform, qcode = image.get_qform(coded=True)
    _, scode = image.get_sform(coded=True)
    zooms = np.asarray(image.header.get_zooms()[:3])
    sizes = np.linalg.norm(affine[:3, :3], axis=0)
    if not (np.isfinite(affine).all() and np.isfinite(zooms).all() and (zooms > 0).all()):
        raise ValueError(f"Invalid spacing or affine for {path}.")
    if qcode and scode and not np.allclose(qform, affine, rtol=0, atol=GEOMETRY_ATOL):
        raise ValueError(f"Coded qform and sform disagree for {path}.")
    if np.allclose(sizes, zooms, rtol=0, atol=GEOMETRY_ATOL):
        return affine, False, image.shape

    axes = np.abs(affine[:3, :3])
    if (
        qcode
        or not scode
        or not np.allclose(axes, np.round(axes), rtol=0, atol=GEOMETRY_ATOL)
        or not np.allclose(axes.T @ axes, np.eye(3), rtol=0, atol=GEOMETRY_ATOL)
    ):
        raise ValueError(f"Cannot reconcile conflicting affine scales and header zooms for {path}.")
    affine = affine.copy()
    affine[:3, :3] *= zooms / sizes
    return affine, True, image.shape


def stage_cases(cases: dict[str, dict], destination: Path) -> dict[str, dict]:
    """Stage one canonical cohort and record both raw and staged file digests."""
    destination.mkdir(parents=True, exist_ok=True)
    staged = {}
    for case_id, case in cases.items():
        sources = {key: Path(case[key]) for key in ("image", "label")}
        affine, fix_image, shape = acdc_affine(sources["image"])
        label_affine, fix_label, label_shape = acdc_affine(sources["label"])
        if shape != label_shape or not np.allclose(
            affine, label_affine, rtol=0, atol=GEOMETRY_ATOL
        ):
            raise ValueError(f"ACDC case {case_id} has mismatched image/label geometry.")
        row = dict(case, affine_xyz=affine.tolist(), reconciled=[])
        for key, needs_fix in (("image", fix_image), ("label", fix_label)):
            source = sources[key]
            path = (destination / f"{case_id}_{key}.nii.gz").resolve()
            if source.resolve() == path:
                raise ValueError(f"Cannot overwrite source ACDC file {source}.")
            if needs_fix:
                copy_with_header(source, path, affine if key == "image" else label_affine)
                row["reconciled"].append(key)
            else:
                as_gzip(source, path)
            row[key] = str(path)
            row[f"raw_{key}_sha256"] = case.get(f"{key}_sha256") or checksum(source)
            row[f"{key}_sha256"] = checksum(path)
        staged[case_id] = row
    return staged


def verify_simpleitk_geometry(cases: dict[str, dict]) -> None:
    """Require the staged volumes to have the same voxel grids in both readers."""
    import SimpleITK as sitk

    lps_to_ras = np.diag([-1, -1, 1, 1])
    for case in cases.values():
        for key in ("image", "label"):
            path = case[key]
            image = nib.load(path)
            sitk_image = sitk.ReadImage(path)
            affine = np.eye(4)
            affine[:3, :3] = np.asarray(sitk_image.GetDirection()).reshape(3, 3) * (
                sitk_image.GetSpacing()
            )
            affine[:3, 3] = sitk_image.GetOrigin()
            if image.shape != sitk_image.GetSize() or not np.allclose(
                image.affine, lps_to_ras @ affine, rtol=0, atol=GEOMETRY_ATOL
            ):
                raise ValueError(f"NiBabel and SimpleITK disagree on the staged grid: {path}.")


def fingerprint_snapshot(engine: str, cases: dict[str, dict], raw: dict) -> dict:
    """Put the shared geometry fields in DHW order with explicit case IDs."""
    upstream = engine == "upstream"
    sizes = raw["shapes_after_crop" if upstream else "sizes"]
    stats = raw["foreground_intensity_properties_per_channel" if upstream else "intensity_stats"]
    by_case = {}
    for (case_id, case), spacing, size in zip(
        sorted(cases.items()), raw["spacings"], sizes, strict=True
    ):
        by_case[case_id] = {
            "spacing_dhw": spacing,
            "cropped_shape_dhw": size,
            "retained_fraction": float(np.prod(size) / np.prod(case["shape_xyz"])),
        }
    return {
        "cases": by_case,
        "median_spacing_dhw": np.median(raw["spacings"], axis=0).tolist(),
        "median_cropped_shape_dhw": np.median(sizes, axis=0).tolist(),
        "median_retained_fraction": float(
            np.median([row["retained_fraction"] for row in by_case.values()])
        ),
        "foreground_intensity_stats": stats["0" if upstream else "cineMRI"],
        "raw": raw,
    }


def score_exports(predictions, cases, ids):
    """Use the same source-grid scoring, excluding reference/prediction empty ties."""
    rows = {}
    for case_id in ids:
        case = cases[case_id]
        expected = nib.load(case["label"])
        observed = nib.load(predictions / f"{case_id}.nii.gz")
        if expected.shape != observed.shape:
            raise ValueError(f"Wrong source shape for {case_id}: {observed.shape}.")
        np.testing.assert_allclose(
            observed.affine, expected.affine, rtol=0, atol=GEOMETRY_ATOL, err_msg=case_id
        )
        truth, mask = np.asarray(expected.dataobj), np.asarray(observed.dataobj)
        if not np.isin(mask, list(LABELS.values())).all():
            raise ValueError(f"Invalid predicted labels for {case_id}.")
        dice = {}
        for name, value in list(LABELS.items())[1:]:
            left, right = (truth == value), (mask == value)
            count = np.count_nonzero(left) + np.count_nonzero(right)
            dice[name] = float(2 * np.count_nonzero(left & right) / count) if count else None
        rows[case_id] = {"phase": case["phase"], "group": case["group"], "dice": dice}

    def mean(values):
        return float(np.mean(values)) if values else None

    means = {
        label: mean([row["dice"][label] for row in rows.values() if row["dice"][label] is not None])
        for label in list(LABELS)[1:]
    }
    return {
        "cases": rows,
        "mean_by_class": means,
        "mean_fg": mean([value for value in means.values() if value is not None]),
    }


def run_command(*command, env=None):
    start = perf_counter()
    subprocess.run(command, check=True, env=env)
    return perf_counter() - start


def prepare_upstream(args, cases, folds, report):
    raw = args.work / "raw" / DATASET
    cache = args.work / "cache"
    images, labels, holdout = (raw / name for name in ("imagesTr", "labelsTr", "holdout"))
    for path in (images, labels, holdout):
        path.mkdir(parents=True)
    for case_id, case in cases.items():
        image = images / f"{case_id}_0000.nii.gz"
        as_gzip(Path(case["image"]), image)
        as_gzip(Path(case["label"]), labels / f"{case_id}.nii.gz")
        if case_id in folds[0]["val"]:
            shutil.copyfile(image, holdout / image.name)
    write_json(
        raw / "dataset.json",
        {
            "channel_names": {"0": "cineMRI"},
            "labels": LABELS,
            "numTraining": len(cases),
            "file_ending": ".nii.gz",
            "overwrite_image_reader_writer": "SimpleITKIO",
        },
    )
    write_json(cache / DATASET / "splits_final.json", folds)
    plugins = args.work / "trainers"
    plugins.mkdir()
    epoch_probe = getattr(args, "epoch_probe", None)
    probe_import = (
        "from benchmarks.trainer_benchmark.nnunet.nnunet_acdc_epoch_probe import UpstreamEpochProbe\n"
        if epoch_probe is not None
        else ""
    )
    bases = "UpstreamEpochProbe, nnUNetTrainer" if epoch_probe is not None else "nnUNetTrainer"
    (plugins / "acdc_smoke.py").write_text(
        "from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n"
        f"{probe_import}class ACDCSmokeTrainer({bases}):\n"
        "    def __init__(self, plans, configuration, fold, dataset_json, device):\n"
        "        super().__init__(plans, configuration, fold, dataset_json, device)\n"
        f"        self.num_epochs = {getattr(args, 'epochs', 1)}\n"
        f"        self.num_iterations_per_epoch = {args.steps}\n"
        f"        self.num_val_iterations_per_epoch = {args.val_steps}\n"
        "    def perform_actual_validation(self, save_probabilities=False):\n"
        "        pass  # The caller runs the stock predictor separately without TTA.\n",
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        nnUNet_raw=str(raw.parent),
        nnUNet_preprocessed=str(cache),
        nnUNet_results=str(args.work / "models"),
        nnUNet_extTrainer=str(plugins),
        nnUNet_n_proc_DA="2",
        nnUNet_compile="true" if getattr(args, "compile_model", args.device == "cuda") else "false",
    )
    if epoch_probe is not None:
        env["MEDICAI_ACDC_EPOCH_PROBE"] = str(epoch_probe.resolve())
    report["analysis_s"] = run_command(
        "nnUNetv2_extract_fingerprint",
        "-d",
        DATASET_ID,
        "-np",
        "1",
        "--verify_dataset_integrity",
        env=env,
    )
    report["plan_s"] = run_command("nnUNetv2_plan_experiment", "-d", DATASET_ID, env=env)
    plan = json.loads((cache / DATASET / "nnUNetPlans.json").read_text())
    fingerprint = json.loads((cache / DATASET / "dataset_fingerprint.json").read_text())
    report["fingerprint"] = fingerprint_snapshot("upstream", cases, fingerprint)
    if args.fingerprint_only:
        report["plan"] = plan
        return None

    def run(config, *, training_only=False, fit_monitor=None):
        network = plan["configurations"][config]
        architecture = network["architecture"]["arch_kwargs"]
        prediction = args.work / "predictions" / config
        result = {
            "plan": {
                **{key: network[key] for key in ("patch_size", "batch_size", "spacing")},
                **{
                    key: architecture[key]
                    for key in ("kernel_sizes", "strides", "features_per_stage")
                },
            },
            "preprocess_s": run_command(
                "nnUNetv2_preprocess", "-d", DATASET_ID, "-c", config, "-np", "1", env=env
            ),
        }
        with fit_monitor if fit_monitor is not None else nullcontext():
            result["fit_s"] = run_command(
                "nnUNetv2_train",
                DATASET,
                config,
                "0",
                "-tr",
                TRAINER,
                "-device",
                args.device,
                env=env,
            )
        if training_only:
            return result
        result["predict_s"] = run_command(
            "nnUNetv2_predict",
            "-i",
            str(holdout),
            "-o",
            str(prediction),
            "-d",
            DATASET,
            "-c",
            config,
            "-tr",
            TRAINER,
            "-f",
            "0",
            "-device",
            args.device,
            "--disable_tta",
            "-npp",
            "1",
            "-nps",
            "1",
            env=env,
        )
        result["scores"] = score_exports(prediction, cases, folds[0]["val"])
        return result

    return run


def prepare_medicai(args, cases, folds, report):
    import keras

    from medicai.trainers.nnunet import (
        CaseRecord,
        CrossValidationConfig,
        DatasetManifest,
        TaskSpec,
        nnUNetPipeline,
    )
    from medicai.trainers.nnunet import pipeline as pipeline_module

    keras.utils.set_random_seed(SEED)
    keras.mixed_precision.set_global_policy("mixed_float16" if args.device == "cuda" else "float32")
    pipeline = nnUNetPipeline(input_path=args.work)
    DatasetManifest(
        name="ACDCSmoke",
        task=TaskSpec("multi_class", ["cineMRI"], LABELS),
        cases=[CaseRecord(id=k, image=c["image"], label=c["label"]) for k, c in cases.items()],
    ).to_json(pipeline.manifest_file)
    start = perf_counter()
    analysis = pipeline.analyze()
    analysis.raise_if_errors()
    report["analysis_s"] = perf_counter() - start
    start = perf_counter()
    plan = pipeline.plan()
    report["plan_s"] = perf_counter() - start
    report["fingerprint"] = fingerprint_snapshot("medicai", cases, analysis.fingerprint.to_dict())
    if args.fingerprint_only:
        report["plan"] = json.loads(pipeline.plan_path.read_text(encoding="utf-8"))
        return None
    cv = CrossValidationConfig(splits=folds, groups={key: c["patient"] for key, c in cases.items()})

    def run(config):
        pipeline.set_configuration(config)
        network = plan.get_configuration(config)
        start = perf_counter()
        pipeline.preprocess(configurations=config, num_workers=1)
        preprocess_s = perf_counter() - start
        pipeline.compile(jit_compile=args.device == "cuda")
        start = perf_counter()
        with patch.multiple(
            pipeline_module,
            _DEFAULT_STEPS_PER_EPOCH=args.steps,
            _DEFAULT_VALIDATION_STEPS=args.val_steps,
            _DEFAULT_NUM_THREADS=1,
        ):
            history = pipeline.fit(epochs=1, fold=0, cross_validation=cv, verbose=2)
        fit_s = perf_counter() - start
        if not np.isfinite(history["loss"][-1]):
            raise RuntimeError(f"{config} failed to produce a finite final loss.")
        prediction = args.work / "predictions" / config
        start = perf_counter()
        pipeline.evaluate(fold=0, output_path=prediction, tta=[])
        return {
            "plan": {
                "patch_size": network.patch_size,
                "batch_size": network.batch_size,
                "spacing": network.target_spacing,
                "kernel_sizes": network.conv_kernel_sizes,
                "strides": [[1] * network.spatial_dims, *network.pool_op_kernel_sizes],
                "features_per_stage": [
                    min(network.max_filters, network.base_filters * 2**level)
                    for level in range(network.n_pooling + 1)
                ],
            },
            "preprocess_s": preprocess_s,
            "fit_s": fit_s,
            "predict_and_evaluate_s": perf_counter() - start,
            "scores": score_exports(prediction, cases, folds[0]["val"]),
        }

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("prepare", "medicai", "upstream"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-root", type=Path)
    source.add_argument("--fixture", type=Path)
    parser.add_argument("--verify-simpleitk", action="store_true")
    parser.add_argument("--fingerprint-only", action="store_true", help="Stop after planning.")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--val-steps", type=int, default=8)
    parser.add_argument("--patients-per-group", type=int, default=3)
    parser.add_argument("--configurations", nargs="+", choices=CONFIGS, default=CONFIGS)
    args = parser.parse_args()
    if args.steps < 1 or args.val_steps < 1:
        parser.error("Training and validation budgets must be positive.")
    if args.engine == "prepare" and args.dataset_root is None:
        parser.error("prepare requires --dataset-root.")
    args.work.mkdir(parents=True, exist_ok=True)
    if args.fixture is None:
        cases, folds = cohort(args.dataset_root, args.patients_per_group)
        cases = stage_cases(cases, args.work / "volumes")
    else:
        fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
        cases, folds = fixture["cases"], fixture["folds"]
        for case in cases.values():
            for key in ("image", "label"):
                if checksum(Path(case[key])) != case[f"{key}_sha256"]:
                    raise ValueError(f"Staged ACDC file changed: {case[key]}.")
    if args.verify_simpleitk:
        verify_simpleitk_geometry(cases)
    if args.engine == "prepare":
        write_json(
            args.output,
            {"cases": cases, "folds": folds, "verified_with_simpleitk": args.verify_simpleitk},
        )
        repaired = sum(len(case["reconciled"]) for case in cases.values())
        print(f"Staged {len(cases)} image/label pairs ({repaired} headers reconciled).", flush=True)
        return
    cases = dict(sorted(cases.items()))
    # Compare this digest before comparing metrics across runs or devices.
    protocol = {
        key: {k: v for k, v in c.items() if k not in {"image", "label"}} for key, c in cases.items()
    }
    protocol.update({"splits": folds, "steps": args.steps, "val_steps": args.val_steps, "tta": []})
    report = {
        "engine": args.engine,
        "device": args.device,
        "fingerprint_only": args.fingerprint_only,
        "protocol": protocol,
        "runtime_version": version("keras" if args.engine == "medicai" else "nnunetv2"),
        "protocol_sha256": sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
        "configurations": {},
    }
    write_json(args.output, report)
    setup = prepare_upstream if args.engine == "upstream" else prepare_medicai
    run = setup(args, cases, folds, report)
    write_json(args.output, report)
    if args.fingerprint_only:
        return
    for config in args.configurations:
        try:
            report["configurations"][config] = run(config)
        except Exception as exc:
            report["configurations"][config] = {"error": str(exc)}
            print(f"{config}: {exc}", flush=True)
        write_json(args.output, report)
    if any("error" in config for config in report["configurations"].values()):
        raise RuntimeError("One or more configurations failed; see the saved report.")


if __name__ == "__main__":
    main()
