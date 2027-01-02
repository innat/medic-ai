"""Out-of-fold selection and learned cleanup for source-space arrays."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline
from medicai.trainers.nnunet.inference.evaluation import score_volume
from medicai.trainers.nnunet.utils.config import NetworkConfig, nnUNetPlan


def _array_reports(tmp_path, rank, file_format="npy"):
    axis_order = (1, 0) if rank == 2 else (2, 0, 1)
    layout = "WH" if rank == 2 else "WDH"
    geometry = {"spatial_layout": layout, "spacing": list(range(1, rank + 1))}
    shape = (6, 7) if rank == 2 else (6, 7, 8)
    target = np.zeros(shape, dtype=np.int16)
    target[(slice(1, 3),) * rank] = 1
    false_positive = (4,) * rank
    task = TaskSpec(["MR"], {"background": 0, "object": 1})
    cases = []
    for case_id in ("a", "b"):
        image, label = (tmp_path / f"{case_id}_{key}.{file_format}" for key in ("image", "label"))
        data = target.transpose(axis_order).astype(np.float32)
        if file_format == "tiff":
            tifffile = pytest.importorskip("tifffile")
            tifffile.imwrite(image, data, photometric="minisblack")
            tifffile.imwrite(label, target, photometric="minisblack")
        else:
            np.save(image, data)
            np.save(label, target)
        cases.append(
            CaseRecord(
                case_id,
                image,
                label,
                {"image": layout, "label": "HW" if rank == 2 else "DHW"},
                geometry["spacing"],
            )
        )

    pipeline = nnUNetPipeline(tmp_path)
    manifest = DatasetManifest(task=task, cases=cases, name="ArraySelection")
    manifest.to_json(pipeline.manifest_file)
    plan = nnUNetPlan(
        dataset_name=manifest.name,
        plan_2d=NetworkConfig(spatial_dims=2, patch_size=[4, 4]),
        plan_3d_fullres=NetworkConfig(spatial_dims=3, patch_size=[4, 4, 4]) if rank == 3 else None,
    )
    plan.to_json(pipeline.plan_path)
    root = pipeline.output_path / manifest.name / plan.network_type
    for configuration in plan.configurations:
        for fold, case in enumerate(cases):
            folder = root / configuration / f"fold_{fold}" / "validation"
            folder.mkdir(parents=True)
            probabilities = target.astype(np.float32) * 0.75
            if rank == 3:
                # Different halves of the foreground are missed by each configuration.
                probabilities[1 if configuration == "2d" else 2, 1:3, 1:3] = 0.4
            probabilities[false_positive] = 0.9
            scores = probabilities.transpose(axis_order)[..., None]
            prediction = (scores[..., 0] > 0.5).astype(np.int32)
            np.save(folder / f"{case.id}.npy", prediction)
            np.savez(
                folder / f"{case.id}.npz",
                probabilities=np.concatenate((1 - scores, scores), axis=-1),
                channel_names=["background", "object"],
                **geometry,
            )
            report = {
                "dataset": manifest.name,
                "configuration": configuration,
                "task": task.to_dict(),
                "fold": fold,
                "checkpoint": str(folder.parent / "final_model.weights.h5"),
                "tta": [],
                "metric_per_case": [
                    {
                        "case_id": case.id,
                        "reference_sha256": hashlib.sha256(
                            Path(case.label).read_bytes()
                        ).hexdigest(),
                        "prediction_file": str(folder / f"{case.id}.npy"),
                        "probabilities_file": str(folder / f"{case.id}.npz"),
                        "array_geometry": geometry,
                        "metrics": score_volume(target.transpose(axis_order), prediction, task),
                    }
                ],
            }
            (folder / "summary.json").write_text(json.dumps(report), encoding="utf-8")
    return pipeline, root, target.transpose(axis_order)


@pytest.mark.parametrize(
    ("rank", "file_format"),
    [(2, "npy"), (3, "npy"), (3, "tiff")],
    ids=["native-2d", "3d-ensemble-npy", "3d-ensemble-tiff"],
)
def test_array_selection_fits_and_replays_cleanup(tmp_path, rank, file_format):
    pipeline, root, target = _array_reports(tmp_path, rank, file_format)
    selected = pipeline.select_best_configuration(ensembles=True)
    if rank == 2:
        assert selected["selected_candidate"] == "2d"
        prediction = root / "2d" / "fold_0" / "validation" / "a.npy"
    else:
        assert selected["selected_candidate"] == "2d+3d_fullres"
        ensemble = selected["ensembles"][selected["selected_candidate"]]
        summary = json.loads(Path(ensemble["summary"]).read_text(encoding="utf-8"))
        prediction = summary["metric_per_case"][0]["prediction_file"]
        assert summary["metric_per_case"][0]["array_geometry"]["spatial_layout"] == "WDH"

    recipe = pipeline.fit_postprocessing()
    assert recipe["rules"] == [{"target": None, "labels": [1]}]
    assert recipe["before"]["foreground_mean"]["Dice"] == pytest.approx(
        2 * 2**rank / (2 * 2**rank + 1)
    )
    assert recipe["after"]["foreground_mean"]["Dice"] == 1.0
    np.testing.assert_array_equal(np.load(root / "postprocessing/predictions/a.npy"), target)
    cleaned = pipeline.apply_postprocessing(prediction, tmp_path / "cleaned.npy")
    np.testing.assert_array_equal(np.load(cleaned), target)
    assert np.count_nonzero(np.load(prediction)) == 2**rank + 1


@pytest.mark.parametrize("mismatch", ["layout", "spacing", "affine"])
def test_array_ensemble_rejects_incompatible_archive_geometry(tmp_path, mismatch):
    pipeline, root, target = _array_reports(tmp_path, 3)
    folder = root / "3d_fullres" / "fold_0" / "validation"
    geometry = {
        "layout": {"spatial_layout": "DHW", "spacing": (1, 2, 3)},
        "spacing": {"spatial_layout": "WDH", "spacing": (1, 2, 4)},
        "affine": {"affine": np.eye(4)},
    }[mismatch]
    np.savez(
        folder / "a.npz",
        probabilities=np.stack((1 - target, target), axis=-1),
        channel_names=["background", "object"],
        **geometry,
    )

    with pytest.raises(ValueError, match="geometry"):
        pipeline.select_best_configuration(ensembles=True)
