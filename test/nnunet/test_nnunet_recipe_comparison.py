import json
import subprocess
import sys

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.nnunet_recipe_comparison import compare_recipes


@pytest.fixture
def matched_recipes(tmp_path):
    control = {
        "network_config": {"patch_size": [4, 4, 4], "target_spacing": [1.25] * 3, "batch_size": 2},
        "compile_config": {"jit_compile": True},
        "train_cases": ["case_a"],
        "validation_cases": ["case_b"],
        "initial_weights_sha256": "matched-initial-weights",
        "training_batches": 4,
        "validation_batches": 2,
        "optimizer_updates": 4,
        "mask_modalities": {"T1": True},
        "precision": "mixed_float16",
        "pipeline_recipe": True,
    }
    roots = (tmp_path / "linear", tmp_path / "cubic")
    reports = (tmp_path / "linear.json", tmp_path / "cubic.json")
    for i, (root, report) in enumerate(zip(roots, reports, strict=True)):
        cache = root / "preprocessed" / "3d_fullres"
        cache.mkdir(parents=True)
        for case in ("case_a", "case_b"):
            np.savez(cache / f"{case}.npz", **_arrays(i))
        report.write_text(
            json.dumps(
                {
                    **control,
                    "recipe": "intensity" if i else "spatial",
                    "image_resampling": "cubic_spline" if i else "linear",
                    "augmentation": {"stages": [{"transform": "gamma"}]} if i else None,
                }
            ),
            encoding="utf-8",
        )
    return (*roots, *reports)


def _arrays(offset):
    labels = np.zeros((4, 4, 4), dtype=np.int16)
    labels[1:3, 1:3, 1:3] = 1
    return {
        "image": np.arange(64, dtype=np.float32).reshape(4, 4, 4, 1) + offset,
        "label": labels,
        "normalization_mask": labels > 0,
    }


def test_recipe_comparison_checks_every_case_in_a_fresh_process(matched_recipes, tmp_path):
    output = tmp_path / "comparison.json"
    baseline, candidate, baseline_report, candidate_report = map(str, matched_recipes)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.trainer_benchmark.nnunet.nnunet_recipe_comparison",
            "--baseline-work",
            baseline,
            "--candidate-work",
            candidate,
            "--baseline-report",
            baseline_report,
            "--candidate-report",
            candidate_report,
            "--output",
            str(output),
        ],
        check=True,
    )
    comparison = json.loads(output.read_text(encoding="utf-8"))
    assert comparison["matched_cases"] == ["case_a", "case_b"]
    assert comparison["identical_cached_labels_and_masks"] is True
    assert comparison["arms"]["candidate"]["image_resampling"] == "cubic_spline"


def test_recipe_comparison_rejects_different_compile_controls(matched_recipes):
    report = matched_recipes[-1]
    data = json.loads(report.read_text(encoding="utf-8"))
    data["compile_config"] = {"jit_compile": False}
    report.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="compile_config"):
        compare_recipes(*matched_recipes)


@pytest.mark.parametrize("field", ["label", "normalization_mask", "image"])
def test_recipe_comparison_rejects_changed_targets_or_unchanged_images(matched_recipes, field):
    cache = matched_recipes[1] / "preprocessed" / "3d_fullres"
    arrays = _arrays(1)
    if field == "image":
        arrays[field] = _arrays(0)[field]
    else:
        arrays[field][0, 0, 0] = 1
    np.savez(cache / "case_b.npz", **arrays)
    with pytest.raises(ValueError, match=f"case_b.*{field}"):
        compare_recipes(*matched_recipes)
