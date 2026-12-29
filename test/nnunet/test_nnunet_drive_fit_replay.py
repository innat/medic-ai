import json
from argparse import Namespace

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet import nnunet_drive_fit_replay as benchmark
from medicai.trainers.nnunet import CaseRecord, DatasetManifest, TaskSpec, nnUNetPipeline


def test_replay_accepts_cached_case_order_but_rejects_different_membership(tmp_path):
    args = Namespace(epochs=3, steps=8, validation_steps=2)
    fold = {"train": ["drive_21", "drive_22"], "val": ["drive_34", "drive_29"]}
    cache = {"case": "hash"}
    (tmp_path / "manifest.json").write_text(
        json.dumps({**vars(args), "cache_sha256": cache, "fold": fold, "batches": {}}),
        encoding="utf-8",
    )

    def make_builder(validation):
        def build():
            return [], [{"train": fold["train"], "val": validation}], None, None

        return benchmark.replay_builder(build, tmp_path, args, cache)[0]

    make_builder(sorted(fold["val"]))()
    with pytest.raises(ValueError, match="splits differ"):
        make_builder(["drive_29", "drive_37"])()


@pytest.mark.integration
@pytest.mark.skipif(keras.config.backend() != "jax", reason="The DRIVE fit probe is JAX-only.")
def test_frozen_fit_replays_the_live_grain_epoch_sequence(tmp_path, monkeypatch):
    pytest.importorskip("grain")
    root = tmp_path / "run"
    setup = nnUNetPipeline(root)
    cases = []
    rng = np.random.default_rng(17)
    for index in range(4):
        label = np.zeros((24, 28), dtype=np.uint8)
        label[6:15, 4 + index : 13 + index] = 1
        image = rng.normal(size=(24, 28)).astype(np.float32) + label
        path = tmp_path / f"image_{index}.npy"
        mask = tmp_path / f"mask_{index}.npy"
        np.save(path, image)
        np.save(mask, label)
        cases.append(CaseRecord(f"case_{index}", path, mask))
    manifest = DatasetManifest(
        TaskSpec("binary", ["MRI"], {"background": 0, "object": 1}),
        cases,
        spatial_dims=2,
        input_layout="HW",
    )
    manifest.to_json(setup.manifest_file)
    plan = setup.plan()
    plan.plan_2d.base_filters = 4
    plan.plan_2d.max_filters = 8
    plan.plan_2d.batch_size = 2
    plan.to_json(setup.plan_path)
    setup.preprocess(num_workers=1)
    fixture = {"split": {"n_folds": 2}, "cache_sha256": {"smoke": "fixture"}}

    def open_smoke(_work, _batch):
        pipeline = nnUNetPipeline(root)
        pipeline.set_configuration("2d")
        return pipeline, fixture

    monkeypatch.setattr(benchmark, "open_drive", open_smoke)
    read_options = []
    build_dataset = benchmark.pipeline_module.build_pygrain_dataset

    def record_read_options(*args, **kwargs):
        read_options.append((kwargs["num_threads"], kwargs.get("prefetch_buffer_size")))
        return build_dataset(*args, **kwargs)

    monkeypatch.setattr(benchmark.pipeline_module, "build_pygrain_dataset", record_read_options)
    reports = {}
    for arm in ("freeze", "live", "frozen_sync", "serial"):
        output = tmp_path / f"{arm}.json"
        benchmark.run(
            Namespace(
                stage="live" if arm == "serial" else arm,
                work=root,
                output=output,
                device="cpu",
                batch=2,
                steps=2,
                epochs=2,
                validation_steps=1,
                no_model_jit=False,
                serial_reader=arm == "serial",
            )
        )
        reports[arm] = json.loads(output.read_text(encoding="utf-8"))

    frozen = reports["freeze"]["protocol"]["batches"]
    assert len(frozen["train"]) == 4
    assert len({row["sha256"] for row in frozen["train"]}) == 4
    assert (benchmark.THREADS, None) in read_options
    assert (1, 1) in read_options
    for arm in ("live", "frozen_sync", "serial"):
        assert [row["optimizer_updates"] for row in reports[arm]["epochs"]] == [2, 2]
        for metric in ("loss", "val_loss"):
            np.testing.assert_allclose(
                [row[metric] for row in reports[arm]["epochs"]],
                [row[metric] for row in reports["live"]["epochs"]],
                atol=1e-6,
            )
