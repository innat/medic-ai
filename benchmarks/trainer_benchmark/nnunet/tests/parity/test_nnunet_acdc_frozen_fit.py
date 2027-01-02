from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_frozen_fit import (
    ReplayEngine,
    balanced_samples,
    freeze_batches,
    read_batches,
    replay_epochs,
    run,
    snapshot_scores,
    store_replay_batches,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import checksum, write_json


@pytest.mark.unit
def test_frozen_batches_require_each_class_and_distinct_inputs(tmp_path):
    image = np.zeros((2, 4, 8, 6, 1), dtype=np.float32)
    labels = np.broadcast_to(np.arange(4, dtype=np.int32)[None, :, None, None, None], image.shape)
    missing = {"final": np.minimum(labels, 2)}
    targets = {"final": labels, "aux_0": labels[:, ::2, ::2, ::2, :]}
    valid_batches = [(image + 1, targets), (image + 2, targets)]
    stream = iter([(image, missing), valid_batches[0], *valid_batches])
    directory = tmp_path / "batches"
    records = freeze_batches(stream, directory, count=2)
    recovered = read_batches(directory, records)
    for record, (actual_image, actual_targets), (expected_image, expected_targets) in zip(
        records, recovered, valid_batches, strict=True
    ):
        assert record["target_voxels"] == {"RV": 96, "MYO": 96, "LV": 96}
        np.testing.assert_array_equal(actual_image, expected_image)
        assert list(actual_targets) == ["final", "aux_0"]
        for name, expected in expected_targets.items():
            np.testing.assert_array_equal(actual_targets[name], expected)
    (directory / records[0]["file"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen batch bytes changed"):
        read_batches(directory, records)


@pytest.mark.unit
def test_snapshot_scores_pool_foreground_counts():
    targets = [np.array([0, 1, 1, 2]), np.array([1, 2, 3, 3])]
    predicted = [np.array([0, 0, 1, 2]), np.array([1, 2, 2, 3])]
    result = snapshot_scores([np.eye(4)[value] for value in predicted], targets)
    assert result == {
        "RV": {"target_voxels": 3, "predicted_voxels": 2, "dice": 0.8},
        "MYO": {"target_voxels": 2, "predicted_voxels": 3, "dice": 0.8},
        "LV": {"target_voxels": 2, "predicted_voxels": 1, "dice": 2 / 3},
    }


@pytest.mark.unit
def test_balanced_capture_covers_each_training_frame_without_foreground_filtering(tmp_path):
    frames = [Path("train_a.npz"), Path("train_b.npz")]
    batch = np.zeros((2, 4, 4, 4, 1), dtype=np.float32)

    def create_dataset(files, *, augment):
        assert not augment
        for _ in files:
            yield batch, {"final": batch.astype(np.int32)}

    with pytest.raises(ValueError, match="one batch per training frame"):
        balanced_samples(frames, create_dataset, 1)
    directory = tmp_path / "batches"
    records = store_replay_batches(balanced_samples(frames, create_dataset, 4), directory)
    assert [record["source_cases"] for record in records] == [["train_a"], ["train_b"], [], []]
    assert all(row["bytes"] > 0 for row in records)
    assert all(
        np.count_nonzero(targets["final"]) == 0 for _, targets in read_batches(directory, records)
    )


@pytest.mark.unit
@pytest.mark.parametrize("crossover", (False, True), ids=("repeat-bank", "successive-batches"))
def test_epoch_replay_shares_order_rate_and_reports_held_out_scores(tmp_path, crossover):
    def make_batch(value):
        values = np.full((2, 2, 2, 2, 1), value, dtype=np.int32)
        return values.astype(np.float32), {"final": values}

    directory = tmp_path / "batches"
    values = [0, 1, 2, 3, 2, 1, 2, 0, 3] if crossover else [0, 1, 2]
    records = store_replay_batches([([str(i)], make_batch(i)) for i in values], directory)
    validation_directory = tmp_path / "validation"
    validation = store_replay_batches([(["val"], make_batch(3))], validation_directory)
    frozen = {
        "batches": records,
        "validation_batches": validation,
        "training_frames": ["0", "1", "2"],
        "training_patients": ["a", "b", "c"],
        "validation_frames": ["val"],
    }

    def run_replay(name):
        trained, rates = [], []

        def train(batch):
            trained.append(int(batch[0].flat[0]))
            return 0.5

        engine = ReplayEngine(
            train,
            lambda images: np.eye(4)[images[..., 0].astype(np.int32)],
            lambda: len(trained),
            rates.append,
            lambda: {"cases": {"val": 1.0}},
        )
        report = {}
        args = Namespace(seed=1234, epochs=3, output=tmp_path / f"{name}.json")
        order = [[0, 1, 2], [3, 4, 5], [6, 7, 8]] if crossover else None
        replay_epochs(
            args,
            engine,
            directory,
            frozen,
            report,
            epoch_orders=order,
            validation_directory=validation_directory,
        )
        assert report["epochs"][-1]["updates"] == 9
        assert report["epochs"][-1]["validation_patches"]["LV"]["dice"] == 1.0
        assert report["held_out_scores"] == {"cases": {"val": 1.0}}
        assert rates == pytest.approx([0.01 * (1 - epoch / 3) ** 0.9 for epoch in range(3)])
        if crossover:
            assert trained == values
        else:
            assert all(sorted(trained[i : i + 3]) == values for i in (0, 3, 6))
        assert [values[i] for row in report["epochs"] for i in row["batch_order"]] == trained
        return trained, rates

    assert run_replay("medicai") == run_replay("upstream")


@pytest.mark.integration
def test_medicai_epoch_replay_exports_held_out_nifti(tmp_path):
    import keras
    import nibabel as nib

    from medicai.trainers.nnunet import nnUNetPipeline
    from medicai.trainers.nnunet.utils.config import nnUNetPlan

    if keras.config.backend() != "jax":
        pytest.skip("The native MedicAI replay uses JAX.")
    pytest.importorskip("grain")
    affine = np.diag([1.0, 1.0, 3.0, 1.0])
    cases = {}
    rng = np.random.default_rng(71)
    for index, name in enumerate(("train", "val")):
        label = np.zeros((16, 16, 12), dtype=np.uint8)
        for value in range(1, 4):
            label[3 * value : 3 * value + 2, 4:12, 3 + index : 9] = value
        image = rng.normal(size=label.shape).astype(np.float32) + label
        image_path = tmp_path / f"{name}_image.nii.gz"
        label_path = tmp_path / f"{name}_label.nii.gz"
        nib.save(nib.Nifti1Image(image, affine), image_path)
        nib.save(nib.Nifti1Image(label, affine), label_path)
        cases[name] = {
            "image": str(image_path),
            "image_sha256": checksum(image_path),
            "label": str(label_path),
            "label_sha256": checksum(label_path),
            "patient": name,
            "phase": "ED",
            "group": "probe",
        }
    fixture = tmp_path / "fixture.json"
    write_json(
        fixture,
        {
            "cases": cases,
            "folds": [{"train": ["train"], "val": ["val"]}, {"train": ["val"], "val": ["train"]}],
        },
    )
    args = Namespace(
        arm="freeze",
        fixture=fixture,
        work=tmp_path / "work",
        output=tmp_path / "freeze.json",
        device="cpu",
        seed=71,
        epochs=2,
        steps=2,
        batches=2,
        validation_batches=1,
    )
    run(args)
    pipeline = nnUNetPipeline(args.work / "medicai")
    plan = nnUNetPlan.from_json(pipeline.plan_path)
    network = plan.get_configuration("3d_fullres")
    network.base_filters, network.max_filters = 4, 8
    plan.to_json(pipeline.plan_path)
    args.arm, args.output = "medicai", tmp_path / "medicai.json"
    run(args)
    assert (args.work / "medicai_exports" / "val.nii.gz").is_file()
