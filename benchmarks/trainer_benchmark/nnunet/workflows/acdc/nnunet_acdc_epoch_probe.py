"""Score shared ACDC validation patches as both native training streams advance."""

import argparse
import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_frozen_fit import (
    balanced_samples,
    medicai_streams,
    read_batches,
    weight_digest,
)
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_full_network_replay import (
    parameter_map,
    reference_array,
)
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_long_fold import read_fixture
from benchmarks.trainer_benchmark.nnunet.workflows.acdc.nnunet_acdc_stream_crossover import (
    archive_batch,
    batch_contract,
)
from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_paired_acdc import (
    LABELS,
    SEED,
    checksum,
    write_json,
)

PROBE_ENV = "MEDICAI_ACDC_EPOCH_PROBE"


def score_fixed_patches(predict: Callable, batches: Iterable[tuple[np.ndarray, dict]]) -> dict:
    """Pool hard counts on the fixed patch grid, including the RV confusion row."""
    channels = len(LABELS)
    confusion = np.zeros((channels, channels), dtype=np.int64)
    for images, targets in batches:
        labels = targets["final"][..., 0]
        scores = np.asarray(predict(images))
        if scores.shape != (*labels.shape, channels) or not np.isfinite(scores).all():
            raise ValueError("Expected finite four-class scores on the frozen target grid.")
        if labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() >= channels:
            raise ValueError("Expected sparse ACDC labels 0 through 3.")
        indices = labels.ravel().astype(np.int64) * channels + scores.argmax(axis=-1).ravel()
        confusion += np.bincount(indices, minlength=channels**2).reshape(confusion.shape)
    if not confusion.sum():
        raise ValueError("The fixed validation stream is empty.")

    classes = {}
    for name, index in LABELS.items():
        if index == 0:
            continue
        overlap = int(confusion[index, index])
        target = int(confusion[index].sum())
        predicted = int(confusion[:, index].sum())
        classes[name] = {
            "target_voxels": target,
            "predicted_voxels": predicted,
            "overlap_voxels": overlap,
            "dice": 2 * overlap / (target + predicted) if target + predicted else None,
            "recall": overlap / target if target else None,
        }
    return {"classes": classes, "confusion_true_by_predicted": confusion.tolist()}


def prepare(fixture: Path, work: Path) -> dict:
    """Freeze one unaugmented patch batch per held-out frame; never read train frames."""
    cases, folds = read_fixture(fixture)
    args = argparse.Namespace(work=work, epochs=1, steps=1)
    held_out = set(folds[0]["val"])
    network, files, splits, create, _ = medicai_streams(
        args,
        cases,
        folds,
        validation_batches=len(held_out),
        num_threads=1,
        dataset_name="ACDCLongFold",
    )
    paths = [file for file in files if file.stem in held_out]
    if {file.stem for file in paths} != held_out or set(splits[0]["val"]) != held_out:
        raise ValueError("The probe must cover the exact held-out split.")
    directory = work / "validation"
    directory.mkdir(parents=True, exist_ok=True)
    contract = None
    records = []
    for index, (keys, batch) in enumerate(balanced_samples(paths, create, len(paths))):
        contract = contract or batch_contract(batch)
        records.append(archive_batch(directory / f"batch_{index}.npz", keys, batch, contract))
    report = {
        "fixture_sha256": checksum(fixture),
        "fold": folds[0],
        "network": network,
        "tensor_contract": contract,
        "batches": records,
    }
    write_json(work / "probe.json", report)
    return report


def load_probe(work: Path, plan: dict) -> tuple[dict, list]:
    """Verify both engines use the same planned grid and saved validation bytes."""
    manifest = json.loads((work / "probe.json").read_text(encoding="utf-8"))
    for key, value in manifest["network"].items():
        if not np.allclose(plan[key], value, atol=1e-6, rtol=1e-6):
            raise ValueError(f"The native {key} differs from the fixed validation probe.")
    batches = read_batches(work / "validation", manifest["batches"])
    return manifest, batches


def capture_medicai_initial(model, work: Path, expected_state: dict) -> dict:
    """Archive a freshly compiled model only if it matches the historical start."""
    from keras import ops

    from benchmarks.trainer_benchmark.nnunet.workflows.nnunet_nifti_resume import _training_state

    actual = _training_state(model)
    mismatches = [name for name in actual if actual[name] != expected_state.get(name)]
    if actual["updates"] or mismatches:
        raise ValueError(
            f"Could not reproduce the v4 initial state: {mismatches or ['updates']} differ."
        )
    params = parameter_map(model, reference=False)
    arrays = {name: ops.convert_to_numpy(var) for name, (var, _) in params.items()}
    np.savez(work / "shared_initial.npz", **arrays)
    receipt = {
        "initial_digest": weight_digest(arrays[name] for name in sorted(arrays)),
        "initialization": "medicai_v4",
        "matched_recorded_state": True,
    }
    write_json(work / "medicai_initial.json", receipt)
    return receipt


def restore_reference_initial(params: dict, work: Path) -> str:
    """Load the verified Keras initialization into upstream's channel-first kernels."""
    import torch

    receipt = json.loads((work / "medicai_initial.json").read_text(encoding="utf-8"))
    with np.load(work / "shared_initial.npz", allow_pickle=False) as arrays, torch.no_grad():
        if set(params) != set(arrays.files):
            raise ValueError("The upstream and MedicAI parameter maps differ.")
        for name, (var, axes) in params.items():
            array = arrays[name]
            if axes is not None:
                array = array.transpose(np.argsort(axes))
            if array.shape != tuple(var.shape):
                raise ValueError(f"Unexpected upstream weight shape for {name}.")
            var.copy_(torch.as_tensor(np.ascontiguousarray(array), device=var.device))
    digest = weight_digest(reference_array(*params[name]) for name in sorted(params))
    if digest != receipt["initial_digest"] or not receipt["matched_recorded_state"]:
        raise ValueError("The upstream layout did not reproduce the verified v4 weights.")
    return digest


def restore_initial_weights(model, work: Path) -> str:
    """Load shared weights into Keras and verify the digest observed by upstream."""
    from keras import ops

    params = parameter_map(model, reference=False)
    metadata = json.loads((work / "upstream_epochs.json").read_text(encoding="utf-8"))
    with np.load(work / "shared_initial.npz", allow_pickle=False) as array:
        if set(params) != set(array.files):
            raise ValueError("The two parameter maps differ.")
        for name, (variable, _) in params.items():
            variable.assign(array[name])
    digest = weight_digest(ops.convert_to_numpy(params[name][0]) for name in sorted(params))
    if digest != metadata["initial_digest"]:
        raise ValueError("The mapped starting weights are not bit-identical.")
    return digest


class UpstreamEpochProbe:
    """Observe the stock trainer without replacing its native datasets or update step."""

    def initialize(self):
        """Capture the upstream initialization before any optimizer updates."""
        if self.was_initialized:
            return super().initialize()
        import torch

        torch.manual_seed(SEED)
        super().initialize()
        if self.dataset_json["labels"] != LABELS:
            raise ValueError("Expected the four-class ACDC task without regions or ignore IDs.")
        self.epoch_probe_path = Path(os.environ[PROBE_ENV])
        config = self.configuration_manager
        manifest, self.epoch_probe_batches = load_probe(
            self.epoch_probe_path,
            {
                "patch_size": config.patch_size,
                "batch_size": self.batch_size,
                "spacing": config.spacing,
            },
        )
        if self.fold != 0 or tuple(map(set, self.do_split())) != (
            set(manifest["fold"]["train"]),
            set(manifest["fold"]["val"]),
        ):
            raise ValueError("The upstream training split differs from the fixed probe.")
        # The underlying module owns the same parameters when torch.compile is enabled.
        original = getattr(self.network, "_orig_mod", self.network)
        params = parameter_map(original, reference=True)
        if (self.epoch_probe_path / "medicai_initial.json").is_file():
            digest = restore_reference_initial(params, self.epoch_probe_path)
            initialization = "medicai_v4"
        else:
            arrays = {name: reference_array(var, axes) for name, (var, axes) in params.items()}
            np.savez(self.epoch_probe_path / "shared_initial.npz", **arrays)
            digest = weight_digest(arrays[name] for name in sorted(arrays))
            initialization = "upstream"
        self.epoch_probe_report = {
            "initial_digest": digest,
            "initialization": initialization,
            "fixture_sha256": manifest["fixture_sha256"],
            "validation_batch_hashes": [row["sha256"] for row in manifest["batches"]],
            "epochs": [],
        }
        self.epoch_probe_updates = 0
        self.optimizer.register_step_post_hook(self.count_epoch_probe_update)
        write_json(self.epoch_probe_path / "upstream_epochs.json", self.epoch_probe_report)

    def count_epoch_probe_update(self, optimizer, args, kwargs) -> None:
        """Count applied steps rather than AMP attempts."""
        self.epoch_probe_updates += 1

    def on_validation_epoch_end(self, val_outputs) -> None:
        """Keep stock native validation and add the same frozen patch probe as MedicAI."""
        import torch

        super().on_validation_epoch_end(val_outputs)

        def predict(images):
            channel_first = np.ascontiguousarray(np.moveaxis(images, -1, 1))
            inputs = torch.from_numpy(channel_first).to(self.device)
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                outputs = self.network(inputs)[0]
            return np.moveaxis(outputs.detach().cpu().numpy(), 1, -1)

        row = {
            "epoch": self.current_epoch,
            "attempted_updates": (self.current_epoch + 1) * self.num_iterations_per_epoch,
            "optimizer_updates": self.epoch_probe_updates,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            **score_fixed_patches(predict, self.epoch_probe_batches),
        }
        self.epoch_probe_report["epochs"].append(row)
        write_json(self.epoch_probe_path / "upstream_epochs.json", self.epoch_probe_report)
        print(
            f"Upstream fixed validation epoch {self.current_epoch + 1}: {row['classes']}",
            flush=True,
        )


def main() -> None:
    """Prepare the frozen validation batches before the two native training runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.fixture, args.work)


if __name__ == "__main__":
    main()
