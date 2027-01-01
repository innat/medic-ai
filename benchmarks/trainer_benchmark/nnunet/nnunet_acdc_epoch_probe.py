"""Score shared ACDC validation patches as both native training streams advance."""

import argparse
import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from .nnunet_acdc_frozen_fit import balanced_samples, medicai_streams, read_batches, weight_digest
from .nnunet_acdc_full_network_replay import parameter_map, reference_array
from .nnunet_acdc_long_fold import read_fixture
from .nnunet_acdc_stream_crossover import archive_batch, batch_contract
from .nnunet_paired_acdc import LABELS, SEED, checksum, write_json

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


def restore_initial_weights(model, work: Path) -> str:
    """Load upstream weights into the built-in Keras layout and verify the digest."""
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
        arrays = {name: reference_array(var, axes) for name, (var, axes) in params.items()}
        np.savez(self.epoch_probe_path / "shared_initial.npz", **arrays)
        self.epoch_probe_report = {
            "initial_digest": weight_digest(arrays[name] for name in sorted(arrays)),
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
