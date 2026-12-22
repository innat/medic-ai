"""Identify the exact built-in data artifacts a resumable fold used."""

from collections.abc import Sequence
from pathlib import Path

from medicai.trainers.nnunet.data.metadata.manifest import DatasetManifest
from medicai.trainers.nnunet.data.preprocessing.pipeline import _hash_source_file
from medicai.trainers.nnunet.utils.config import PreprocessedCaseProperties


def _snapshot_training_inputs(
    manifest_file: Path, case_files: Sequence[Path], properties_dirname: str
) -> dict:
    cases = {}
    for path in case_files:
        properties = path.parent / properties_dirname / f"{path.stem}.json"
        cases[path.stem] = {
            "cache_sha256": _hash_source_file(path),
            "properties_sha256": _hash_source_file(properties) if properties.is_file() else None,
        }
    return {"manifest_sha256": _hash_source_file(manifest_file), "cases": cases}


def _require_same_training_inputs(previous: dict | None, current: dict) -> None:
    if not isinstance(previous, dict) or not isinstance(previous.get("cases"), dict):
        raise ValueError(
            "Cannot resume because the saved run does not identify its preprocessed data. "
            "Use the original MedicAI version to resume, or start in a new output directory."
        )
    if previous.get("manifest_sha256") != current["manifest_sha256"]:
        raise ValueError(
            "Cannot resume because the dataset manifest changed. "
            "Restore the original manifest or start in a new output directory."
        )
    old_cases, cases = previous["cases"], current["cases"]
    changed = sorted(
        case for case in old_cases.keys() | cases.keys() if old_cases.get(case) != cases.get(case)
    )
    if changed:
        names = ", ".join(repr(case) for case in changed[:5])
        if len(changed) > 5:
            names += f" (+{len(changed) - 5} more)"
        raise ValueError(
            f"Cannot resume because preprocessed data changed for: {names}. "
            "Restore the original cache or start in a new output directory."
        )


def _snapshot_validation_sources(
    manifest: DatasetManifest, case_files: Sequence[Path], properties_dirname: str
) -> dict:
    """Freeze held-out raw identities from preprocessing without reopening raw files."""
    items = {item.case_id: item for item in manifest.items}
    sources = {}
    for path in case_files:
        case_id = path.stem
        metadata = path.parent / properties_dirname / f"{case_id}.json"
        if not metadata.is_file():
            continue
        props = PreprocessedCaseProperties.from_json(metadata)
        if not props.image_files or not isinstance(props.label_file, str):
            continue
        images = [props.source_hashes.get(image) for image in props.image_files]
        label = props.source_hashes.get(props.label_file)
        if label and all(images):
            sources[case_id] = {
                "image_sha256": images,
                "label_sha256": label,
                "image_layout": props.source_layout,
                "label_layout": items[case_id].label_layout,
                "spacing": props.source_spacing,
            }
    return sources
