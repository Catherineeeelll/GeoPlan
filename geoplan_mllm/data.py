"""Dataset adapter for the released PromptMRG-format JSON layout."""

from __future__ import annotations

import json
import math
import warnings
import zipfile
from io import BytesIO
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Callable

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

from .plan_schema import CHEXPERT_LABELS, observation_tensor
from .report_normalization import (
    REPORT_NORMALIZATION_WHITESPACE,
    normalize_report,
)

LABEL_MAPPING_CANONICAL14 = "chexpert_canonical14_v1"
LABEL_MAPPING_PROMPTMRG = "promptmrg_first14_explicit_v1"
LABEL_MAPPINGS = (LABEL_MAPPING_CANONICAL14, LABEL_MAPPING_PROMPTMRG)

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


_CHEXPERT_CANONICAL = {
    "".join(character for character in label.lower() if character.isalnum()): index
    for index, label in enumerate(CHEXPERT_LABELS)
}


def _canonical_label_name(value: Any) -> str:
    return "".join(character for character in str(value).lower() if character.isalnum())


def _official_state(value: Any) -> int:
    """Map official CheXpert {-1, 0, 1, NaN} values to GeoPlan states."""
    if value is None:
        return 0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0
    if math.isnan(numeric):
        return 0
    if numeric == 1.0:
        return 1
    if numeric == 0.0:
        return 2
    if numeric == -1.0:
        return 3
    raise ValueError(f"Unsupported official CheXpert state: {value!r}")


def _conversation_report(sample: Mapping[str, Any]) -> str:
    conversations = sample.get("conversations")
    if not isinstance(conversations, list):
        return ""
    for message in reversed(conversations):
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("from", message.get("role", ""))).lower()
        if role in {"gpt", "assistant"}:
            return str(message.get("value", message.get("content", "")))
    return ""


def _clinical_context(sample: Mapping[str, Any]) -> str:
    for key in ("reason", "indication", "history", "clinical_context"):
        value = " ".join(str(sample.get(key, "")).split())
        if value and value.lower() not in {"none", "null", "nan"}:
            return value
    return ""


def normalize_annotation_sample(sample: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize PromptMRG and official PhysioNet rows to one internal schema."""
    normalized = dict(sample)
    raw_paths = sample.get("image_path", sample.get("image", sample.get("images")))
    if isinstance(raw_paths, (str, Path)):
        paths = [str(raw_paths)]
    elif isinstance(raw_paths, (list, tuple)):
        paths = [str(path) for path in raw_paths if str(path).strip()]
    else:
        paths = []
    normalized["image_path"] = paths

    report = sample.get("report")
    if report is None or not str(report).strip():
        report = _conversation_report(sample)
    normalized["report"] = " ".join(str(report or "").split())

    labels = sample.get("labels")
    source_labels = labels if isinstance(labels, Mapping) else sample.get("chexpert_labels")
    if isinstance(source_labels, Mapping):
        states = [0] * len(CHEXPERT_LABELS)
        for name, value in source_labels.items():
            canonical = _canonical_label_name(name)
            if canonical in _CHEXPERT_CANONICAL:
                states[_CHEXPERT_CANONICAL[canonical]] = _official_state(value)
        normalized["labels"] = states
    elif isinstance(labels, (list, tuple)):
        normalized["labels"] = list(labels)
    else:
        normalized["labels"] = []
    normalized["clinical_context"] = _clinical_context(sample)
    return normalized


def canonicalize_label_sequence(labels: Any, mapping: str) -> list[int]:
    """Apply a named source-to-canonical mapping without silent truncation."""
    if not isinstance(labels, (list, tuple)):
        raise ValueError("Sequence labels must be a list or tuple")
    mapping = str(mapping)
    if mapping not in LABEL_MAPPINGS:
        raise ValueError(f"Unknown label mapping {mapping!r}; expected one of {LABEL_MAPPINGS}")
    expected_lengths = {14} if mapping == LABEL_MAPPING_CANONICAL14 else {14, 18}
    if len(labels) not in expected_lengths:
        raise ValueError(
            f"Label mapping {mapping!r} accepts lengths {sorted(expected_lengths)}, "
            f"got {len(labels)}"
        )
    canonical = list(labels[:14]) if mapping == LABEL_MAPPING_PROMPTMRG else list(labels)
    converted: list[int] = []
    for index, value in enumerate(canonical):
        try:
            numeric = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid label at canonical index {index}: {value!r}") from exc
        if numeric not in {0, 1, 2, 3}:
            raise ValueError(
                f"Invalid canonical state at index {index}: {numeric}; expected 0..3"
            )
        converted.append(numeric)
    return converted


def load_annotations(
    path: str | Path | Mapping[str, str | Path],
    split: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load a combined PromptMRG JSON or split-specific PhysioNet JSON files."""
    if isinstance(path, Mapping):
        split_names = tuple(path) if split is None else (split,)
        if split is not None and split not in path:
            raise ValueError(f"No annotation file configured for split '{split}'")
        result: dict[str, list[dict[str, Any]]] = {}
        for name in split_names:
            source = Path(path[name])
            with source.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            rows = payload.get(name) if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise ValueError(f"Annotation split '{name}' must be a list: {source}")
            result[name] = [normalize_annotation_sample(row) for row in rows]
        return result

    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        if split is None:
            raise ValueError(f"A list annotation requires an explicit split: {source}")
        return {split: [normalize_annotation_sample(row) for row in payload]}
    if not isinstance(payload, dict):
        raise ValueError(f"Annotation root must be a mapping or list: {source}")
    required = (split,) if split is not None else ("train", "val", "test")
    result = {}
    for name in required:
        if name not in payload or not isinstance(payload[name], list):
            raise ValueError(f"Missing list split '{name}' in {source}")
        result[name] = [normalize_annotation_sample(row) for row in payload[name]]
    return result


def sample_identifier(sample: dict[str, Any], fallback: int) -> str:
    for key in ("study_id", "id", "dicom_id"):
        if key in sample:
            return str(sample[key])
    paths = sample.get("image_path", [])
    return str(paths[0]) if paths else str(fallback)


def prepared_report(
    sample: Mapping[str, Any],
    normalization: str,
    max_words: int,
) -> str:
    """Return the exact report target used by training and evaluation."""

    report = normalize_report(str(sample.get("report", "")), normalization)
    if int(max_words) > 0:
        report = " ".join(report.split()[: int(max_words)])
    return report


class ExistingGeoPlanDataset(Dataset):
    """Read images, reports, and four-state labels without CLIP memory."""

    def __init__(
        self,
        annotation_path: str | Path | Mapping[str, str | Path],
        image_root: str | Path,
        split: str,
        image_processor: Callable[..., Any] | None = None,
        max_report_words: int = 160,
        report_normalization: str = REPORT_NORMALIZATION_WHITESPACE,
        label_mapping: str = LABEL_MAPPING_CANONICAL14,
    ) -> None:
        annotations = load_annotations(annotation_path, split=split)
        if split not in annotations:
            raise ValueError(f"Unknown split: {split}")
        source_samples = annotations[split]
        self.image_root = Path(image_root)
        self.image_processor = image_processor
        self.max_report_words = int(max_report_words)
        self.report_normalization = str(report_normalization)
        self.label_mapping = str(label_mapping)
        self._zip_files: dict[Path, zipfile.ZipFile] = {}
        # PromptMRG contains a tiny number of raw reports made only of
        # de-identification placeholders or punctuation (for example "___").
        # The registered normalization correctly turns those into an empty
        # target.  They are not report-generation pairs and must be dropped,
        # never relabelled as No Finding or allowed to crash a worker later.
        self.samples = []
        dropped: list[str] = []
        for index, sample in enumerate(source_samples):
            if prepared_report(
                sample, self.report_normalization, self.max_report_words
            ):
                self.samples.append(sample)
            else:
                dropped.append(sample_identifier(sample, index))
        self.dropped_empty_report_count = len(dropped)
        self.dropped_empty_report_ids = tuple(dropped)
        if dropped:
            warnings.warn(
                f"Dropped {len(dropped)} {split} samples whose reference report "
                "is empty after registered normalization",
                RuntimeWarning,
                stacklevel=2,
            )
        if not self.samples:
            raise ValueError(
                f"Split {split!r} has no non-empty reports after normalization"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def _process_image(self, image: Image.Image) -> Any:
        if self.image_processor is None:
            return image
        if hasattr(self.image_processor, "preprocess"):
            processed = self.image_processor.preprocess(image, return_tensors="pt")
        else:
            processed = self.image_processor(images=image, return_tensors="pt")
        if isinstance(processed, dict) and "pixel_values" in processed:
            values = processed["pixel_values"]
            if isinstance(values, (list, tuple)):
                values = values[0]
            return values.squeeze(0) if values.ndim == 4 else values
        if hasattr(processed, "pixel_values"):
            values = processed.pixel_values
            if isinstance(values, (list, tuple)):
                values = values[0]
            return values.squeeze(0) if values.ndim == 4 else values
        return processed

    def _resolve_image_path(self, raw_path: str | Path) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        candidates = [self.image_root / path]
        # LLaVA-Rad publishes mimic/pXX/... paths while an untouched
        # MIMIC-CXR-JPG tree is normally files/pXX/....  Accept both without
        # rewriting credentialed annotation files.
        parts = path.parts
        if parts and parts[0].lower() == "mimic":
            candidates.append(self.image_root / "files" / Path(*parts[1:]))
            candidates.append(self.image_root / Path(*parts[1:]))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return candidates[0]

    def _open_image(self, raw_path: str | Path) -> tuple[Image.Image, str]:
        """Open an extracted JPG or an untouched PromptMRG shard ZIP.

        The local locked dataset is distributed as p10.zip ... p19.zip.  ZIP
        fallback avoids a destructive multi-hundred-GB extraction while
        retaining exactly the annotation-relative member path.
        """

        resolved = self._resolve_image_path(raw_path)
        if resolved.is_file():
            return Image.open(resolved).convert("RGB"), str(resolved)
        path = Path(raw_path)
        if path.is_absolute():
            raise FileNotFoundError(f"Image does not exist: {path}")
        parts = list(path.parts)
        if parts and parts[0].lower() == "mimic":
            parts = parts[1:]
        if not parts:
            raise FileNotFoundError(f"Invalid image member path: {raw_path}")
        member = "/".join(parts)
        shard = parts[0]
        archive_candidates = (
            self.image_root / f"{shard}.zip",
            self.image_root / "files" / f"{shard}.zip",
        )
        archive_path = next(
            (candidate for candidate in archive_candidates if candidate.is_file()),
            None,
        )
        if archive_path is None:
            raise FileNotFoundError(
                f"Image not found as a file or shard member: {raw_path}; "
                f"checked {[str(item) for item in archive_candidates]}"
            )
        archive = self._zip_files.get(archive_path)
        if archive is None:
            archive = zipfile.ZipFile(archive_path, "r")
            self._zip_files[archive_path] = archive
        try:
            payload = archive.read(member)
        except KeyError as exc:
            raise FileNotFoundError(
                f"Missing ZIP member {member!r} in {archive_path}"
            ) from exc
        image = Image.open(BytesIO(payload)).convert("RGB")
        return image, f"{archive_path}!{member}"

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        paths = sample.get("image_path")
        if not paths:
            raise ValueError(f"Sample {index} has no image_path")
        image, image_source = self._open_image(paths[0])
        report = prepared_report(
            sample, self.report_normalization, self.max_report_words
        )
        canonical_labels = canonicalize_label_sequence(
            sample.get("labels", []), self.label_mapping
        )
        labels = observation_tensor(torch.as_tensor(canonical_labels)).squeeze(0)
        return {
            "pixel_values": self._process_image(image),
            "report": report,
            "labels": labels,
            "study_id": sample_identifier(sample, index),
            "report_id": sample.get("report_id"),
            "image_id": sample.get("image_id", sample.get("dicom_id")),
            "image_path": image_source,
            "clinical_context": str(sample.get("clinical_context", "")),
        }
