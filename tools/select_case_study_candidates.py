#!/usr/bin/env python3
"""Select auditable GeoPlan case-study candidates from matched test outputs.

The selector never joins backbone and GeoPlan outputs by array position.  It
uses stable study identifiers (with subject/image fallbacks) and treats the
repository's positional CheXbert NPZ files only as sidecars of the exact
prediction JSONL from which they were produced.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, cast

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geoplan_mllm.report_normalization import (  # noqa: E402
    REPORT_NORMALIZATION_PROMPTMRG,
    normalize_report,
    normalize_whitespace,
)


def _load_repository_schema_literals() -> dict[str, Any]:
    """Read the canonical ontology without importing the torch-dependent model."""

    schema_path = PROJECT_ROOT / "geoplan_mllm" / "plan_schema.py"
    tree = ast.parse(schema_path.read_text(encoding="utf-8"), filename=str(schema_path))
    wanted = {
        "STATE_BLANK",
        "STATE_POSITIVE",
        "STATE_NEGATIVE",
        "STATE_UNCERTAIN",
        "GLOBAL_NORMAL",
        "GLOBAL_ABNORMAL",
        "GLOBAL_UNCERTAIN",
        "GROUP_INACTIVE",
        "GROUP_ACTIVE",
        "GROUP_UNCERTAIN",
        "CHEXPERT_LABELS",
        "CLINICAL_GROUPS",
    }
    values: dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            values[target.id] = ast.literal_eval(node.value)
    missing = wanted - set(values)
    if missing:
        raise RuntimeError(
            f"Could not read canonical plan schema literals: {sorted(missing)}"
        )
    return values


_SCHEMA = _load_repository_schema_literals()
STATE_BLANK = int(_SCHEMA["STATE_BLANK"])
STATE_POSITIVE = int(_SCHEMA["STATE_POSITIVE"])
STATE_NEGATIVE = int(_SCHEMA["STATE_NEGATIVE"])
STATE_UNCERTAIN = int(_SCHEMA["STATE_UNCERTAIN"])
GLOBAL_NORMAL = int(_SCHEMA["GLOBAL_NORMAL"])
GLOBAL_ABNORMAL = int(_SCHEMA["GLOBAL_ABNORMAL"])
GLOBAL_UNCERTAIN = int(_SCHEMA["GLOBAL_UNCERTAIN"])
GROUP_INACTIVE = int(_SCHEMA["GROUP_INACTIVE"])
GROUP_ACTIVE = int(_SCHEMA["GROUP_ACTIVE"])
GROUP_UNCERTAIN = int(_SCHEMA["GROUP_UNCERTAIN"])
CHEXPERT_LABELS = tuple(str(value) for value in _SCHEMA["CHEXPERT_LABELS"])
CLINICAL_GROUPS = {
    str(group): tuple(int(index) for index in indices)
    for group, indices in dict(_SCHEMA["CLINICAL_GROUPS"]).items()
}
GROUP_NAMES = tuple(CLINICAL_GROUPS)
NO_FINDING_INDEX = CHEXPERT_LABELS.index("NO_FINDING")


STATE_NAMES = {
    STATE_BLANK: "BLANK",
    STATE_POSITIVE: "POSITIVE",
    STATE_NEGATIVE: "NEGATIVE",
    STATE_UNCERTAIN: "UNCERTAIN",
}
GLOBAL_STATE_NAMES = {
    GLOBAL_NORMAL: "NORMAL",
    GLOBAL_ABNORMAL: "ABNORMAL",
    GLOBAL_UNCERTAIN: "UNCERTAIN",
}
GROUP_STATE_NAMES = {
    GROUP_INACTIVE: "INACTIVE",
    GROUP_ACTIVE: "ACTIVE",
    GROUP_UNCERTAIN: "UNCERTAIN",
}

# These expressions are deliberately narrow.  They are an auditable wording
# signal only; clinical correctness is determined exclusively from clinical
# states produced by the annotation/cache/repository CheXbert labeler.
NORMAL_TEMPLATE_PATTERNS = (
    re.compile(r"\bno acute cardiopulmonary abnormalit(?:y|ies)\b", re.I),
    re.compile(r"\bno acute cardiopulmonary process\b", re.I),
    re.compile(r"\bno acute cardiopulmonary disease\b", re.I),
    re.compile(r"\bno acute disease\b", re.I),
    re.compile(r"\bno focal airspace disease\b", re.I),
    re.compile(r"\bno active cardiopulmonary disease\b", re.I),
)

PREFERRED_CASE_A = {
    "EDEMA",
    "LUNG_OPACITY",
    "PNEUMOTHORAX",
    "PNEUMONIA",
    "PLEURAL_EFFUSION",
}

# Ground-truth-first mode deliberately starts from explicit wording in the
# reference report.  CheXbert states are then used to corroborate the wording
# and compare the two generated reports; they do not create a finding that is
# absent from the reference text.
GROUND_TRUTH_FINDING_PATTERNS = {
    "ENLARGED_CARDIOMEDIASTINUM": re.compile(
        r"\b(?:enlarged cardiomediastinal silhouette|"
        r"cardiomediastinal silhouette (?:is |remains )?enlarged|"
        r"widened mediastinum|mediastinal widening)\b",
        re.I,
    ),
    "CARDIOMEGALY": re.compile(
        r"\b(?:cardiomegaly|cardiac enlargement|"
        r"enlargement of the cardiac silhouette|"
        r"cardiac silhouette (?:is |remains |appears )?"
        r"(?:mildly |moderately |severely )?enlarged)\b",
        re.I,
    ),
    "LUNG_OPACITY": re.compile(
        r"\b(?:(?:airspace|parenchymal|pulmonary|lung|bibasilar|basilar|"
        r"retrocardiac|perihilar) )?"
        r"(?<!nodular )(?:opacity|opacities|opacification|infiltrate|"
        r"infiltrates)\b",
        re.I,
    ),
    "LUNG_LESION": re.compile(
        r"\b(?:nodule|nodules|nodular opacity|mass|masses|lesion|lesions|"
        r"granuloma)\b",
        re.I,
    ),
    "EDEMA": re.compile(
        r"\b(?:pulmonary |interstitial )?edema\b|"
        r"\b(?:pulmonary )?vascular (?:congestion|engorgement)\b",
        re.I,
    ),
    "CONSOLIDATION": re.compile(r"\bconsolidation\b", re.I),
    "PNEUMONIA": re.compile(r"\b(?:pneumonia|infection|infectious)\b", re.I),
    "ATELECTASIS": re.compile(
        r"\b(?:atelectasis|atelectatic|lung collapse|lobar collapse|"
        r"volume loss)\b",
        re.I,
    ),
    "PNEUMOTHORAX": re.compile(r"\bpneumothora(?:x|ces)\b", re.I),
    "PLEURAL_EFFUSION": re.compile(r"\b(?:pleural )?effusions?\b", re.I),
    "PLEURAL_OTHER": re.compile(
        r"\bpleural (?:thickening|scarring|abnormalit(?:y|ies))\b", re.I
    ),
    "FRACTURE": re.compile(r"\bfractur(?:e|es|ed)\b", re.I),
    "SUPPORT_DEVICES": re.compile(
        r"\b(?:endotracheal tube|ett?|et tube|enteric tube|ng tube|"
        r"central (?:venous )?(?:line|catheter)|picc|port-?a-?cath|"
        r"pacemaker(?:aicd)?|pacer|aicd|chest tube|support devices?)\b",
        re.I,
    ),
}
ASSERTION_BOUNDARY_PATTERN = re.compile(
    r"[.;:]|\b(?:but|however|although|while)\b", re.I
)
NEGATED_FINDING_PREFIX = re.compile(
    r"\b(?:no(?!\s+(?:(?:significant|substantial|relevant)\s+)?"
    r"(?:interval\s+)?change)|"
    r"without(?!\s+(?:(?:significant|substantial|relevant)\s+)?"
    r"(?:interval\s+)?change)|"
    r"absence of|negative for|free of|neither|"
    r"rather than|resolution of|resolved|no longer|history of)\b"
    r"[^.;:]{0,55}$",
    re.I,
)
NEGATED_FINDING_SUFFIX = re.compile(
    r"^\s*(?:is |are |has |have )?(?:resolved|absent)\b", re.I
)
UNCERTAIN_FINDING_PREFIX = re.compile(
    r"\b(?:possible|possibly|probable|probably|likely|may|might|could|"
    r"question of|suspicious for|concerning for|cannot exclude|"
    r"could not exclude|cannot rule out|rule out|suggestive of|versus|vs)\b"
    r"[^.;:]{0,55}$",
    re.I,
)
UNCERTAIN_FINDING_SUFFIX = re.compile(
    r"^\s*(?:is |are )?(?:possible|probable|questionable)|"
    r"^\s*(?:may|might|could) be present|"
    r"^\s*(?:(?:cannot|could not) be (?:excluded|ruled out)|"
    r"(?:is|are) not (?:excluded|ruled out)|"
    r"not (?:excluded|ruled out)|versus|vs\.?)",
    re.I,
)
ADDITIONAL_NORMAL_WORDING_PATTERNS = (
    re.compile(r"\blungs? (?:are|is|appear) clear\b", re.I),
    re.compile(r"\bwithin normal limits\b", re.I),
    re.compile(
        r"\bno (?:definite |acute |new |focal )*(?:airspace )?"
        r"(?:opacity|consolidation|pneumonia)\b",
        re.I,
    ),
)
PREFERRED_CASE_B_GROUPS = (
    frozenset({"CARDIOMEDIASTINAL", "PULMONARY"}),
    frozenset({"PULMONARY", "PLEURAL"}),
    frozenset({"PULMONARY", "PLEURAL", "DEVICES"}),
    frozenset({"CARDIOMEDIASTINAL", "PULMONARY", "PLEURAL"}),
)
PLAN_RECORD_FIELDS = {
    "audit_plan",
    "active_condition_mask",
    "active_mask",
    "selected_observations",
    "selected_conditions",
    "selected_groups",
    "selected_anchors",
    "global_state",
    "global_state_id",
    "group_states",
    "group_state_ids",
    "observation_states",
    "observation_state_ids",
    "condition_state_ids",
    "positive_probability",
    "visual_plan_agreement",
    "cross_level_support",
    "grounding_confidence",
    "execution_reliability",
    "gate_strength",
    "gate_values",
    "gate_value",
    "continuous_gate",
    "no_finding_conflict",
    "no_finding_positive",
    "readable_plan",
    "clinical_plan_text",
    "plan_text",
}


class SelectionError(RuntimeError):
    """Raised when inputs cannot be aligned without guessing."""


@dataclass
class StudyRecord:
    row_index: int
    source_indices: list[int]
    split: str
    study_id: str
    subject_id: str | None
    dicom_ids: list[str]
    image_paths: list[str]
    report_full: str
    findings: str
    annotation_states: list[int] | None
    raw_fields: list[str] = field(default_factory=list)


@dataclass
class PredictionRecord:
    source_index: int
    source_path: str
    study_id: str | None
    subject_id: str | None
    dicom_ids: list[str]
    manifest_index: int | None
    report: str
    reference: str | None
    split: str | None
    raw: dict[str, Any]
    states: list[int] | None = None
    reference_states: list[int] | None = None


@dataclass
class PlanRecord:
    study_id: str | None = None
    subject_id: str | None = None
    dicom_ids: list[str] = field(default_factory=list)
    manifest_index: int | None = None
    global_state: str | None = None
    group_states: dict[str, str] = field(default_factory=dict)
    observation_states: dict[str, str] = field(default_factory=dict)
    selected_groups: list[str] = field(default_factory=list)
    selected_observations: list[str] = field(default_factory=list)
    selected_anchors: list[str] = field(default_factory=list)
    readable_plan: str | None = None
    gate_value: float | None = None
    gate_values: dict[str, float] = field(default_factory=dict)
    positive_probabilities: dict[str, float] = field(default_factory=dict)
    grounding_confidences: dict[str, float] = field(default_factory=dict)
    execution_reliabilities: dict[str, float] = field(default_factory=dict)
    no_finding_conflict: bool | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    available_fields: set[str] = field(default_factory=set)


@dataclass
class AlignedCase:
    study: StudyRecord
    backbone: PredictionRecord
    geoplan: PredictionRecord
    plan: PlanRecord | None
    gt_states: list[int]
    backbone_states: list[int]
    geoplan_states: list[int]
    gt_state_source: str
    backbone_state_source: str
    geoplan_state_source: str


def _json_value(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped[0] in "[{":
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


def load_records(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load JSON/JSONL/CSV records without assigning a schema prematurely."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Input file does not exist: {source}")
    suffix = source.suffix.lower()
    root: Any = None
    if suffix == ".jsonl":
        records = []
        for line_number, line in enumerate(
            source.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise SelectionError(
                    f"{source}:{line_number} must contain a JSON object"
                )
            records.append(value)
    elif suffix == ".csv":
        with source.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise SelectionError(f"CSV has no header: {source}")
            records = [
                {key: _json_value(value) for key, value in row.items()}
                for row in reader
            ]
    elif suffix == ".json":
        root = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(root, list):
            records = root
        elif isinstance(root, dict):
            for key in ("records", "predictions", "data", "cases"):
                if isinstance(root.get(key), list):
                    records = root[key]
                    break
            else:
                records = []
        else:
            raise SelectionError(f"Unsupported JSON root in {source}")
    else:
        raise SelectionError(f"Expected .json, .jsonl, or .csv: {source}")
    if any(not isinstance(record, dict) for record in records):
        raise SelectionError(f"Every record must be an object: {source}")
    return list(records), {"root": root, "path": str(source.resolve())}


def _as_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _first(record: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, "", []):
            return value
    return None


def _as_list(value: Any) -> list[str]:
    value = _json_value(value)
    if value in (None, ""):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def _stable_image_token(value: str) -> str:
    normalized = str(value).replace("\\", "/")
    if "!" in normalized:
        normalized = normalized.rsplit("!", 1)[-1]
    name = normalized.rstrip("/").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0] if "." in name else name


def _record_dicom_ids(record: Mapping[str, Any]) -> list[str]:
    values = _as_list(
        _first(record, ("dicom_ids", "dicom_id", "image_ids", "image_id"))
    )
    if values:
        return sorted(set(values))
    identifier = _as_string(record.get("id"))
    if identifier and "-" in identifier:
        return [identifier]
    paths = _as_list(
        _first(record, ("image_paths", "image_path", "images", "image"))
    )
    return sorted({_stable_image_token(path) for path in paths if path})


def _record_images(record: Mapping[str, Any]) -> list[str]:
    return _as_list(
        _first(record, ("image_paths", "image_path", "images", "image"))
    )


def _validate_state_sequence(value: Any, context: str) -> list[int]:
    value = _json_value(value)
    if isinstance(value, Mapping):
        normalized = {
            re.sub(r"[^a-z0-9]", "", str(key).lower()): item
            for key, item in value.items()
        }
        ordered = []
        for label in CHEXPERT_LABELS:
            key = re.sub(r"[^a-z0-9]", "", label.lower())
            if key not in normalized:
                raise SelectionError(f"{context} is missing state {label}")
            ordered.append(normalized[key])
        value = ordered
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise SelectionError(f"{context} must be a 14-element sequence or mapping")
    values = list(value)
    if len(values) not in {14, 18}:
        raise SelectionError(f"{context} has {len(values)} states; expected 14 or 18")
    try:
        converted = [int(item) for item in values[:14]]
    except (TypeError, ValueError) as exc:
        raise SelectionError(f"Invalid {context}: {exc}") from exc
    invalid = [
        (index, state)
        for index, state in enumerate(converted)
        if state not in {STATE_BLANK, STATE_POSITIVE, STATE_NEGATIVE, STATE_UNCERTAIN}
    ]
    if invalid:
        raise SelectionError(
            f"Invalid {context}: canonical states must be 0..3; got {invalid[:4]}"
        )
    return converted


def _state_mapping(states: Sequence[int]) -> dict[str, str]:
    return {
        label: STATE_NAMES[int(state)]
        for label, state in zip(CHEXPERT_LABELS, states)
    }


def normal_template_matches(text: str) -> list[str]:
    matches: list[str] = []
    for pattern in NORMAL_TEMPLATE_PATTERNS:
        for match in pattern.finditer(str(text or "")):
            phrase = match.group(0)
            if phrase.lower() not in {item.lower() for item in matches}:
                matches.append(phrase)
    return matches


def no_finding_conflict(states: Sequence[int], target_positive: Iterable[int]) -> bool:
    return (
        int(states[NO_FINDING_INDEX]) == STATE_POSITIVE
        and bool(set(target_positive))
    )


def _report_equivalent(left: str, right: str) -> bool:
    variants_left = {
        normalize_whitespace(left),
        normalize_report(left, REPORT_NORMALIZATION_PROMPTMRG),
    }
    variants_right = {
        normalize_whitespace(right),
        normalize_report(right, REPORT_NORMALIZATION_PROMPTMRG),
    }
    for left_normalized in variants_left:
        for right_normalized in variants_right:
            if left_normalized == right_normalized:
                return True
            # ExistingGeoPlanDataset applies max_report_tokens after repository
            # normalization. Accept only an exact token-prefix relationship so
            # a saved truncated reference can prove identity without fuzzy text
            # matching. One side may already be normalized, so compare both
            # repository-normalized and whitespace-only variants.
            left_tokens = left_normalized.split()
            right_tokens = right_normalized.split()
            shorter, longer = (
                (left_tokens, right_tokens)
                if len(left_tokens) <= len(right_tokens)
                else (right_tokens, left_tokens)
            )
            if len(shorter) >= 12 and shorter == longer[: len(shorter)]:
                return True
    return False


def _resolve_report_from_root(
    record: Mapping[str, Any],
    reports_root: Path,
    study_id: str,
    report_index: Mapping[str, list[Path]],
) -> str:
    explicit = _as_string(
        _first(record, ("report_path", "report_file", "report_filepath"))
    )
    if explicit:
        path = Path(explicit)
        path = path if path.is_absolute() else reports_root / path
        if not path.is_file():
            raise SelectionError(f"Report path does not exist: {path}")
        return path.read_text(encoding="utf-8")
    candidates = list(report_index.get(study_id, []))
    candidates.extend(report_index.get(f"s{study_id}", []))
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        raise SelectionError(
            f"Could not resolve exactly one report for study_id={study_id} "
            f"under {reports_root}; found {len(candidates)}"
        )
    return candidates[0].read_text(encoding="utf-8")


def _build_report_index(reports_root: Path | None) -> dict[str, list[Path]]:
    if reports_root is None:
        return {}
    if not reports_root.is_dir():
        raise FileNotFoundError(f"--reports-root is not a directory: {reports_root}")
    index: dict[str, list[Path]] = defaultdict(list)
    for path in reports_root.rglob("*.txt"):
        stem = path.stem
        index[stem].append(path)
        index[stem.removeprefix("s")].append(path)
    return index


def _resolve_image_paths(paths: Sequence[str], images_root: Path | None) -> list[str]:
    resolved = []
    for value in paths:
        path = Path(value)
        if images_root is not None and not path.is_absolute() and "!" not in value:
            path = images_root / path
        resolved.append(str(path))
    return sorted(set(resolved))


def _manifest_rows(
    manifest_path: Path,
    split: str,
    annotation_path: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records, metadata = load_records(manifest_path)
    root = metadata["root"]
    locked_indices: list[int] | None = None
    annotation_root_for_overlap: Mapping[str, Any] | None = None
    if isinstance(root, dict) and isinstance(root.get("indices"), list):
        declared = _as_string(root.get("split") or root.get("annotation_split"))
        if declared and declared.lower() != split.lower():
            raise SelectionError(
                f"Locked manifest declares split={declared!r}, requested {split!r}"
            )
        if annotation_path is None:
            raise SelectionError(
                "A locked indices manifest contains no reports/labels. "
                "Provide --annotation with the source annotation JSON."
            )
        locked_indices = [int(value) for value in root["indices"]]
        annotation_records, annotation_meta = load_records(annotation_path)
        annotation_root = annotation_meta["root"]
        annotation_root_for_overlap = (
            annotation_root if isinstance(annotation_root, Mapping) else None
        )
        if isinstance(annotation_root, dict) and isinstance(
            annotation_root.get(split), list
        ):
            source_rows = annotation_root[split]
        elif annotation_records:
            source_rows = annotation_records
        else:
            raise SelectionError(
                f"Could not locate split {split!r} in annotation {annotation_path}"
            )
        if len(locked_indices) != len(set(locked_indices)):
            raise SelectionError("Locked manifest contains duplicate indices")
        if any(index < 0 or index >= len(source_rows) for index in locked_indices):
            raise SelectionError("Locked manifest index is outside annotation split")
        records = []
        for index in locked_indices:
            row = dict(source_rows[index])
            row["_manifest_index"] = index
            records.append(row)
    elif isinstance(root, dict) and isinstance(root.get(split), list):
        records = list(root[split])
        annotation_root_for_overlap = root
    elif not records:
        raise SelectionError(
            f"Could not find records or split {split!r} in {manifest_path}"
        )
    metadata.update(
        {
            "locked_indices": locked_indices,
            "detected_fields": sorted(
                {key for record in records for key in record.keys()}
            ),
        }
    )
    if annotation_root_for_overlap is not None:
        selected_ids = {
            str(value)
            for record in records
            for value in [
                _first(record, ("study_id", "report_id", "study", "studyid"))
            ]
            if value not in (None, "")
        }
        overlap_by_split: dict[str, list[str]] = {}
        for other_split in ("train", "val", "test"):
            if other_split == split:
                continue
            other_rows = annotation_root_for_overlap.get(other_split)
            if not isinstance(other_rows, list):
                continue
            other_ids = {
                str(value)
                for record in other_rows
                if isinstance(record, Mapping)
                for value in [
                    _first(
                        record,
                        ("study_id", "report_id", "study", "studyid"),
                    )
                ]
                if value not in (None, "")
            }
            overlap = sorted(selected_ids & other_ids)
            if overlap:
                overlap_by_split[other_split] = overlap
        metadata["cross_split_study_overlap"] = overlap_by_split
        if overlap_by_split:
            summary = ", ".join(
                f"{name}={len(values)}" for name, values in overlap_by_split.items()
            )
            raise SelectionError(
                f"Requested {split} studies overlap other annotation splits: {summary}"
            )
    return records, metadata


def load_studies(
    manifest_path: str | Path,
    *,
    split: str,
    annotation_path: str | Path | None = None,
    reports_root: str | Path | None = None,
    images_root: str | Path | None = None,
) -> tuple[list[StudyRecord], dict[str, Any]]:
    """Load and safely collapse duplicate image rows into unique studies."""

    manifest = Path(manifest_path)
    annotation = Path(annotation_path) if annotation_path else None
    reports = Path(reports_root) if reports_root else None
    images = Path(images_root) if images_root else None
    rows, metadata = _manifest_rows(manifest, split, annotation)
    report_index = _build_report_index(reports)
    grouped: dict[tuple[str, str | None], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for position, raw in enumerate(rows):
        row = dict(raw)
        declared_split = _as_string(row.get("split"))
        if declared_split and declared_split.lower() != split.lower():
            raise SelectionError(
                f"Manifest row {position} belongs to {declared_split}, not {split}"
            )
        study_id = _as_string(
            _first(row, ("study_id", "report_id", "study", "studyid"))
        )
        if study_id is None:
            raise SelectionError(f"Manifest row {position} has no study_id")
        subject_id = _as_string(
            _first(row, ("subject_id", "patient_id", "patient"))
        )
        grouped[(study_id, subject_id)].append((position, row))

    studies: list[StudyRecord] = []
    for (study_id, subject_id), members in grouped.items():
        reports_for_study: list[str] = []
        findings_values: list[str] = []
        state_values: list[list[int]] = []
        image_paths: list[str] = []
        dicom_ids: list[str] = []
        source_indices: list[int] = []
        raw_fields: set[str] = set()
        for position, row in members:
            source_index = int(row.get("_manifest_index", position))
            source_indices.append(source_index)
            raw_fields.update(row)
            report_value = row.get("report")
            if report_value is None or not str(report_value).strip():
                report_value = row.get("ground_truth_report_full")
            if report_value is None or not str(report_value).strip():
                if reports is None:
                    raise SelectionError(
                        f"Study {study_id} has no report; provide --reports-root"
                    )
                report_value = _resolve_report_from_root(
                    row, reports, study_id, report_index
                )
            reports_for_study.append(str(report_value))
            findings = _as_string(row.get("findings"))
            if findings:
                findings_values.append(findings)
            labels = _first(
                row,
                (
                    "labels",
                    "clinical_labels",
                    "ground_truth_states",
                    "chexpert_labels",
                ),
            )
            if labels not in (None, "", []):
                state_values.append(
                    _validate_state_sequence(labels, f"manifest study {study_id}")
                )
            image_paths.extend(_record_images(row))
            dicom_ids.extend(_record_dicom_ids(row))
        reference_report = reports_for_study[0]
        if any(
            not _report_equivalent(reference_report, value)
            for value in reports_for_study[1:]
        ):
            raise SelectionError(
                f"Duplicate rows for study {study_id} contain different reports"
            )
        if state_values and any(value != state_values[0] for value in state_values[1:]):
            raise SelectionError(
                f"Duplicate rows for study {study_id} contain different labels"
            )
        if findings_values and any(
            normalize_whitespace(value) != normalize_whitespace(findings_values[0])
            for value in findings_values[1:]
        ):
            raise SelectionError(
                f"Duplicate rows for study {study_id} contain different findings"
            )
        studies.append(
            StudyRecord(
                row_index=min(source_indices),
                source_indices=sorted(source_indices),
                split=split,
                study_id=study_id,
                subject_id=subject_id,
                dicom_ids=sorted(set(dicom_ids)),
                image_paths=_resolve_image_paths(image_paths, images),
                report_full=reference_report,
                findings=findings_values[0] if findings_values else "",
                annotation_states=state_values[0] if state_values else None,
                raw_fields=sorted(raw_fields),
            )
        )
    by_study: dict[str, int] = Counter(study.study_id for study in studies)
    duplicate_ids = sorted(key for key, count in by_study.items() if count > 1)
    if duplicate_ids:
        raise SelectionError(
            "study_id remains ambiguous after subject-aware aggregation: "
            + ", ".join(duplicate_ids[:8])
        )
    studies.sort(key=lambda item: item.study_id)
    metadata.update(
        {
            "input_rows": len(rows),
            "test_split_count": len(rows) if split == "test" else 0,
            "unique_studies": len(studies),
            "collapsed_duplicate_rows": len(rows) - len(studies),
        }
    )
    return studies, metadata


def _prediction_report(record: Mapping[str, Any], source: Path) -> str:
    value = _first(
        record,
        ("prediction", "generated_report", "geoplan_report", "backbone_report"),
    )
    if value is None and "report" in record and "reference" not in record:
        value = record["report"]
    if value is None or not str(value).strip():
        raise SelectionError(f"Prediction record in {source} has an empty report")
    return str(value)


def load_predictions(path: str | Path) -> tuple[list[PredictionRecord], dict[str, Any]]:
    source = Path(path)
    rows, metadata = load_records(source)
    if not rows:
        raise SelectionError(f"No prediction records in {source}")
    detected_fields = sorted({key for row in rows for key in row})
    records = []
    for index, row in enumerate(rows):
        study_id = _as_string(
            _first(row, ("study_id", "report_id", "study", "studyid"))
        )
        subject_id = _as_string(
            _first(row, ("subject_id", "patient_id", "patient"))
        )
        manifest_value = row.get("manifest_index", row.get("row_index"))
        manifest_index = (
            int(manifest_value) if manifest_value not in (None, "") else None
        )
        reference = _as_string(
            _first(row, ("reference", "ground_truth_report", "target_report"))
        )
        inline_states = _first(
            row,
            (
                "chexbert_states",
                "prediction_states",
                "report_states",
                "clinical_states",
            ),
        )
        states = (
            _validate_state_sequence(inline_states, f"{source} record {index}")
            if inline_states not in (None, "", [])
            else None
        )
        records.append(
            PredictionRecord(
                source_index=index,
                source_path=str(source.resolve()),
                study_id=study_id,
                subject_id=subject_id,
                dicom_ids=_record_dicom_ids(row),
                manifest_index=manifest_index,
                report=_prediction_report(row, source),
                reference=reference,
                split=_as_string(row.get("split")),
                raw=dict(row),
                states=states,
            )
        )
    metadata["detected_fields"] = detected_fields
    metadata["records"] = len(records)
    return records, metadata


def choose_join_key(
    studies: Sequence[StudyRecord],
    *prediction_sets: Sequence[PredictionRecord],
) -> str:
    """Choose the first stable key that is complete and unique everywhere."""

    def unique(values: Sequence[Any]) -> bool:
        return all(value not in (None, "", ()) for value in values) and len(
            values
        ) == len(set(values))

    study_values = [item.study_id for item in studies]
    if unique(study_values) and all(
        unique([record.study_id for record in records]) for records in prediction_sets
    ):
        return "study_id"
    composite_studies = [(item.study_id, item.subject_id) for item in studies]
    if unique(composite_studies) and all(
        unique([(record.study_id, record.subject_id) for record in records])
        for records in prediction_sets
    ):
        return "study_id+subject_id"
    dicom_studies = [
        tuple(sorted(item.dicom_ids)) if item.dicom_ids else None for item in studies
    ]
    if unique(dicom_studies) and all(
        unique(
            [
                tuple(sorted(record.dicom_ids)) if record.dicom_ids else None
                for record in records
            ]
        )
        for records in prediction_sets
    ):
        return "dicom_ids"
    raise SelectionError(
        "No complete unique stable join key exists. Export study_id and, for "
        "duplicate studies, subject_id plus dicom/image IDs in both prediction files."
    )


def _key(value: StudyRecord | PredictionRecord | PlanRecord, join_key: str) -> Any:
    if join_key == "study_id":
        return value.study_id
    if join_key == "study_id+subject_id":
        return (value.study_id, value.subject_id)
    if join_key == "dicom_ids":
        return tuple(sorted(value.dicom_ids))
    raise AssertionError(join_key)


def _index_unique(
    records: Sequence[Any], join_key: str, source: str
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for record in records:
        key = _key(record, join_key)
        if key in result:
            raise SelectionError(f"Duplicate {join_key}={key!r} in {source}")
        result[key] = record
    return result


def align_sources(
    studies: Sequence[StudyRecord],
    backbone: Sequence[PredictionRecord],
    geoplan: Sequence[PredictionRecord],
    *,
    split: str,
) -> tuple[list[tuple[StudyRecord, PredictionRecord, PredictionRecord]], dict[str, Any]]:
    join_key = choose_join_key(studies, backbone, geoplan)
    study_index = _index_unique(studies, join_key, "manifest")
    backbone_index = _index_unique(backbone, join_key, "backbone predictions")
    geoplan_index = _index_unique(geoplan, join_key, "GeoPlan predictions")
    aligned = []
    unmatched: list[dict[str, Any]] = []
    all_keys = sorted(
        set(study_index) | set(backbone_index) | set(geoplan_index),
        key=lambda value: str(value),
    )
    for key in all_keys:
        missing = []
        if key not in study_index:
            missing.append("ground_truth")
        if key not in backbone_index:
            missing.append("backbone")
        if key not in geoplan_index:
            missing.append("geoplan")
        if missing:
            unmatched.append({"key": str(key), "reason": "missing " + ", ".join(missing)})
            continue
        study = study_index[key]
        bb = backbone_index[key]
        gp = geoplan_index[key]
        for name, prediction in (("backbone", bb), ("geoplan", gp)):
            if prediction.split and prediction.split.lower() != split.lower():
                raise SelectionError(
                    f"{name} {key!r} declares split={prediction.split!r}, expected {split!r}"
                )
            if prediction.manifest_index is not None and (
                prediction.manifest_index not in study.source_indices
            ):
                raise SelectionError(
                    f"{name} {key!r} manifest_index={prediction.manifest_index} "
                    f"is not one of ground-truth indices {study.source_indices}"
                )
            if prediction.reference is not None and not _report_equivalent(
                prediction.reference, study.report_full
            ):
                raise SelectionError(
                    f"{name} reference report disagrees with ground truth for {key!r}"
                )
        if (
            bb.reference is not None
            and gp.reference is not None
            and not _report_equivalent(bb.reference, gp.reference)
        ):
            raise SelectionError(
                f"Backbone/GeoPlan reference reports disagree for {key!r}"
            )
        aligned.append((study, bb, gp))
    audit = {
        "join_key": join_key,
        "manifest_studies": len(studies),
        "backbone_records": len(backbone),
        "geoplan_records": len(geoplan),
        "aligned_records": len(aligned),
        "unmatched_records": unmatched,
    }
    return aligned, audit


def attach_positional_sidecar(
    predictions: Sequence[PredictionRecord],
    path: str | Path,
    *,
    role: str,
) -> dict[str, Any]:
    """Bind the repository's positional NPZ to its exact prediction records."""

    source = Path(path)
    with np.load(source, allow_pickle=False) as payload:
        required = {"reference_states", "prediction_states"}
        if not required.issubset(payload.files):
            raise SelectionError(
                f"{role} label sidecar {source} must contain {sorted(required)}"
            )
        reference = np.asarray(payload["reference_states"])
        predicted = np.asarray(payload["prediction_states"])
    expected = (len(predictions), len(CHEXPERT_LABELS))
    if reference.shape != expected or predicted.shape != expected:
        raise SelectionError(
            f"{role} label sidecar shape mismatch: expected {expected}, "
            f"got reference={reference.shape}, prediction={predicted.shape}"
        )
    for index, record in enumerate(predictions):
        record.reference_states = _validate_state_sequence(
            reference[index].tolist(), f"{role} reference cache row {index}"
        )
        record.states = _validate_state_sequence(
            predicted[index].tolist(), f"{role} prediction cache row {index}"
        )
    return {
        "path": str(source.resolve()),
        "records": len(predictions),
        "detected_fields": sorted(required),
        "shapes": {
            "reference_states": list(reference.shape),
            "prediction_states": list(predicted.shape),
        },
        "binding": f"positional sidecar of exact {role} prediction file",
    }


def _auto_sidecar(prediction_path: str | Path) -> Path | None:
    candidate = Path(prediction_path).with_suffix(".chexbert_states.npz")
    return candidate if candidate.is_file() else None


def _load_consolidated_cache(
    path: str | Path,
) -> dict[str, dict[str, list[int]]]:
    source = Path(path)
    result: dict[str, dict[str, list[int]]] = {}
    if source.is_dir():
        return result
    if source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as payload:
            if "study_ids" not in payload.files:
                raise SelectionError(
                    "--label-cache NPZ must contain study_ids and ground_truth_states/"
                    "backbone_states/geoplan_states. Use --backbone-label-cache or "
                    "--geoplan-label-cache for repository positional sidecars."
                )
            ids = [str(value) for value in payload["study_ids"].tolist()]
            for role in ("ground_truth", "backbone", "geoplan"):
                key = f"{role}_states"
                if key not in payload.files:
                    continue
                array = np.asarray(payload[key])
                if array.shape != (len(ids), len(CHEXPERT_LABELS)):
                    raise SelectionError(f"Invalid {key} shape in {source}")
                for index, study_id in enumerate(ids):
                    result.setdefault(study_id, {})[role] = _validate_state_sequence(
                        array[index].tolist(), f"{source} {key} row {index}"
                    )
        return result
    rows, _ = load_records(source)
    for index, row in enumerate(rows):
        record_study_id = _as_string(row.get("study_id"))
        if record_study_id is None:
            raise SelectionError(f"Label-cache record {index} has no study_id")
        if record_study_id in result:
            raise SelectionError(
                f"Duplicate study_id={record_study_id} in {source}"
            )
        state_record: dict[str, list[int]] = {}
        for role in ("ground_truth", "backbone", "geoplan"):
            value = row.get(f"{role}_states")
            if value not in (None, "", []):
                state_record[role] = _validate_state_sequence(
                    value, f"{source} record {index} {role}"
                )
        result[record_study_id] = state_record
    return result


def _run_repository_chexbert(
    reports: Sequence[str],
    *,
    checkpoint: Path,
    bert_path: Path,
    device: str,
    batch_size: int,
) -> list[list[int]]:
    if not checkpoint.is_file():
        raise SelectionError(
            f"CheXbert checkpoint is missing: {checkpoint}. Copy the existing "
            "server asset or provide --chexbert-checkpoint; this script never downloads it."
        )
    if not bert_path.is_dir():
        raise SelectionError(
            f"BERT asset directory is missing: {bert_path}. Provide --bert-path; "
            "this script uses local_files_only=True through the repository labeler."
        )
    try:
        import torch

        from geoplan_mllm.evaluation.chexbert import CheXbert
    except ImportError as exc:
        raise SelectionError(
            "Repository CheXbert dependencies are unavailable. Install the existing "
            "requirements; keyword matching is not a clinical-label fallback."
        ) from exc
    extractor = CheXbert(checkpoint, bert_path, device)
    output = []
    for start in range(0, len(reports), batch_size):
        states = extractor(list(reports[start : start + batch_size])).cpu()
        output.extend(states.tolist())
    return [
        _validate_state_sequence(value, f"CheXbert generated row {index}")
        for index, value in enumerate(output)
    ]


def resolve_clinical_states(
    aligned: Sequence[tuple[StudyRecord, PredictionRecord, PredictionRecord]],
    *,
    consolidated_cache: Mapping[str, Mapping[str, list[int]]],
    chexbert_checkpoint: Path | None,
    bert_path: Path | None,
    label_device: str,
    label_batch_size: int,
    inspect_only: bool,
) -> tuple[list[AlignedCase], dict[str, Any]]:
    resolved: list[AlignedCase] = []
    missing_requests: list[tuple[str, int, str]] = []
    pending: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    for index, (study, backbone, geoplan) in enumerate(aligned):
        cached = consolidated_cache.get(study.study_id, {})
        gt = cached.get("ground_truth")
        gt_source = "consolidated_label_cache"
        if gt is None and backbone.reference_states is not None:
            gt = backbone.reference_states
            gt_source = "backbone_chexbert_sidecar.reference_states"
        if gt is None and geoplan.reference_states is not None:
            gt = geoplan.reference_states
            gt_source = "geoplan_chexbert_sidecar.reference_states"
        if (
            backbone.reference_states is not None
            and geoplan.reference_states is not None
            and backbone.reference_states != geoplan.reference_states
        ):
            raise SelectionError(
                f"Backbone/GeoPlan CheXbert reference states disagree for {study.study_id}"
            )
        if gt is None and study.annotation_states is not None:
            gt = study.annotation_states
            gt_source = "manifest.labels"

        bb = cached.get("backbone") or backbone.states
        bb_source = (
            "consolidated_label_cache"
            if cached.get("backbone") is not None
            else "backbone_prediction_or_sidecar"
        )
        gp = cached.get("geoplan") or geoplan.states
        gp_source = (
            "consolidated_label_cache"
            if cached.get("geoplan") is not None
            else "geoplan_prediction_or_sidecar"
        )
        row = {
            "study": study,
            "backbone": backbone,
            "geoplan": geoplan,
            "gt": gt,
            "bb": bb,
            "gp": gp,
            "gt_source": gt_source,
            "bb_source": bb_source,
            "gp_source": gp_source,
        }
        pending.append(row)
        if gt is None:
            missing_requests.append(("ground_truth", index, study.report_full))
        if bb is None:
            missing_requests.append(("backbone", index, backbone.report))
        if gp is None:
            missing_requests.append(("geoplan", index, geoplan.report))
    if missing_requests and not inspect_only:
        if chexbert_checkpoint is None or bert_path is None:
            roles = sorted({role for role, _, _ in missing_requests})
            raise SelectionError(
                "Clinical states are missing for "
                + ", ".join(roles)
                + ". Supply repository CheXbert sidecars/consolidated --label-cache, "
                "or provide --chexbert-checkpoint and --bert-path."
            )
        labeled = _run_repository_chexbert(
            [text for _, _, text in missing_requests],
            checkpoint=chexbert_checkpoint,
            bert_path=bert_path,
            device=label_device,
            batch_size=label_batch_size,
        )
        for (role, index, _), states in zip(missing_requests, labeled):
            pending[index][{"ground_truth": "gt", "backbone": "bb", "geoplan": "gp"}[role]] = states
            pending[index][
                {"ground_truth": "gt_source", "backbone": "bb_source", "geoplan": "gp_source"}[
                    role
                ]
            ] = "repository_chexbert_runtime"
    if inspect_only:
        return [], {
            "missing_clinical_state_requests": len(missing_requests),
            "missing_roles": sorted({role for role, _, _ in missing_requests}),
        }
    for row in pending:
        if row["gt"] is None or row["bb"] is None or row["gp"] is None:
            raise AssertionError("Clinical-state resolution is incomplete")
        study = cast(StudyRecord, row["study"])
        backbone = cast(PredictionRecord, row["backbone"])
        geoplan = cast(PredictionRecord, row["geoplan"])
        gt_states = cast(list[int], row["gt"])
        backbone_states = cast(list[int], row["bb"])
        geoplan_states = cast(list[int], row["gp"])
        gt_source = cast(str, row["gt_source"])
        backbone_source = cast(str, row["bb_source"])
        geoplan_source = cast(str, row["gp_source"])
        if not isinstance(study, StudyRecord):
            raise AssertionError("Resolved row has an invalid study record")
        if not isinstance(backbone, PredictionRecord) or not isinstance(
            geoplan, PredictionRecord
        ):
            raise AssertionError("Resolved row has an invalid prediction record")
        if not all(
            isinstance(value, list)
            for value in (gt_states, backbone_states, geoplan_states)
        ):
            raise AssertionError("Resolved row has invalid clinical states")
        if not all(
            isinstance(value, str)
            for value in (gt_source, backbone_source, geoplan_source)
        ):
            raise AssertionError("Resolved row has invalid clinical-state provenance")
        for key in ("gt_source", "bb_source", "gp_source"):
            source_counts[str(row[key])] += 1
        resolved.append(
            AlignedCase(
                study=study,
                backbone=backbone,
                geoplan=geoplan,
                plan=None,
                gt_states=gt_states,
                backbone_states=backbone_states,
                geoplan_states=geoplan_states,
                gt_state_source=gt_source,
                backbone_state_source=backbone_source,
                geoplan_state_source=geoplan_source,
            )
        )
    return resolved, {"clinical_state_sources": dict(source_counts)}


def _named_float_map(value: Any, labels: Sequence[str]) -> dict[str, float]:
    value = _json_value(value)
    if value in (None, "", []):
        return {}
    if isinstance(value, Mapping):
        return {str(key).upper(): float(item) for key, item in value.items()}
    values = list(value)
    if len(values) not in {len(labels), len(CHEXPERT_LABELS)}:
        raise SelectionError(
            f"Probability/gate array has {len(values)} entries; expected {len(labels)}"
        )
    return {label: float(item) for label, item in zip(labels, values)}


def _plan_from_mapping(raw: Mapping[str, Any]) -> PlanRecord:
    plan = PlanRecord(
        study_id=_as_string(raw.get("study_id")),
        subject_id=_as_string(raw.get("subject_id")),
        dicom_ids=_record_dicom_ids(raw),
        manifest_index=(
            int(raw["manifest_index"])
            if raw.get("manifest_index") not in (None, "")
            else None
        ),
    )
    global_value = _first(raw, ("global_state", "global_state_id"))
    if global_value not in (None, ""):
        plan.available_fields.add("global_state")
        if isinstance(global_value, str) and not global_value.isdigit():
            plan.global_state = global_value.upper()
        else:
            plan.global_state = GLOBAL_STATE_NAMES[int(global_value)]
    group_value = _first(raw, ("group_states", "group_state_ids"))
    if group_value not in (None, "", []):
        plan.available_fields.add("group_states")
        group_value = _json_value(group_value)
        if isinstance(group_value, Mapping):
            plan.group_states = {
                str(key).upper(): (
                    str(value).upper()
                    if isinstance(value, str) and not value.isdigit()
                    else GROUP_STATE_NAMES[int(value)]
                )
                for key, value in group_value.items()
            }
        else:
            values = list(group_value)
            if len(values) != len(GROUP_NAMES):
                raise SelectionError("Plan group states must contain five entries")
            plan.group_states = {
                name: GROUP_STATE_NAMES[int(value)]
                for name, value in zip(GROUP_NAMES, values)
            }
    observation_value = _first(
        raw, ("observation_states", "observation_state_ids", "condition_state_ids")
    )
    if observation_value not in (None, "", []):
        plan.available_fields.add("observation_states")
        states = _validate_state_sequence(observation_value, "plan observation states")
        plan.observation_states = _state_mapping(states)
    audit_plan = raw.get("audit_plan")
    if isinstance(audit_plan, list) and audit_plan and isinstance(audit_plan[0], list):
        if len(audit_plan) != 1:
            raise SelectionError("Per-record audit_plan may contain only one sample")
        audit_plan = audit_plan[0]
    if isinstance(audit_plan, Mapping):
        global_record = audit_plan.get("global")
        if isinstance(global_record, Mapping) and global_record.get("state_id") is not None:
            plan.global_state = GLOBAL_STATE_NAMES[int(global_record["state_id"])]
            plan.available_fields.add("global_state")
        group_records = audit_plan.get("groups")
        if isinstance(group_records, list):
            for item in group_records:
                if isinstance(item, Mapping) and item.get("state_id") is not None:
                    name = str(item.get("group", "")).upper()
                    plan.group_states[name] = GROUP_STATE_NAMES[int(item["state_id"])]
            plan.available_fields.add("group_states")
        audit_plan = audit_plan.get("observations")
    if isinstance(audit_plan, list):
        plan.available_fields.update(
            {"audit_plan", "observation_states", "selected_observations"}
        )
        readable_rows = []
        for item in audit_plan:
            if not isinstance(item, Mapping) or "condition" not in item:
                raise SelectionError("Invalid audit_plan record")
            condition = str(item["condition"]).upper()
            if item.get("state_id") is not None:
                plan.observation_states[condition] = STATE_NAMES[int(item["state_id"])]
            if bool(item.get("execute", False)) and condition != "NO_FINDING":
                plan.selected_observations.append(condition)
            for source_keys, target in (
                (("positive_probability",), plan.positive_probabilities),
                (("visual_plan_agreement", "grounding_confidence"), plan.grounding_confidences),
                (("cross_level_support", "execution_reliability"), plan.execution_reliabilities),
            ):
                value = _first(item, source_keys)
                if value is not None:
                    target[condition] = float(value)
            readable_rows.append(
                f"{condition}: state={plan.observation_states.get(condition, 'UNKNOWN')}, "
                f"execute={bool(item.get('execute', False))}, "
                f"p={item.get('positive_probability')}, "
                f"grounding={_first(item, ('visual_plan_agreement', 'grounding_confidence'))}, "
                f"reliability={_first(item, ('cross_level_support', 'execution_reliability'))}"
            )
        plan.readable_plan = "\n".join(readable_rows)
    active_value = _first(
        raw,
        (
            "active_condition_mask",
            "active_mask",
            "selected_observations",
            "selected_conditions",
        ),
    )
    if active_value not in (None, "", []):
        plan.available_fields.add("selected_observations")
        active_value = _json_value(active_value)
        if isinstance(active_value, Mapping):
            selected = [
                str(name).upper() for name, active in active_value.items() if bool(active)
            ]
        elif all(isinstance(value, (bool, int, np.bool_, np.integer)) for value in active_value):
            values = list(active_value)
            if len(values) != NO_FINDING_INDEX:
                raise SelectionError("active_condition_mask must contain 13 values")
            selected = [
                label
                for label, active in zip(CHEXPERT_LABELS[:NO_FINDING_INDEX], values)
                if bool(active)
            ]
        else:
            selected = [str(value).upper() for value in active_value]
        plan.selected_observations = sorted(set(plan.selected_observations) | set(selected))
    plan.selected_anchors = sorted(
        set(_as_list(_first(raw, ("selected_anchors", "anchors"))))
    )
    if _first(raw, ("selected_anchors", "anchors")) not in (None, "", []):
        plan.available_fields.add("selected_anchors")
    plan.selected_groups = sorted(
        set(_as_list(raw.get("selected_groups")))
        | {
            group
            for group, indices in CLINICAL_GROUPS.items()
            if any(
                CHEXPERT_LABELS[index] in plan.selected_observations
                for index in indices
            )
        }
    )
    if "selected_observations" in plan.available_fields or raw.get(
        "selected_groups"
    ) not in (None, "", []):
        plan.available_fields.add("selected_groups")
    for source_keys, target, labels in (
        (("positive_probability",), plan.positive_probabilities, CHEXPERT_LABELS),
        (("visual_plan_agreement", "grounding_confidence"), plan.grounding_confidences, CHEXPERT_LABELS),
        (("cross_level_support", "execution_reliability"), plan.execution_reliabilities, CHEXPERT_LABELS),
    ):
        value = _first(raw, source_keys)
        if value not in (None, "", []):
            plan.available_fields.add(source_keys[0])
            target.update(_named_float_map(value, labels))
    gate_values = _first(raw, ("gate_strength", "gate_values"))
    if gate_values not in (None, "", []):
        plan.available_fields.add("gate_values")
        plan.gate_values.update(
            _named_float_map(gate_values, CHEXPERT_LABELS[:NO_FINDING_INDEX])
        )
    scalar_gate = raw.get("gate_value", raw.get("continuous_gate"))
    if scalar_gate not in (None, ""):
        plan.available_fields.add("gate_value")
        plan.gate_value = float(scalar_gate)
    conflict = raw.get("no_finding_conflict")
    if conflict is not None:
        plan.available_fields.add("no_finding_conflict")
        plan.no_finding_conflict = bool(conflict)
    if raw.get("no_finding_positive") is not None and "NO_FINDING" not in plan.observation_states:
        plan.available_fields.add("no_finding_positive")
        if bool(raw["no_finding_positive"]):
            plan.observation_states["NO_FINDING"] = "POSITIVE"
    explicit_readable = _as_string(
        _first(raw, ("readable_plan", "clinical_plan_text", "plan_text"))
    )
    if explicit_readable:
        plan.available_fields.add("readable_plan")
        plan.readable_plan = explicit_readable
    plan.provenance = dict(raw.get("provenance", {})) if isinstance(
        raw.get("provenance"), Mapping
    ) else {}
    return plan


def load_plan_dump(path: str | Path) -> tuple[list[PlanRecord], dict[str, Any]]:
    source = Path(path)
    metadata: dict[str, Any] = {"path": str(source.resolve())}
    if source.suffix.lower() != ".npz":
        rows, raw_meta = load_records(source)
        metadata.update(raw_meta)
        records = [_plan_from_mapping(row) for row in rows]
        metadata["records"] = len(records)
        metadata["detected_fields"] = sorted({key for row in rows for key in row})
        return records, metadata
    companion = source.with_suffix(".json")
    if not companion.is_file():
        raise SelectionError(
            f"plan NPZ requires companion metadata with locked_manifest_indices: {companion}"
        )
    companion_data = json.loads(companion.read_text(encoding="utf-8"))
    indices = companion_data.get(
        "locked_manifest_indices", companion_data.get("calibration_subset_indices")
    )
    if not isinstance(indices, list):
        raise SelectionError(
            f"Plan companion {companion} has no locked_manifest_indices"
        )
    with np.load(source, allow_pickle=False) as payload:
        arrays = {key: np.asarray(payload[key]) for key in payload.files}
    count = len(indices)
    for key, value in arrays.items():
        if value.size and value.shape[0] != count:
            raise SelectionError(
                f"Plan NPZ {key} has {value.shape[0]} rows; companion has {count} indices"
            )
    records = []
    for row_index, manifest_index in enumerate(indices):
        raw: dict[str, Any] = {"manifest_index": int(manifest_index)}
        for key in (
            "positive_probability",
            "visual_plan_agreement",
            "cross_level_support",
            "active_mask",
            "no_finding_positive",
        ):
            if key in arrays and arrays[key].size:
                value = arrays[key][row_index]
                raw[key] = value.tolist() if np.ndim(value) else value.item()
        records.append(_plan_from_mapping(raw))
    metadata.update(
        {
            "records": len(records),
            "detected_fields": sorted(arrays),
            "companion": str(companion.resolve()),
            "schema": companion_data.get("schema"),
        }
    )
    return records, metadata


def embedded_prediction_plans(
    predictions: Sequence[PredictionRecord],
) -> tuple[list[PlanRecord], dict[str, Any]]:
    records = [
        _plan_from_mapping(record.raw)
        for record in predictions
        if PLAN_RECORD_FIELDS.intersection(record.raw)
    ]
    return records, {
        "path": predictions[0].source_path if records and predictions else None,
        "records": len(records),
        "detected_fields": sorted(
            {
                key
                for record in predictions
                for key in record.raw
                if key in PLAN_RECORD_FIELDS
            }
        ),
        "schema": "embedded_in_geoplan_predictions" if records else None,
    }


def attach_plans(
    cases: Sequence[AlignedCase],
    plans: Sequence[PlanRecord],
) -> dict[str, Any]:
    if not plans:
        return {"plan_records": 0, "plan_aligned": 0, "plan_unmatched": []}
    by_manifest: dict[int, PlanRecord] = {}
    by_study: dict[str, PlanRecord] = {}
    for plan_record in plans:
        if plan_record.manifest_index is not None:
            if plan_record.manifest_index in by_manifest:
                raise SelectionError(
                    f"Duplicate plan manifest_index={plan_record.manifest_index}"
                )
            by_manifest[plan_record.manifest_index] = plan_record
        if plan_record.study_id is not None:
            if plan_record.study_id in by_study:
                raise SelectionError(
                    f"Duplicate plan study_id={plan_record.study_id}"
                )
            by_study[plan_record.study_id] = plan_record
    unmatched: list[str] = []
    count = 0
    used: set[int] = set()
    for case in cases:
        selected_plan = by_study.get(case.study.study_id)
        if selected_plan is None:
            matches = [
                by_manifest[index]
                for index in case.study.source_indices
                if index in by_manifest
            ]
            if len(matches) > 1:
                raise SelectionError(
                    f"Multiple plan rows map to study {case.study.study_id}"
                )
            selected_plan = matches[0] if matches else None
        case.plan = selected_plan
        if selected_plan is None:
            unmatched.append(case.study.study_id)
        else:
            count += 1
            used.add(id(selected_plan))
    extra = [
        str(plan.study_id or plan.manifest_index)
        for plan in plans
        if id(plan) not in used
    ]
    return {
        "plan_records": len(plans),
        "plan_aligned": count,
        "plan_missing_for_studies": unmatched,
        "plan_extra_records": extra,
    }


def _positive_indices(states: Sequence[int]) -> set[int]:
    return {
        index
        for index, state in enumerate(states[:NO_FINDING_INDEX])
        if int(state) == STATE_POSITIVE
    }


def _labels(indices: Iterable[int]) -> list[str]:
    return [CHEXPERT_LABELS[index] for index in sorted(indices)]


def _groups(indices: Iterable[int]) -> list[str]:
    selected = set(indices)
    return [
        group
        for group, children in CLINICAL_GROUPS.items()
        if selected.intersection(children)
    ]


def _plan_checks(
    plan: PlanRecord | None,
    target_indices: set[int],
    *,
    minimum_groups: int,
) -> tuple[bool, bool | None, list[str]]:
    """Return eligibility, alignment flag, and human-readable reasons."""

    if plan is None:
        return True, None, ["plan dump unavailable; report-level screening only"]
    failures = []
    targets = set(_labels(target_indices))
    if plan.global_state is not None and plan.global_state != "ABNORMAL":
        failures.append(f"plan global state is {plan.global_state}, expected ABNORMAL")
    if plan.no_finding_conflict is True:
        failures.append("plan marks a No Finding conflict")
    if plan.observation_states.get("NO_FINDING") == "POSITIVE":
        failures.append("plan No Finding state is POSITIVE")
    if (
        "selected_observations" in plan.available_fields
        and not targets.issubset(plan.selected_observations)
    ):
        failures.append("recovered observations are not all selected by the plan")
    for condition in targets:
        state = plan.observation_states.get(condition)
        if state is not None and state != "POSITIVE":
            failures.append(f"plan state for {condition} is {state}")
    target_groups = {
        group
        for group, children in CLINICAL_GROUPS.items()
        if target_indices.intersection(children)
    }
    for group in target_groups:
        state = plan.group_states.get(group)
        if state is not None and state != "ACTIVE":
            failures.append(f"plan group {group} is {state}")
    if (
        "selected_groups" in plan.available_fields
        and len(plan.selected_groups) < minimum_groups
    ):
        failures.append(
            f"plan selects {len(plan.selected_groups)} groups; expected {minimum_groups}"
        )
    if failures:
        return False, False, failures
    target_evidence_available = bool(
        plan.available_fields & {"selected_observations", "observation_states"}
    )
    if not target_evidence_available:
        return (
            True,
            None,
            ["plan dump lacks discrete states/active selections; report-level screening only"],
        )
    return True, True, ["available plan fields align with targets"]


def _base_payload(case: AlignedCase) -> dict[str, Any]:
    gt_positive = _positive_indices(case.gt_states)
    bb_positive = _positive_indices(case.backbone_states)
    gp_positive = _positive_indices(case.geoplan_states)
    bb_missed = gt_positive - bb_positive
    gp_recovered = bb_missed & gp_positive
    unsupported_bb = bb_positive - gt_positive
    unsupported_gp = gp_positive - gt_positive
    plan = case.plan
    normal_matches = normal_template_matches(case.backbone.report)
    geoplan_normal_matches = normal_template_matches(case.geoplan.report)
    backbone_label_conflict = no_finding_conflict(
        case.backbone_states, gt_positive
    )
    geoplan_label_conflict = no_finding_conflict(
        case.geoplan_states, gt_positive
    )
    backbone_statement_conflict = bool(normal_matches and gt_positive)
    geoplan_statement_conflict = bool(geoplan_normal_matches and gt_positive)
    return {
        "row_index": case.study.row_index,
        "study_id": case.study.study_id,
        "subject_id": case.study.subject_id,
        "dicom_ids": case.study.dicom_ids,
        "image_paths": case.study.image_paths,
        "ground_truth_report_full": case.study.report_full,
        "ground_truth_findings": case.study.findings,
        "backbone_report": case.backbone.report,
        "geoplan_report": case.geoplan.report,
        "ground_truth_states": _state_mapping(case.gt_states),
        "backbone_states": _state_mapping(case.backbone_states),
        "geoplan_states": _state_mapping(case.geoplan_states),
        "global_state": plan.global_state if plan else None,
        "group_states": plan.group_states if plan else {},
        "observation_states": plan.observation_states if plan else {},
        "no_finding_state": (
            plan.observation_states.get("NO_FINDING") if plan else None
        ),
        "readable_plan": plan.readable_plan if plan else None,
        "selected_groups": plan.selected_groups if plan else [],
        "selected_observations": plan.selected_observations if plan else [],
        "selected_anchors": plan.selected_anchors if plan else [],
        "gate_value": plan.gate_value if plan else None,
        "gate_values": plan.gate_values if plan else {},
        "plan_positive_probabilities": plan.positive_probabilities if plan else {},
        "plan_grounding_confidences": plan.grounding_confidences if plan else {},
        "plan_execution_reliabilities": (
            plan.execution_reliabilities if plan else {}
        ),
        "plan_available_fields": sorted(plan.available_fields) if plan else [],
        "normal_template_matches": normal_matches,
        "geoplan_normal_template_matches": geoplan_normal_matches,
        "backbone_omissions": _labels(bb_missed),
        "geoplan_recoveries": _labels(gp_recovered),
        "unsupported_backbone_findings": _labels(unsupported_bb),
        "unsupported_geoplan_findings": _labels(unsupported_gp),
        "gt_positive_observations": _labels(gt_positive),
        "gt_active_groups": _groups(gt_positive),
        "backbone_recovered_observations": _labels(gt_positive & bb_positive),
        "geoplan_recovered_observations": _labels(gt_positive & gp_positive),
        "observations_recovered_by_geoplan_only": _labels(
            (gt_positive & gp_positive) - bb_positive
        ),
        "plan_active_groups": plan.selected_groups if plan else [],
        "plan_positive_observations": (
            sorted(
                label
                for label, state in plan.observation_states.items()
                if state == "POSITIVE" and label != "NO_FINDING"
            )
            if plan
            else []
        ),
        "normal_template_match": bool(normal_matches),
        "no_finding_label_conflict_backbone": backbone_label_conflict,
        "no_finding_label_conflict_geoplan": geoplan_label_conflict,
        "no_finding_statement_conflict_backbone": backbone_statement_conflict,
        "no_finding_statement_conflict_geoplan": geoplan_statement_conflict,
        "no_finding_conflict_backbone": (
            backbone_label_conflict or backbone_statement_conflict
        ),
        "no_finding_conflict_geoplan": (
            geoplan_label_conflict or geoplan_statement_conflict
        ),
        "gt_no_finding_state": STATE_NAMES[case.gt_states[NO_FINDING_INDEX]],
        "backbone_no_finding_state": STATE_NAMES[
            case.backbone_states[NO_FINDING_INDEX]
        ],
        "geoplan_no_finding_state": STATE_NAMES[
            case.geoplan_states[NO_FINDING_INDEX]
        ],
        "ground_truth_state_source": case.gt_state_source,
        "backbone_state_source": case.backbone_state_source,
        "geoplan_state_source": case.geoplan_state_source,
        "requires_manual_review": True,
    }


def evaluate_case_a(case: AlignedCase) -> tuple[dict[str, Any] | None, list[str]]:
    payload = _base_payload(case)
    gt_count = len(payload["gt_positive_observations"])
    failures = []
    if not 1 <= gt_count <= 2:
        failures.append("ground truth must have 1-2 positive abnormal observations")
    if payload["gt_no_finding_state"] == "POSITIVE":
        failures.append("ground-truth No Finding is positive")
    if not payload["backbone_omissions"]:
        failures.append("backbone has no ground-truth omission")
    if not (
        payload["normal_template_match"]
        or payload["no_finding_conflict_backbone"]
    ):
        failures.append("backbone has no normal-template/No Finding signal")
    if not payload["geoplan_recoveries"]:
        failures.append("GeoPlan recovers no backbone omission")
    if payload["unsupported_geoplan_findings"]:
        failures.append("GeoPlan adds unsupported positive observations")
    if payload["no_finding_conflict_geoplan"]:
        failures.append("GeoPlan retains a conflicting No Finding state")
    recovery_indices = {
        CHEXPERT_LABELS.index(label) for label in payload["geoplan_recoveries"]
    }
    plan_ok, plan_alignment, plan_reasons = _plan_checks(
        case.plan, recovery_indices, minimum_groups=1
    )
    if not plan_ok:
        failures.extend(plan_reasons)
    if failures:
        return None, failures
    recovered_count = len(payload["geoplan_recoveries"])
    missed_count = len(payload["backbone_omissions"])
    preferred = bool(set(payload["geoplan_recoveries"]) & PREFERRED_CASE_A)
    # Case A scoring (no text-length/NLG terms):
    # 10*recovered + 4*normal-template + 4*backbone-NF-conflict
    # +3*single-focused-GT +2*single-omission +2*preferred-ontology-target
    # +4*available-plan-alignment. Unsupported findings and GeoPlan NF conflict
    # are hard exclusions above.
    score = (
        10 * recovered_count
        + 4 * int(payload["normal_template_match"])
        + 4 * int(payload["no_finding_conflict_backbone"])
        + 3 * int(gt_count == 1)
        + 2 * int(missed_count == 1)
        + 2 * int(preferred)
        + 4 * int(plan_alignment is True)
    )
    payload.update(
        {
            "case_type": "A",
            "recovered_count": recovered_count,
            "backbone_missed_count": missed_count,
            "unsupported_geoplan_count": len(
                payload["unsupported_geoplan_findings"]
            ),
            "plan_target_alignment": plan_alignment,
            "report_target_alignment": True,
            "plan_report_agreement": plan_alignment,
            "selection_score": float(score),
            "selection_reasons": [
                f"GeoPlan recovers {recovered_count} backbone omission(s)",
                "ground truth is a focused 1-2 finding abnormal study",
                "backbone has an auditable normal-template/No Finding signal",
                "GeoPlan has no unsupported positive or No Finding conflict",
                *plan_reasons,
            ],
        }
    )
    return payload, []


def evaluate_case_b(case: AlignedCase) -> tuple[dict[str, Any] | None, list[str]]:
    payload = _base_payload(case)
    gt_positive = set(payload["gt_positive_observations"])
    gt_groups = set(payload["gt_active_groups"])
    bb_recovered = set(payload["backbone_recovered_observations"])
    gp_recovered = set(payload["geoplan_recovered_observations"])
    unsupported_bb = set(payload["unsupported_backbone_findings"])
    unsupported_gp = set(payload["unsupported_geoplan_findings"])
    failures = []
    if len(gt_positive) < 3:
        failures.append("ground truth has fewer than 3 positive abnormalities")
    if len(gt_groups) < 2:
        failures.append("ground-truth positives span fewer than 2 groups")
    if payload["gt_no_finding_state"] == "POSITIVE":
        failures.append("ground-truth No Finding is positive")
    if not payload["backbone_omissions"]:
        failures.append("backbone has no ground-truth omission")
    if len(gp_recovered) <= len(bb_recovered):
        failures.append("GeoPlan does not recover more GT positives than backbone")
    true_positive_gain = len(gp_recovered) - len(bb_recovered)
    unsupported_increase = max(len(unsupported_gp) - len(unsupported_bb), 0)
    if true_positive_gain <= unsupported_increase:
        failures.append("coverage gain is not larger than unsupported-positive increase")
    if len(unsupported_gp) > max(1, len(gt_positive) // 2):
        failures.append("GeoPlan adds too many unsupported positives")
    recovered_only_indices = {
        CHEXPERT_LABELS.index(label)
        for label in payload["observations_recovered_by_geoplan_only"]
    }
    plan_ok, plan_alignment, plan_reasons = _plan_checks(
        case.plan, recovered_only_indices, minimum_groups=2
    )
    if not plan_ok:
        failures.extend(plan_reasons)
    if failures:
        return None, failures
    preferred_combo = any(
        combination.issubset(gt_groups) for combination in PREFERRED_CASE_B_GROUPS
    )
    # Case B scoring (no text-length/NLG terms):
    # 8*GeoPlan-only recovery +3*(groups beyond one) +2*(misses beyond one)
    # +3*zero unsupported -4*unsupported GeoPlan -2*unsupported increase
    # +3*preferred group combination +4*available-plan-alignment
    # +1*backbone No Finding conflict.
    score = (
        8 * len(payload["observations_recovered_by_geoplan_only"])
        + 3 * (len(gt_groups) - 1)
        + 2 * max(len(payload["backbone_omissions"]) - 1, 0)
        + 3 * int(not unsupported_gp)
        - 4 * len(unsupported_gp)
        - 2 * unsupported_increase
        + 3 * int(preferred_combo)
        + 4 * int(plan_alignment is True)
        + int(payload["no_finding_conflict_backbone"])
    )
    payload.update(
        {
            "case_type": "B",
            "plan_target_alignment": plan_alignment,
            "report_target_alignment": True,
            "plan_report_agreement": plan_alignment,
            "selection_score": float(score),
            "selection_reasons": [
                f"GT spans {len(gt_groups)} clinical groups",
                "GeoPlan-only recoveries: "
                f"{len(payload['observations_recovered_by_geoplan_only'])}",
                f"unsupported GeoPlan positives: {len(unsupported_gp)}",
                *plan_reasons,
            ],
        }
    )
    return payload, []


def stable_rank(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic ranking: descending score, then ascending study_id."""

    return sorted(
        candidates,
        key=lambda item: (-float(item["selection_score"]), str(item["study_id"])),
    )


def select_candidates(
    cases: Sequence[AlignedCase], top_k: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    case_a = []
    case_b = []
    exclusions: dict[str, Counter[str]] = {
        "A": Counter(),
        "B": Counter(),
    }
    for case in cases:
        candidate_a, failures_a = evaluate_case_a(case)
        if candidate_a is not None:
            case_a.append(candidate_a)
        else:
            exclusions["A"].update(failures_a)
        candidate_b, failures_b = evaluate_case_b(case)
        if candidate_b is not None:
            case_b.append(candidate_b)
        else:
            exclusions["B"].update(failures_b)
    ranked_a = stable_rank(case_a)[:top_k]
    ranked_b = stable_rank(case_b)[:top_k]
    return ranked_a, ranked_b, {
        "eligible_case_a": len(case_a),
        "eligible_case_b": len(case_b),
        "exclusion_reason_counts": {
            case_type: dict(counter) for case_type, counter in exclusions.items()
        },
    }


def _assertion_prefix(text: str, start: int, width: int = 55) -> str:
    prefix = text[max(0, start - width) : start]
    boundaries = list(ASSERTION_BOUNDARY_PATTERN.finditer(prefix))
    if boundaries:
        prefix = prefix[boundaries[-1].end() :]
    return prefix


def extract_asserted_ground_truth_findings(
    report: str,
) -> dict[str, list[dict[str, str]]]:
    """Return explicit, presently asserted findings and auditable text spans.

    A raw substring match is insufficient: ``no pneumothorax``, ``resolved
    edema``, and ``effusion may be present`` are excluded.  The function is
    intentionally conservative because it is the first eligibility gate.
    """

    normalized = normalize_whitespace(report)
    findings: dict[str, list[dict[str, str]]] = {}
    for label, pattern in GROUND_TRUTH_FINDING_PATTERNS.items():
        for match in pattern.finditer(normalized):
            prefix = _assertion_prefix(normalized, match.start())
            suffix = normalized[match.end() : match.end() + 45]
            if NEGATED_FINDING_PREFIX.search(prefix):
                continue
            if NEGATED_FINDING_SUFFIX.search(suffix):
                continue
            if UNCERTAIN_FINDING_PREFIX.search(prefix):
                continue
            if UNCERTAIN_FINDING_SUFFIX.search(suffix):
                continue
            context_start = max(0, match.start() - 55)
            context_end = min(len(normalized), match.end() + 55)
            findings.setdefault(label, []).append(
                {
                    "matched_text": match.group(0),
                    "context": normalized[context_start:context_end].strip(),
                }
            )
    return findings


def _prediction_positive_labels(record: PredictionRecord) -> set[str]:
    if record.states is None:
        raise SelectionError(
            f"Prediction states are unavailable for {record.study_id!r} in "
            f"{record.source_path}. Supply the matching CheXbert sidecar."
        )
    return {
        CHEXPERT_LABELS[index]
        for index, state in enumerate(record.states)
        if state == STATE_POSITIVE and index != NO_FINDING_INDEX
    }


def _reference_positive_labels(record: PredictionRecord) -> set[str]:
    if record.reference_states is None:
        raise SelectionError(
            f"Reference states are unavailable for {record.study_id!r} in "
            f"{record.source_path}. Supply the matching CheXbert sidecar."
        )
    return {
        CHEXPERT_LABELS[index]
        for index, state in enumerate(record.reference_states)
        if state == STATE_POSITIVE and index != NO_FINDING_INDEX
    }


def _labels_to_groups(labels: Iterable[str]) -> list[str]:
    indices = {
        CHEXPERT_LABELS.index(label)
        for label in labels
        if label in CHEXPERT_LABELS and label != "NO_FINDING"
    }
    return [
        group
        for group, members in CLINICAL_GROUPS.items()
        if indices.intersection(members)
    ]


def _normal_wording_signals(report: str) -> list[str]:
    signals = normal_template_matches(report)
    for pattern in ADDITIONAL_NORMAL_WORDING_PATTERNS:
        for match in pattern.finditer(report):
            value = match.group(0)
            if value not in signals:
                signals.append(value)
    return signals


def align_prediction_pair(
    backbone: Sequence[PredictionRecord],
    geoplan: Sequence[PredictionRecord],
) -> tuple[list[tuple[PredictionRecord, PredictionRecord]], dict[str, Any]]:
    """Align two prediction exports by unique study ID without a manifest."""

    def by_study(
        records: Sequence[PredictionRecord], source: str
    ) -> dict[str, PredictionRecord]:
        result: dict[str, PredictionRecord] = {}
        for record in records:
            if not record.study_id:
                raise SelectionError(f"{source} has a record without study_id")
            if record.study_id in result:
                raise SelectionError(
                    f"{source} contains duplicate study_id={record.study_id}"
                )
            result[record.study_id] = record
        return result

    backbone_by_id = by_study(backbone, "backbone predictions")
    geoplan_by_id = by_study(geoplan, "GeoPlan predictions")
    missing_from_geoplan = sorted(set(backbone_by_id) - set(geoplan_by_id))
    missing_from_backbone = sorted(set(geoplan_by_id) - set(backbone_by_id))
    if missing_from_geoplan or missing_from_backbone:
        raise SelectionError(
            "Paired prediction files do not contain the same study IDs: "
            f"missing from GeoPlan={missing_from_geoplan[:8]}, "
            f"missing from backbone={missing_from_backbone[:8]}"
        )
    aligned = []
    for study_id in sorted(backbone_by_id):
        bb = backbone_by_id[study_id]
        gp = geoplan_by_id[study_id]
        if bb.reference is None or gp.reference is None:
            raise SelectionError(
                f"Both paired records must contain reference for study {study_id}"
            )
        if not _report_equivalent(bb.reference, gp.reference):
            raise SelectionError(
                f"Backbone/GeoPlan reference mismatch for study {study_id}"
            )
        if (
            bb.manifest_index is not None
            and gp.manifest_index is not None
            and bb.manifest_index != gp.manifest_index
        ):
            raise SelectionError(
                f"Backbone/GeoPlan manifest_index mismatch for study {study_id}"
            )
        aligned.append((bb, gp))
    return aligned, {
        "join_key": "study_id",
        "backbone_records": len(backbone),
        "geoplan_records": len(geoplan),
        "aligned_records": len(aligned),
        "missing_from_backbone": missing_from_backbone,
        "missing_from_geoplan": missing_from_geoplan,
    }


def _paired_image_id(backbone: PredictionRecord, geoplan: PredictionRecord) -> str:
    for record in (geoplan.raw, backbone.raw):
        value = _first(record, ("image_id", "image_path", "dicom_path", "image"))
        if value not in (None, ""):
            return str(value)
    return ""


def _paired_plan_positive_labels(record: PredictionRecord) -> list[str]:
    raw_states = _first(
        record.raw,
        ("observation_states", "observation_state_ids", "condition_state_ids"),
    )
    if raw_states in (None, "", []):
        return []
    states = _validate_state_sequence(
        raw_states, f"GeoPlan observation states for study {record.study_id}"
    )
    return [
        CHEXPERT_LABELS[index]
        for index, state in enumerate(states)
        if state == STATE_POSITIVE and index != NO_FINDING_INDEX
    ]


def select_ground_truth_first_cases(
    pairs: Sequence[tuple[PredictionRecord, PredictionRecord]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select one focused and one multi-finding case, in that order."""

    focused: list[dict[str, Any]] = []
    multi: list[dict[str, Any]] = []
    exclusion_counts: Counter[str] = Counter()
    for backbone, geoplan in pairs:
        reference = backbone.reference or ""
        phrase_evidence = extract_asserted_ground_truth_findings(reference)
        phrase_labels = set(phrase_evidence)
        if not phrase_labels:
            exclusion_counts["no_asserted_ground_truth_phrase"] += 1
            continue
        reference_labels = _reference_positive_labels(backbone)
        if geoplan.reference_states != backbone.reference_states:
            raise SelectionError(
                f"Paired reference CheXbert states disagree for "
                f"study {backbone.study_id}"
            )
        # This intersection makes every selected label auditable in both the
        # source report text and the saved reference-state cache.
        confirmed = phrase_labels & reference_labels
        target_pathologies = confirmed - {"SUPPORT_DEVICES"}
        if not target_pathologies:
            exclusion_counts["no_text_and_cache_confirmed_pathology"] += 1
            continue
        backbone_positive = _prediction_positive_labels(backbone)
        geoplan_positive = _prediction_positive_labels(geoplan)
        omissions = target_pathologies - backbone_positive
        recoveries = omissions & geoplan_positive
        backbone_text_labels = set(
            extract_asserted_ground_truth_findings(backbone.report)
        )
        geoplan_text_labels = set(
            extract_asserted_ground_truth_findings(geoplan.report)
        )
        text_recoveries = (
            target_pathologies - backbone_text_labels
        ) & geoplan_text_labels
        auditable_recoveries = recoveries & text_recoveries
        # A narrow phrase vocabulary must not turn a cache-confirmed reference
        # positive into a hallucination.  Unsupported positives are therefore
        # measured against the complete saved reference state.
        unsupported_backbone = backbone_positive - reference_labels
        unsupported_geoplan = geoplan_positive - reference_labels
        gain = len(target_pathologies & geoplan_positive) - len(
            target_pathologies & backbone_positive
        )
        unsupported_increase = len(unsupported_geoplan) - len(
            unsupported_backbone
        )
        groups = _labels_to_groups(target_pathologies)
        plan_positive = _paired_plan_positive_labels(geoplan)
        normal_signals = _normal_wording_signals(backbone.report)
        base = {
            "study_id": backbone.study_id,
            "manifest_index": (
                geoplan.manifest_index
                if geoplan.manifest_index is not None
                else backbone.manifest_index
            ),
            "image_id": _paired_image_id(backbone, geoplan),
            "ground_truth_report": reference,
            "backbone_report": backbone.report,
            "geoplan_report": geoplan.report,
            "clinical_plan_text": _as_string(
                geoplan.raw.get("clinical_plan_text")
            )
            or "",
            "ground_truth_phrase_evidence": {
                label: phrase_evidence[label] for label in sorted(confirmed)
            },
            "ground_truth_text_labels": sorted(phrase_labels),
            "ground_truth_cache_positive_labels": sorted(reference_labels),
            "ground_truth_confirmed_labels": sorted(confirmed),
            "ground_truth_active_groups": groups,
            "backbone_positive_labels": sorted(backbone_positive),
            "geoplan_positive_labels": sorted(geoplan_positive),
            "backbone_asserted_text_labels": sorted(backbone_text_labels),
            "geoplan_asserted_text_labels": sorted(geoplan_text_labels),
            "backbone_omissions": sorted(omissions),
            "geoplan_recoveries": sorted(recoveries),
            "text_visible_geoplan_recoveries": sorted(text_recoveries),
            "auditable_geoplan_recoveries": sorted(auditable_recoveries),
            "unsupported_backbone_labels": sorted(unsupported_backbone),
            "unsupported_geoplan_labels": sorted(unsupported_geoplan),
            "backbone_normal_wording_signals": normal_signals,
            "plan_positive_labels": plan_positive,
            "confirmed_true_positive_gain": gain,
            "unsupported_positive_increase": unsupported_increase,
            "requires_manual_image_review": True,
        }
        if auditable_recoveries and gain > 0 and unsupported_increase <= 0:
            if 1 <= len(target_pathologies) <= 2:
                score = (
                    20 * len(auditable_recoveries)
                    + 10 * len(recoveries - auditable_recoveries)
                    + 6 * gain
                    + 5 * int(len(target_pathologies) == 1)
                    + 4 * int(bool(normal_signals))
                    + 3 * len(auditable_recoveries & set(plan_positive))
                    - 3 * len(unsupported_geoplan)
                )
                focused.append(
                    {
                        **base,
                        "case_type": "A_focused_ground_truth_phrase",
                        "selection_score": float(score),
                        "selection_reasons": [
                            "Ground Truth contains one or two explicit positive "
                            "pathology phrases",
                            "GeoPlan recovery is visible in both the saved states "
                            "and the generated report wording",
                            "GeoPlan does not increase unsupported positives",
                        ],
                    }
                )
            if len(target_pathologies) >= 3 and len(groups) >= 2:
                score = (
                    20 * len(auditable_recoveries)
                    + 10 * len(recoveries - auditable_recoveries)
                    + 6 * gain
                    + 5 * len(groups)
                    + 3 * len(auditable_recoveries & set(plan_positive))
                    - 3 * len(unsupported_geoplan)
                )
                multi.append(
                    {
                        **base,
                        "case_type": "B_multi_finding_ground_truth_phrase",
                        "selection_score": float(score),
                        "selection_reasons": [
                            "Ground Truth contains at least three explicit "
                            "pathology phrases across multiple clinical groups",
                            "GeoPlan recovery is visible in both the saved states "
                            "and the generated report wording",
                            "GeoPlan does not increase unsupported positives",
                        ],
                    }
                )
        else:
            if not recoveries:
                exclusion_counts["no_geoplan_recovery"] += 1
            elif not auditable_recoveries:
                exclusion_counts["recovery_not_visible_in_report_text"] += 1
            if gain <= 0:
                exclusion_counts["no_confirmed_true_positive_gain"] += 1
            if unsupported_increase > 0:
                exclusion_counts["unsupported_positives_increased"] += 1
    ranked_focused = stable_rank(focused)
    ranked_multi = stable_rank(multi)
    selected = []
    if ranked_focused:
        selected.append(ranked_focused[0])
    if ranked_multi:
        selected.append(ranked_multi[0])
    return selected, {
        "eligible_focused": len(focused),
        "eligible_multi_finding": len(multi),
        "selected_count": len(selected),
        "exclusion_reason_counts": dict(exclusion_counts),
        "selection_order": [
            "A_focused_ground_truth_phrase",
            "B_multi_finding_ground_truth_phrase",
        ],
        "ground_truth_rule": (
            "explicit positive phrase in reference report AND positive state "
            "in its saved CheXbert reference cache"
        ),
    }


def write_ground_truth_first_outputs(
    output_dir: Path,
    selected: Sequence[Mapping[str, Any]],
    audit: Mapping[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "selected_cases.json").write_text(
        json.dumps(list(selected), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    sections = []
    for index, case in enumerate(selected, start=1):
        sections.append(
            "\n".join(
                [
                    f"# Case {index}: {case['study_id']} ({case['case_type']})",
                    "",
                    f"- manifest_index: {case['manifest_index']}",
                    f"- image_id: {case['image_id']}",
                    "- Ground Truth confirmed labels: "
                    + ", ".join(case["ground_truth_confirmed_labels"]),
                    "- Backbone omissions: "
                    + ", ".join(case["backbone_omissions"]),
                    "- GeoPlan recoveries: "
                    + ", ".join(case["geoplan_recoveries"]),
                    "",
                    "## Ground Truth",
                    "",
                    str(case["ground_truth_report"]),
                    "",
                    "## Backbone",
                    "",
                    str(case["backbone_report"]),
                    "",
                    "## GeoPlan",
                    "",
                    str(case["geoplan_report"]),
                    "",
                    "## Clinical plan",
                    "",
                    str(case["clinical_plan_text"] or "(empty)"),
                    "",
                    "> requires_manual_image_review: true",
                ]
            )
        )
    (output_dir / "selected_cases.md").write_text(
        "\n\n---\n\n".join(sections) + ("\n" if sections else ""),
        encoding="utf-8",
    )
    (output_dir / "selection_audit.json").write_text(
        json.dumps(dict(audit), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_ground_truth_first_selection(args: argparse.Namespace) -> int:
    backbone, backbone_meta = load_predictions(args.backbone_preds)
    geoplan, geoplan_meta = load_predictions(args.geoplan_preds)
    for role, records in (("backbone", backbone), ("GeoPlan", geoplan)):
        mismatched = [
            record.study_id
            for record in records
            if record.split and record.split.lower() != args.split.lower()
        ]
        if mismatched:
            raise SelectionError(
                f"{role} records declare a split different from "
                f"--split={args.split!r}: {mismatched[:8]}"
            )
    backbone_sidecar = (
        Path(args.backbone_label_cache)
        if args.backbone_label_cache
        else _auto_sidecar(args.backbone_preds)
    )
    geoplan_sidecar = (
        Path(args.geoplan_label_cache)
        if args.geoplan_label_cache
        else _auto_sidecar(args.geoplan_preds)
    )
    if backbone_sidecar is None or geoplan_sidecar is None:
        raise SelectionError(
            "Ground-truth-first mode requires the two matching CheXbert "
            "sidecars. Put each .chexbert_states.npz beside its JSONL or pass "
            "--backbone-label-cache and --geoplan-label-cache."
        )
    backbone_sidecar_meta = attach_positional_sidecar(
        backbone, backbone_sidecar, role="backbone"
    )
    geoplan_sidecar_meta = attach_positional_sidecar(
        geoplan, geoplan_sidecar, role="geoplan"
    )
    pairs, pair_audit = align_prediction_pair(backbone, geoplan)
    selected, selection_audit = select_ground_truth_first_cases(pairs)
    audit = {
        "schema": "geoplan_ground_truth_first_two_case_selection_v1",
        "backbone_predictions": backbone_meta,
        "geoplan_predictions": geoplan_meta,
        "backbone_label_sidecar": backbone_sidecar_meta,
        "geoplan_label_sidecar": geoplan_sidecar_meta,
        "pair_alignment": pair_audit,
        "selection": selection_audit,
        "split": args.split,
        "test_accessed": args.split.lower() == "test",
        "requires_manual_image_review": True,
    }
    output_dir = Path(args.output_dir)
    write_ground_truth_first_outputs(output_dir, selected, audit)
    if len(selected) != 2:
        raise SelectionError(
            f"Ground-truth-first screening found {len(selected)} of the required "
            f"2 complementary cases. Review {output_dir / 'selection_audit.json'} "
            "before adjusting the explicit eligibility rules."
        )
    print(
        f"[OK] Ground-truth-first screening selected exactly 2 cases from "
        f"{len(pairs)} paired reports."
    )
    for case in selected:
        print(
            f"  - {case['case_type']}: study_id={case['study_id']} "
            f"manifest_index={case['manifest_index']}"
        )
    print(f"[OK] wrote {output_dir.resolve()}")
    return 0


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)) or value is None:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def write_candidate_csv(path: Path, candidates: Sequence[Mapping[str, Any]]) -> None:
    required = [
        "case_type",
        "selection_score",
        "study_id",
        "subject_id",
        "row_index",
        "dicom_ids",
        "image_paths",
        "gt_positive_observations",
        "gt_active_groups",
        "backbone_omissions",
        "geoplan_recoveries",
        "unsupported_backbone_findings",
        "unsupported_geoplan_findings",
        "normal_template_matches",
        "no_finding_conflict_backbone",
        "no_finding_conflict_geoplan",
        "plan_target_alignment",
        "selection_reasons",
        "requires_manual_review",
    ]
    fields = list(required)
    for candidate in candidates:
        for key in candidate:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for candidate in candidates:
            writer.writerow({key: _csv_value(candidate.get(key)) for key in fields})


def _selected_case(candidate: Mapping[str, Any]) -> dict[str, Any]:
    # Keep the complete audit row in addition to the required selected-case
    # contract, so the recommended case can be manually reviewed without
    # reopening the CSV.
    return dict(candidate)


def _readable_case(candidate: Mapping[str, Any]) -> str:
    def rendered(value: Any) -> str:
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
        return "null" if value is None else str(value)

    sections = [
        f"CASE {candidate['case_type']} — score={candidate['selection_score']}",
        "Stable identifiers",
        rendered(
            {
                "study_id": candidate["study_id"],
                "subject_id": candidate["subject_id"],
                "dicom_ids": candidate["dicom_ids"],
                "row_index": candidate["row_index"],
            }
        ),
        "Image paths",
        rendered(candidate["image_paths"]),
        "Ground-truth report (verbatim source field/file)",
        rendered(candidate["ground_truth_report_full"]),
        "Ground-truth findings (only when explicitly available)",
        rendered(candidate["ground_truth_findings"]),
        "Matched backbone report",
        rendered(candidate["backbone_report"]),
        "GeoPlan report",
        rendered(candidate["geoplan_report"]),
        "Ground-truth positives",
        rendered(candidate["gt_positive_observations"]),
        "Backbone missed / GeoPlan recovered",
        rendered(
            {
                "backbone_omissions": candidate["backbone_omissions"],
                "geoplan_recoveries": candidate["geoplan_recoveries"],
                "unsupported_backbone": candidate["unsupported_backbone_findings"],
                "unsupported_geoplan": candidate["unsupported_geoplan_findings"],
            }
        ),
        "Global/group/observation plan states",
        rendered(
            {
                "global_state": candidate["global_state"],
                "group_states": candidate["group_states"],
                "observation_states": candidate["observation_states"],
                "selected_groups": candidate["selected_groups"],
                "selected_observations": candidate["selected_observations"],
            }
        ),
        "Readable plan",
        rendered(candidate["readable_plan"]),
        "No Finding",
        rendered(
            {
                "plan_state": candidate["no_finding_state"],
                "gt_state": candidate["gt_no_finding_state"],
                "backbone_state": candidate["backbone_no_finding_state"],
                "geoplan_state": candidate["geoplan_no_finding_state"],
                "backbone_conflict": candidate["no_finding_conflict_backbone"],
                "geoplan_conflict": candidate["no_finding_conflict_geoplan"],
                "backbone_label_conflict": candidate[
                    "no_finding_label_conflict_backbone"
                ],
                "geoplan_label_conflict": candidate[
                    "no_finding_label_conflict_geoplan"
                ],
                "backbone_statement_conflict": candidate[
                    "no_finding_statement_conflict_backbone"
                ],
                "geoplan_statement_conflict": candidate[
                    "no_finding_statement_conflict_geoplan"
                ],
            }
        ),
        "Gate value(s)",
        rendered(
            {
                "scalar": candidate["gate_value"],
                "per_condition": candidate.get("gate_values", {}),
            }
        ),
        "Why selected",
        rendered(candidate["selection_reasons"]),
        "requires_manual_review: true",
    ]
    return "\n\n".join(sections)


def write_outputs(
    output_dir: Path,
    case_a: Sequence[dict[str, Any]],
    case_b: Sequence[dict[str, Any]],
    audit: Mapping[str, Any],
    schema_report: Mapping[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_candidate_csv(output_dir / "case_a_candidates.csv", case_a)
    write_candidate_csv(output_dir / "case_b_candidates.csv", case_b)
    selected = []
    if case_a:
        selected.append(_selected_case(case_a[0]))
    if case_b:
        selected.append(_selected_case(case_b[0]))
    (output_dir / "selected_cases.json").write_text(
        json.dumps(selected, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    readable = "\n\n" + "=" * 88 + "\n\n"
    (output_dir / "selected_cases_readable.txt").write_text(
        readable.join(
            _readable_case(candidate)
            for candidate in ([case_a[0]] if case_a else [])
            + ([case_b[0]] if case_b else [])
        )
        + ("\n" if selected else "No eligible candidates. Review selection_audit.json.\n"),
        encoding="utf-8",
    )
    (output_dir / "selection_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "schema_report.json").write_text(
        json.dumps(schema_report, indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def _print_input_report(
    args: argparse.Namespace,
    manifest_meta: Mapping[str, Any],
    backbone_meta: Mapping[str, Any],
    geoplan_meta: Mapping[str, Any],
    backbone_label_meta: Mapping[str, Any] | None,
    geoplan_label_meta: Mapping[str, Any] | None,
    consolidated_label_meta: Mapping[str, Any] | None,
    plan_meta: Mapping[str, Any],
    alignment: Mapping[str, Any],
) -> None:
    print("=== Case-study selection input audit ===")
    for label, value in (
        ("manifest", args.manifest),
        ("annotation", args.annotation),
        ("backbone_preds", args.backbone_preds),
        ("geoplan_preds", args.geoplan_preds),
        ("plan_dump", args.plan_dump),
        ("label_cache", args.label_cache),
        ("backbone_label_cache", args.backbone_label_cache),
        ("geoplan_label_cache", args.geoplan_label_cache),
        ("reports_root", args.reports_root),
        ("images_root", args.images_root),
        ("output_dir", args.output_dir),
    ):
        print(f"{label}: {value}")
    print(f"split: {args.split}")
    print(
        f"manifest rows: {manifest_meta['input_rows']} | "
        f"unique studies: {manifest_meta['unique_studies']} | "
        f"test split rows: {manifest_meta['test_split_count']}"
    )
    print(f"manifest fields: {manifest_meta['detected_fields']}")
    print(
        f"backbone records: {backbone_meta['records']} | "
        f"fields: {backbone_meta['detected_fields']}"
    )
    print(
        f"GeoPlan records: {geoplan_meta['records']} | "
        f"fields: {geoplan_meta['detected_fields']}"
    )
    for label, metadata in (
        ("backbone label cache", backbone_label_meta),
        ("GeoPlan label cache", geoplan_label_meta),
        ("consolidated label cache", consolidated_label_meta),
    ):
        if metadata is not None:
            print(
                f"{label} records: {metadata.get('records')} | "
                f"fields: {metadata.get('detected_fields')}"
            )
    if plan_meta.get("path"):
        print(
            f"plan dump records: {plan_meta.get('records')} | "
            f"fields: {plan_meta.get('detected_fields')}"
        )
    print(f"join key: {alignment['join_key']}")
    print(f"successfully aligned: {alignment['aligned_records']}")
    print(f"unmatched: {len(alignment['unmatched_records'])}")
    for item in alignment["unmatched_records"][:20]:
        print(f"  - {item['key']}: {item['reason']}")
    if len(alignment["unmatched_records"]) > 20:
        print("  ... full list is saved in selection_audit.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Select two cases by screening Ground Truth report phrases first. "
            "Pass --manifest only for the advanced manifest-driven workflow."
        )
    )
    parser.add_argument(
        "--manifest",
        help=(
            "Optional advanced-mode manifest. Omit it when paired JSONL files "
            "already contain study_id, reference, and image_id."
        ),
    )
    parser.add_argument(
        "--annotation",
        help="Source annotation required when --manifest is a indices manifest.",
    )
    parser.add_argument("--backbone-preds", required=True)
    parser.add_argument("--geoplan-preds", required=True)
    parser.add_argument("--plan-dump")
    parser.add_argument(
        "--label-cache",
        help="Consolidated keyed cache/directory; not an unkeyed positional NPZ.",
    )
    parser.add_argument("--backbone-label-cache")
    parser.add_argument("--geoplan-label-cache")
    parser.add_argument("--reports-root")
    parser.add_argument("--images-root")
    parser.add_argument("--split", default="val")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs" / "case_study_candidates"),
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--chexbert-checkpoint")
    parser.add_argument("--bert-path")
    parser.add_argument(
        "--label-device", default="cuda", choices=("cuda", "cpu")
    )
    parser.add_argument("--label-batch-size", type=int, default=16)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.label_batch_size < 1:
        parser.error("--label-batch-size must be positive")
    if args.manifest is None:
        if args.annotation or args.reports_root or args.images_root:
            parser.error(
                "--annotation/--reports-root/--images-root belong to advanced "
                "manifest mode. Omit them when paired JSONL records already "
                "contain reference and image_id."
            )
        return run_ground_truth_first_selection(args)
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file() and args.annotation and Path(args.annotation).is_file():
        raise SelectionError(
            f"--manifest does not exist: {manifest_path}. The released clean "
            "repository has no locked test manifest. To inspect/select the full "
            "annotation test split, pass the annotation path as --manifest and "
            "omit --annotation."
        )
    output_dir = Path(args.output_dir)
    studies, manifest_meta = load_studies(
        args.manifest,
        split=args.split,
        annotation_path=args.annotation,
        reports_root=args.reports_root,
        images_root=args.images_root,
    )
    backbone, backbone_meta = load_predictions(args.backbone_preds)
    geoplan, geoplan_meta = load_predictions(args.geoplan_preds)

    backbone_sidecar = (
        Path(args.backbone_label_cache)
        if args.backbone_label_cache
        else _auto_sidecar(args.backbone_preds)
    )
    geoplan_sidecar = (
        Path(args.geoplan_label_cache)
        if args.geoplan_label_cache
        else _auto_sidecar(args.geoplan_preds)
    )
    backbone_label_meta: dict[str, Any] | None = None
    geoplan_label_meta: dict[str, Any] | None = None
    if backbone_sidecar is not None:
        backbone_label_meta = attach_positional_sidecar(
            backbone, backbone_sidecar, role="backbone"
        )
    if geoplan_sidecar is not None:
        geoplan_label_meta = attach_positional_sidecar(
            geoplan, geoplan_sidecar, role="geoplan"
        )

    consolidated: dict[str, dict[str, list[int]]] = {}
    consolidated_label_meta: dict[str, Any] | None = None
    if args.label_cache:
        label_path = Path(args.label_cache)
        if label_path.is_dir():
            # Directory mode finds the exact repository sidecar names.
            if backbone_sidecar is None:
                candidate = label_path / (
                    Path(args.backbone_preds).stem + ".chexbert_states.npz"
                )
                if candidate.is_file():
                    backbone_sidecar = candidate
                    backbone_label_meta = attach_positional_sidecar(
                        backbone, candidate, role="backbone"
                    )
            if geoplan_sidecar is None:
                candidate = label_path / (
                    Path(args.geoplan_preds).stem + ".chexbert_states.npz"
                )
                if candidate.is_file():
                    geoplan_sidecar = candidate
                    geoplan_label_meta = attach_positional_sidecar(
                        geoplan, candidate, role="geoplan"
                    )
        else:
            consolidated = _load_consolidated_cache(label_path)
            consolidated_label_meta = {
                "path": str(label_path.resolve()),
                "records": len(consolidated),
                "detected_fields": sorted(
                    {
                        role
                        for values in consolidated.values()
                        for role in values
                    }
                ),
                "binding": "keyed by study_id",
            }

    plans: list[PlanRecord] = []
    plan_meta: dict[str, Any] = {"records": 0}
    if args.plan_dump:
        plans, plan_meta = load_plan_dump(args.plan_dump)
    else:
        plans, plan_meta = embedded_prediction_plans(geoplan)

    aligned_raw, alignment_audit = align_sources(
        studies, backbone, geoplan, split=args.split
    )
    _print_input_report(
        args,
        manifest_meta,
        backbone_meta,
        geoplan_meta,
        backbone_label_meta,
        geoplan_label_meta,
        consolidated_label_meta,
        plan_meta,
        alignment_audit,
    )

    default_checkpoint = PROJECT_ROOT / "external_assets/chexbert/chexbert.pth"
    default_bert = PROJECT_ROOT / "external_assets/bert-base-uncased"
    checkpoint = (
        Path(args.chexbert_checkpoint)
        if args.chexbert_checkpoint
        else (default_checkpoint if default_checkpoint.is_file() else None)
    )
    bert_path = (
        Path(args.bert_path)
        if args.bert_path
        else (default_bert if default_bert.is_dir() else None)
    )
    cases, state_audit = resolve_clinical_states(
        aligned_raw,
        consolidated_cache=consolidated,
        chexbert_checkpoint=checkpoint,
        bert_path=bert_path,
        label_device=args.label_device,
        label_batch_size=args.label_batch_size,
        inspect_only=args.inspect_only,
    )
    plan_alignment: dict[str, Any] = {
        "plan_records": 0,
        "plan_aligned": 0,
        "plan_unmatched": [],
    }
    if plans and not args.inspect_only:
        plan_alignment = attach_plans(cases, plans)

    schema_report = {
        "repository_schema": {
            "conditions_in_order": list(CHEXPERT_LABELS),
            "clinical_groups_in_order": {
                group: [CHEXPERT_LABELS[index] for index in indices]
                for group, indices in CLINICAL_GROUPS.items()
            },
            "no_finding_index": NO_FINDING_INDEX,
            "no_finding_is_abnormal_anchor": False,
            "state_names": STATE_NAMES,
            "global_state_names": GLOBAL_STATE_NAMES,
            "group_state_names": GROUP_STATE_NAMES,
            "readable_renderer": "geoplan_mllm.grounded_core.readable_audit_plan",
            "report_normalization": REPORT_NORMALIZATION_PROMPTMRG,
        },
        "inputs": {
            "manifest": manifest_meta,
            "backbone_predictions": backbone_meta,
            "geoplan_predictions": geoplan_meta,
            "plan_dump": plan_meta,
            "backbone_label_sidecar": backbone_label_meta,
            "geoplan_label_sidecar": geoplan_label_meta,
            "consolidated_label_cache": consolidated_label_meta,
        },
        "join": alignment_audit,
        "existing_export_limitations": [
            "main_eval GeoPlan JSONL does not persist audit_plan or active_condition_mask",
            "main_eval GeoPlan JSONL does not persist condition_state_ids",
            "main_eval GeoPlan JSONL does not persist group state predictions",
            "the release has no exported scalar predicted global_state in current artifacts",
            "gate_strength is internal and is not persisted by main_eval",
            "main_eval records omit subject_id, image_id, and image_path",
            "CheXbert NPZ sidecars contain no identifiers and must remain "
            "bound to their prediction file",
        ],
    }
    base_audit: dict[str, Any] = {
        "schema": "geoplan_case_study_selection_audit_v1",
        "seed": args.seed,
        "deterministic_tie_break": "selection_score descending, study_id ascending",
        "split": args.split,
        "requires_manual_review": True,
        "alignment": alignment_audit,
        "clinical_states": state_audit,
        "plan_alignment": plan_alignment,
        "score_formulas": {
            "case_a": (
                "10*recovered + 4*normal_template + 4*backbone_nf_conflict + "
                "3*single_gt + 2*single_omission + 2*preferred_target + "
                "4*available_plan_alignment"
            ),
            "case_b": (
                "8*geoplan_only_recovery + 3*(groups-1) + 2*(misses-1) + "
                "3*zero_unsupported - 4*unsupported_geoplan - "
                "2*unsupported_increase + 3*preferred_group_combo + "
                "4*available_plan_alignment + backbone_nf_conflict"
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.inspect_only:
        (output_dir / "schema_report.json").write_text(
            json.dumps(schema_report, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        (output_dir / "selection_audit.json").write_text(
            json.dumps(base_audit, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        print("[OK] inspect-only completed; no case candidates were selected.")
        return 0

    case_a, case_b, selection_audit = select_candidates(cases, args.top_k)
    base_audit["selection"] = selection_audit
    base_audit["recommended_top_1"] = {
        "case_a": case_a[0]["study_id"] if case_a else None,
        "case_b": case_b[0]["study_id"] if case_b else None,
    }
    write_outputs(output_dir, case_a, case_b, base_audit, schema_report)
    print(
        f"[OK] wrote Case A={len(case_a)} and Case B={len(case_b)} candidates "
        f"to {output_dir.resolve()}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (SelectionError, FileNotFoundError, ValueError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        raise SystemExit(2)
