"""Reference-aware validation ceilings and controls.

Nothing in this module is imported by formal inference. Attention and
reference-derived text remain analysis artifacts, never model outputs.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .evaluation.clinical_metrics import compute_chexbert_metrics_from_states
from .evaluation.metrics import compute_nlg_metrics
from .plan_schema import CHEXPERT_LABELS, NO_FINDING_INDEX


CONDITION_PHRASES: Mapping[str, Sequence[str]] = {
    "ENLARGED_CARDIOMEDIASTINUM": (
        "enlarged cardiomediastinal silhouette",
        "widened mediastinum",
    ),
    "CARDIOMEGALY": (
        "cardiomegaly",
        "cardiac enlargement",
        "enlarged cardiac silhouette",
        "heart is enlarged",
    ),
    "LUNG_OPACITY": (
        "lung opacity",
        "lung opacities",
        "pulmonary opacity",
        "airspace opacity",
        "opacification",
        "infiltrate",
    ),
    "LUNG_LESION": (
        "lung lesion",
        "pulmonary nodule",
        "lung nodule",
        "pulmonary mass",
    ),
    "EDEMA": ("pulmonary edema", "interstitial edema", "vascular congestion"),
    "CONSOLIDATION": ("consolidation", "airspace disease"),
    "PNEUMONIA": ("pneumonia", "infectious infiltrate"),
    "ATELECTASIS": ("atelectasis", "atelectatic"),
    "PNEUMOTHORAX": ("pneumothorax",),
    "PLEURAL_EFFUSION": ("pleural effusion", "pleural effusions"),
    "PLEURAL_OTHER": ("pleural thickening", "pleural abnormality"),
    "FRACTURE": ("fracture", "fractures"),
    "SUPPORT_DEVICES": (
        "support device",
        "chest tube",
        "endotracheal tube",
        "enteric tube",
        "central venous catheter",
        "picc line",
        "pacemaker",
    ),
}
NEGATION_WORDS = {"no", "not", "without", "absent", "negative", "neither"}


def label_alignment_audit(
    planner_targets: np.ndarray,
    reference_states: np.ndarray,
    *,
    minimum_cell_agreement: float = 0.95,
) -> dict[str, Any]:
    """Audit label-source agreement without pretending the sources are identical.

    Planner targets are the registered four-state annotation labels, whereas
    reference states are independently re-extracted from report text by
    CheXbert.  Manifest order must agree, but a small semantic disagreement is
    expected and must be reported rather than treated as an ordering failure.
    """

    planner = np.asarray(planner_targets, dtype=bool)
    reference = np.asarray(reference_states)[:, :13] == 1
    if planner.shape != reference.shape or planner.ndim != 2 or planner.shape[1] != 13:
        raise ValueError("Label alignment requires planner/reference arrays [N,13]")
    mismatch = planner != reference
    agreement = float(1.0 - mismatch.mean())
    result = {
        "schema": "geoplan_label_source_alignment_v1",
        "planner_label_source": "promptmrg_registered_four_state_annotation",
        "reference_label_source": "chexbert_reextracted_reference_report",
        "sources_expected_identical": False,
        "cell_agreement": agreement,
        "cell_mismatch_count": int(mismatch.sum()),
        "row_mismatch_count": int(mismatch.any(axis=1).sum()),
        "planner_positive_count": int(planner.sum()),
        "reference_positive_count": int(reference.sum()),
        "per_condition_mismatch_count": [
            int(value) for value in mismatch.sum(axis=0)
        ],
        "minimum_cell_agreement": float(minimum_cell_agreement),
        "passed": agreement >= float(minimum_cell_agreement),
    }
    if not result["passed"]:
        raise ValueError(
            "Planner/reference label agreement is too low; locked-manifest "
            "ordering or label mapping may differ"
        )
    return result


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip().split()


def _sentences(text: str) -> list[str]:
    return [
        " ".join(part.split()).strip(" .")
        for part in re.split(r"(?<=[.!?])\s+|\n+", str(text))
        if " ".join(part.split()).strip(" .")
    ]


def _positive_phrase(sentence: str, phrase: str) -> bool:
    words = _words(sentence)
    phrase_words = _words(phrase)
    for start in range(max(len(words) - len(phrase_words) + 1, 0)):
        if words[start : start + len(phrase_words)] != phrase_words:
            continue
        if not any(
            word in NEGATION_WORDS for word in words[max(0, start - 6) : start]
        ):
            return True
    return False


def supporting_sentence(reference: str, condition_index: int) -> str | None:
    condition = CHEXPERT_LABELS[int(condition_index)]
    for sentence in _sentences(reference):
        if any(
            _positive_phrase(sentence, phrase)
            for phrase in CONDITION_PHRASES.get(condition, ())
        ):
            return sentence
    return None


def append_unique_sentences(draft: str, additions: Sequence[str]) -> str:
    base = " ".join(str(draft).split()).strip()
    if base and base[-1] not in ".!?":
        base += "."
    seen: set[str] = set()
    clean: list[str] = []
    for addition in additions:
        sentence = " ".join(str(addition).split()).strip(" .")
        key = " ".join(_words(sentence))
        if sentence and key not in seen:
            seen.add(key)
            clean.append(sentence)
    suffix = " ".join(f"{sentence}." for sentence in clean)
    return f"{base} {suffix}".strip() if suffix else base


def supported_text_ceiling(
    *,
    references: Sequence[str],
    parent_predictions: Sequence[str],
    reference_states: np.ndarray,
    parent_states: np.ndarray,
    active_mask: np.ndarray,
    nlg_protocol: str,
    analysis_only: bool,
) -> dict[str, Any]:
    if not analysis_only:
        raise ValueError("Reference-derived ceilings require analysis_only=True")
    reference_states = np.asarray(reference_states)
    parent_states = np.asarray(parent_states)
    active_mask = np.asarray(active_mask, dtype=bool)
    count = len(references)
    if (
        len(parent_predictions) != count
        or reference_states.shape != (count, 14)
        or parent_states.shape != (count, 14)
        or active_mask.shape != (count, NO_FINDING_INDEX)
    ):
        raise ValueError("Ceiling artifacts have inconsistent shapes")
    target = reference_states == 1
    parent_positive = parent_states == 1
    missing_supported = active_mask & target[:, :13] & ~parent_positive[:, :13]
    resolved = np.zeros_like(missing_supported)
    texts: list[str] = []
    for sample_index, (reference, draft) in enumerate(
        zip(references, parent_predictions)
    ):
        additions = []
        for condition_index in np.flatnonzero(missing_supported[sample_index]):
            sentence = supporting_sentence(reference, int(condition_index))
            if sentence is not None:
                resolved[sample_index, condition_index] = True
                additions.append(sentence)
        texts.append(append_unique_sentences(draft, additions))
    projected = parent_states.copy()
    projected[:, :13][resolved] = 1
    clear_normal = resolved.any(axis=1) & target[:, :13].any(axis=1)
    projected[clear_normal, 13] = 0
    unsupported = active_mask & ~target[:, :13]
    return {
        "schema": "geoplan_supported_text_ceiling_v1",
        "analysis_only": True,
        "formal_model_result": False,
        "reference_plan_used": True,
        "plan_positive_count": int(active_mask.sum()),
        "plan_supported_count": int((active_mask & target[:, :13]).sum()),
        "unsupported_positive_count": int(unsupported.sum()),
        "unsupported_positive_rate": float(
            unsupported.sum() / max(active_mask.sum(), 1)
        ),
        "supported_missing_count": int(missing_supported.sum()),
        "resolved_reference_sentence_edits": int(resolved.sum()),
        "edited_samples": int(resolved.any(axis=1).sum()),
        **compute_chexbert_metrics_from_states(reference_states, projected),
        **compute_nlg_metrics(
            list(references),
            texts,
            protocol=nlg_protocol,
        ),
        "_texts": texts,
        "_resolved_mask": resolved,
    }
