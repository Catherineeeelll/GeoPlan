"""Versioned report normalization shared by training and evaluation datasets."""

from __future__ import annotations

import re


REPORT_NORMALIZATION_WHITESPACE = "whitespace_v1"
REPORT_NORMALIZATION_PROMPTMRG = "promptmrg_mimic_clean_report_v1"
REPORT_NORMALIZATION_PROTOCOLS = (
    REPORT_NORMALIZATION_WHITESPACE,
    REPORT_NORMALIZATION_PROMPTMRG,
)


def normalize_whitespace(text: str) -> str:
    return " ".join(str(text or "").split())


def clean_promptmrg_mimic_report(text: str) -> str:
    """Reproduce PromptMRG's MIMIC-CXR ``clean_report`` transformation.

    Keeping this dependency-free makes the exact same function usable by data
    audits on machines that do not have torch or the full MIMIC-CXR dataset.
    """

    report = str(text or "").replace("\n", " ")
    # These ordered substitutions mirror PromptMRG's report_cleaner. Repeating
    # the replacements is intentional: the upstream implementation does so to
    # collapse long runs without a regular expression.
    for _ in range(7):
        report = report.replace("__", "_")
    for _ in range(6):
        report = report.replace("  ", " ")
    for _ in range(8):
        report = report.replace("..", ".")
    report = report.replace("1. ", "")
    for number in (2, 3, 4, 5):
        report = report.replace(f". {number}. ", ". ")
    for number in (2, 3, 4, 5):
        report = report.replace(f" {number}. ", ". ")

    cleaned_sentences: list[str] = []
    for sentence in report.strip().lower().split(". "):
        sentence = (
            sentence.replace('"', "")
            .replace("/", "")
            .replace("\\", "")
            .replace("'", "")
        )
        sentence = re.sub(r"[.,?;*!%^&_+():\-\[\]{}]", "", sentence)
        sentence = normalize_whitespace(sentence)
        if sentence:
            cleaned_sentences.append(sentence)
    if not cleaned_sentences:
        return ""
    return " . ".join(cleaned_sentences) + " ."


def normalize_report(text: str, protocol: str = REPORT_NORMALIZATION_WHITESPACE) -> str:
    if protocol == REPORT_NORMALIZATION_WHITESPACE:
        return normalize_whitespace(text)
    if protocol == REPORT_NORMALIZATION_PROMPTMRG:
        return clean_promptmrg_mimic_report(text)
    raise ValueError(
        f"Unknown report normalization protocol {protocol!r}; "
        f"expected one of {REPORT_NORMALIZATION_PROTOCOLS}"
    )
