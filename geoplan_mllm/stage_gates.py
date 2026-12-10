"""Fail-closed Stage A/B/C research gates."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .plan_schema import CHEXPERT_LABELS


NLG_KEYS = ("BLEU_1", "BLEU_4", "METEOR", "ROUGE_L")


def value(metrics: Mapping[str, Any], key: str) -> float:
    aliases = {
        "ce_precision": ("ce_precision", "ce_example_precision"),
        "ce_recall": ("ce_recall", "ce_example_recall"),
        "ce_f1": ("ce_f1", "ce_example_f1"),
    }.get(key, (key,))
    for alias in aliases:
        if alias in metrics:
            return float(metrics[alias])
    raise KeyError(f"Required metric {key!r} is missing")


def _diversity_checks(
    metrics: Mapping[str, Any], settings: Mapping[str, Any]
) -> list[str]:
    failures = []
    if value(metrics, "unique_report_ratio") < float(
        settings["unique_report_ratio_floor"]
    ):
        failures.append("unique_report_ratio")
    if value(metrics, "top_template_ratio") > float(
        settings["top_template_ratio_ceiling"]
    ):
        failures.append("top_template_ratio")
    if value(metrics, "mean_report_words") < float(
        settings["mean_report_words_floor"]
    ):
        failures.append("mean_report_words")
    if value(metrics, "early_eos_rate") > float(
        settings["early_eos_rate_ceiling"]
    ):
        failures.append("early_eos_rate")
    return failures


def stage_a_gate(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    settings: Mapping[str, Any],
    *,
    preflight: bool,
) -> dict[str, Any]:
    failures = _diversity_checks(candidate, settings)
    nlg_deltas = {
        key: value(candidate, key) - value(baseline, key) for key in NLG_KEYS
    }
    if all(delta < 0.0 for delta in nlg_deltas.values()):
        failures.append("all_nlg_metrics_declined")
    if value(candidate, "ce_f1") < value(baseline, "ce_f1") - (
        0.01 if preflight else 0.005
    ):
        failures.append("ce_f1_preservation")
    if value(candidate, "unique_report_ratio") < 0.95 * value(
        baseline, "unique_report_ratio"
    ):
        failures.append("unique_report_ratio_worsened")
    if value(candidate, "top_template_ratio") > max(
        0.10, 1.20 * value(baseline, "top_template_ratio")
    ):
        failures.append("top_template_ratio_worsened")
    if value(candidate, "mean_report_words") < 0.85 * value(
        baseline, "mean_report_words"
    ):
        failures.append("report_length_worsened")
    if value(candidate, "early_eos_rate") > value(
        baseline, "early_eos_rate"
    ) + 0.02:
        failures.append("early_eos_rate_worsened")
    return {
        "gate": "A-preflight" if preflight else "A",
        "passed": not failures,
        "failures": failures,
        "nlg_deltas": nlg_deltas,
        "selection_uses_free_generation": True,
        "teacher_forcing_loss_used_for_selection": False,
    }


def stage_b_gate(
    audit: Mapping[str, Any], settings: Mapping[str, Any]
) -> dict[str, Any]:
    ceiling = audit["predicted_plan_supported_ceiling"]
    shuffle = audit["shuffle_control"]
    failures = []
    checks = {
        "ceiling_example_f1": (
            value(ceiling, "ce_f1"),
            float(settings["ceiling_example_f1_min"]),
            "min",
        ),
        "ceiling_bleu_4": (
            value(ceiling, "BLEU_4"),
            float(settings["ceiling_bleu_4_min"]),
            "min",
        ),
        "ceiling_rouge_l": (
            value(ceiling, "ROUGE_L"),
            float(settings["ceiling_rouge_l_min"]),
            "min",
        ),
        "unsupported_positive_rate": (
            float(ceiling["unsupported_positive_rate"]),
            float(settings["unsupported_positive_rate_maximum"]),
            "max",
        ),
        "shuffle_f1_gap": (
            value(ceiling, "ce_f1") - value(shuffle, "ce_f1"),
            float(settings["shuffle_ceiling_f1_gap_min"]),
            "min",
        ),
    }
    for name, (actual, threshold, direction) in checks.items():
        failed = actual < threshold if direction == "min" else actual > threshold
        if failed:
            failures.append(name)
    grounding = audit.get("patch_grounding", {})
    if not bool(grounding.get("uses_public_patch_tokens", False)):
        failures.append("patch_tokens_not_verified")
    if bool(grounding.get("shared_mean_pooled_vector", True)):
        failures.append("shared_mean_pool_detected")
    if not bool(grounding.get("attention_non_degenerate", False)):
        failures.append("grounding_attention_degenerate")
    if not bool(grounding.get("null_response_verified", False)):
        failures.append("patch_null_control")
    if float(grounding.get("condition_attention_adjacent_l1", 0.0)) < float(
        settings["attention_condition_l1_min"]
    ):
        failures.append("condition_attention_not_distinct")
    planner_audit = audit.get("planner_audit", {})
    if float(
        planner_audit.get(
            "plan_no_finding_authorization_conflict_rate", 1.0
        )
    ) > float(settings["plan_no_finding_authorization_conflict_rate_maximum"]):
        failures.append("plan_no_finding_authorization_conflict_rate")
    floors = planner_audit.get("precision_floors", {})
    for condition in CHEXPERT_LABELS[:13]:
        row = floors.get(condition)
        if row is None or not bool(row.get("passed", False)):
            failures.append(f"precision_floor:{condition}")
    return {
        "gate": "B",
        "passed": not failures,
        "failures": failures,
        "checks": checks,
    }


def stage_c_probe_gate(
    metrics: Mapping[str, Any], settings: Mapping[str, Any]
) -> dict[str, Any]:
    failures = []
    if float(metrics["null_identity_max_abs"]) != 0.0:
        failures.append("null_not_exact_identity")
    if float(metrics["inactive_identity_max_abs"]) != 0.0:
        failures.append("inactive_not_exact_identity")
    if float(metrics["causal_effect_rate"]) <= 0.0:
        failures.append("no_executor_causal_effect")
    if float(metrics["matched_minus_shuffle_target_logprob"]) <= 0.0:
        failures.append("shuffle_negative_control")
    if float(metrics["matched_target_logprob_delta"]) <= 0.0:
        failures.append("no_local_target_logprob_gain")
    if int(metrics.get("local_phrase_tokens", 0)) <= 0:
        failures.append("no_local_phrase_coverage")
    if float(metrics.get("non_target_logprob_delta", float("-inf"))) < float(
        settings["non_target_logprob_tolerance"]
    ):
        failures.append("parent_preservation")
    return {"gate": "C-probe", "passed": not failures, "failures": failures}


def stage_c_generation_gate(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    settings: Mapping[str, Any],
    *,
    final: bool,
) -> dict[str, Any]:
    failures = _diversity_checks(candidate, settings)
    if all(value(candidate, key) < value(baseline, key) for key in NLG_KEYS):
        failures.append("all_nlg_metrics_declined")
    if value(candidate, "ce_f1") < value(baseline, "ce_f1"):
        failures.append("ce_f1_worsened")
    if float(candidate.get("unsupported_positive_rate", 1.0)) > float(
        settings["unsupported_positive_rate_maximum"]
    ):
        failures.append("unsupported_positive_rate")
    if float(candidate.get("report_nf_c", 1.0)) > float(
        baseline.get("report_nf_c", 0.0)
    ):
        failures.append("report_nf_c_worsened")
    if value(candidate, "unique_report_ratio") < value(
        baseline, "unique_report_ratio"
    ):
        failures.append("unique_report_ratio_worsened")
    if value(candidate, "top_template_ratio") > value(
        baseline, "top_template_ratio"
    ):
        failures.append("top_template_ratio_worsened")
    if value(candidate, "early_eos_rate") > value(
        baseline, "early_eos_rate"
    ):
        failures.append("early_eos_rate_worsened")
    if value(candidate, "mean_report_words") < 0.95 * value(
        baseline, "mean_report_words"
    ):
        failures.append("report_length_worsened")
    return {
        "gate": "C-final" if final else "C-512",
        "passed": not failures,
        "failures": failures,
    }
