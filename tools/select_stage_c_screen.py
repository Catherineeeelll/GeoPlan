#!/usr/bin/env python
"""Pre-register a cheap val128 screen for a single full-val Stage-C run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


NLG_KEYS = ("BLEU_1", "BLEU_4", "METEOR", "ROUGE_L")


def _load(path: str) -> dict[str, Any]:
    resolved = Path(path).resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if payload.get("test_accessed", True):
        raise ValueError(f"Screen input accessed test: {resolved}")
    if int(payload.get("num_examples", -1)) != 128:
        raise ValueError(f"Screen requires exactly val128: {resolved}")
    payload["_path"] = str(resolved)
    return payload


def _checkpoint(metrics: dict[str, Any]) -> str:
    path = metrics.get("checkpoint")
    if path:
        checkpoint_path = Path(str(path))
        if not checkpoint_path.is_absolute():
            checkpoint_path = Path(metrics["_path"]).parent / checkpoint_path
        return str(checkpoint_path.resolve())
    checkpoint = metrics.get("provenance", {}).get("checkpoint", {})
    path = checkpoint.get("path")
    if not path:
        raise ValueError(f"Metrics lack checkpoint provenance: {metrics['_path']}")
    return str(path)


def _row(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    n = int(candidate["num_examples"])
    deltas = {
        key: float(candidate[key]) - float(baseline[key])
        for key in ("ce_f1", *NLG_KEYS, "unique_report_ratio")
    }
    strict = (
        deltas["ce_f1"] >= 0.0
        and not all(deltas[key] < 0.0 for key in NLG_KEYS)
        and float(candidate.get("unsupported_positive_rate", 1.0)) <= 0.35
        and float(candidate.get("report_nf_c", 1.0))
        <= float(baseline.get("report_nf_c", 0.0))
        and float(candidate["unique_report_ratio"])
        >= float(baseline["unique_report_ratio"])
        and float(candidate["top_template_ratio"])
        <= float(baseline["top_template_ratio"])
        and float(candidate["early_eos_rate"])
        <= float(baseline["early_eos_rate"])
        and float(candidate["mean_report_words"])
        >= 0.95 * float(baseline["mean_report_words"])
    )
    # The relaxed rule is used only to decide which single checkpoint deserves
    # complete validation. One report is 1/128, so tolerate exactly one-report
    # diversity quantization here. The complete-validation gate stays strict.
    relaxed = (
        deltas["ce_f1"] >= 0.0
        and not all(deltas[key] < 0.0 for key in NLG_KEYS)
        and float(candidate.get("unsupported_positive_rate", 1.0)) <= 0.35
        and float(candidate.get("report_nf_c", 1.0))
        <= float(baseline.get("report_nf_c", 0.0))
        and float(candidate["unique_report_ratio"])
        >= float(baseline["unique_report_ratio"]) - 1.0 / n
        and float(candidate["top_template_ratio"])
        <= float(baseline["top_template_ratio"]) + 1.0 / n
        and float(candidate["early_eos_rate"])
        <= float(baseline["early_eos_rate"])
        and float(candidate["mean_report_words"])
        >= 0.95 * float(baseline["mean_report_words"])
    )
    return {
        "metrics": candidate["_path"],
        "checkpoint": _checkpoint(candidate),
        "samples_seen": int(
            candidate.get("provenance", {}).get("checkpoint", {}).get(
                "samples_seen", -1
            )
        ),
        "strict_screen_pass": strict,
        "relaxed_screen_pass": relaxed,
        "deltas": deltas,
        "ce_f1": float(candidate["ce_f1"]),
        "nlg_delta_sum": sum(deltas[key] for key in NLG_KEYS),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    baseline = _load(args.baseline)
    rows = [_row(_load(path), baseline) for path in args.candidate]
    strict = [row for row in rows if row["strict_screen_pass"]]
    relaxed = [row for row in rows if row["relaxed_screen_pass"]]
    pool = strict or relaxed or rows
    tier = "strict" if strict else "one_report_relaxed" if relaxed else "fallback"
    # Fixed lexicographic rule: clinical F1 first, then aggregate NLG change,
    # then fewer updates. This is declared before seeing the new results.
    selected = max(
        pool,
        key=lambda row: (
            row["ce_f1"],
            row["nlg_delta_sum"],
            -row["samples_seen"],
        ),
    )
    result = {
        "schema": "geoplan_stage_c_validation_screen_v1",
        "analysis_only": True,
        "formal_model_result": False,
        "test_accessed": False,
        "selection_tier": tier,
        "selection_rule": (
            "strict_gate_then_one_report_quantization_then_fallback;"
            "max_ce_f1_then_nlg_sum_then_fewer_samples"
        ),
        "baseline": str(Path(args.baseline).resolve()),
        "selected_metrics": selected["metrics"],
        "selected_checkpoint": selected["checkpoint"],
        "rows": rows,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
