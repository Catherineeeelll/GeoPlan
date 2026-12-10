#!/usr/bin/env python
"""Select Stage-A checkpoints only from real free-generation joint metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geoplan_mllm.config import load_config
from geoplan_mllm.stage_gates import NLG_KEYS, stage_a_gate, value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="checkpoint_path=metrics_json",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    rows = []
    for item in args.candidate:
        checkpoint_text, separator, metrics_text = item.partition("=")
        if not separator:
            raise ValueError("--candidate must be checkpoint=metrics")
        checkpoint = Path(checkpoint_text).resolve()
        metrics_path = Path(metrics_text).resolve()
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        gate = stage_a_gate(
            metrics, baseline, config["gates"], preflight=False
        )
        relative_gains = [
            (value(metrics, key) - value(baseline, key))
            / max(abs(value(baseline, key)), 0.01)
            for key in ("ce_f1", *NLG_KEYS)
        ]
        diversity_terms = [
            value(metrics, "unique_report_ratio")
            - value(baseline, "unique_report_ratio"),
            value(baseline, "top_template_ratio")
            - value(metrics, "top_template_ratio"),
            value(baseline, "early_eos_rate")
            - value(metrics, "early_eos_rate"),
        ]
        rows.append(
            {
                "checkpoint": str(checkpoint),
                "metrics": str(metrics_path),
                "eligible": bool(gate["passed"]),
                "gate_failures": gate["failures"],
                "joint_free_generation_score": float(
                    sum(relative_gains) + sum(diversity_terms)
                ),
            }
        )
    eligible = [row for row in rows if row["eligible"]]
    if not eligible:
        raise RuntimeError("No Stage-A checkpoint passed free-generation gates")
    selected = max(eligible, key=lambda row: row["joint_free_generation_score"])
    payload = {
        "schema": "geoplan_stage_a_free_generation_selection_v1",
        "test_accessed": False,
        "teacher_forcing_loss_used_for_selection": False,
        "baseline": str(Path(args.baseline).resolve()),
        "candidates": rows,
        "selected": selected,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output.with_suffix(".checkpoint.txt").write_text(
        selected["checkpoint"] + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
