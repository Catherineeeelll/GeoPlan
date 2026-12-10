#!/usr/bin/env python
"""Select Stage-B planner checkpoints by locked-validation plan metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: str) -> dict[str, Any]:
    resolved = Path(path).resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if payload.get("test_accessed", True):
        raise ValueError(f"Stage-B selection input accessed test: {resolved}")
    if payload.get("schema") != "geoplan_stage_b_export_v1":
        raise ValueError(f"Not a Stage-B planner export: {resolved}")
    metrics = payload.get("plan_metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"Stage-B export lacks plan_metrics: {resolved}")
    payload["_path"] = str(resolved)
    payload["_base"] = str(resolved.parent)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = []
    for candidate_path in args.candidate:
        candidate = _load(candidate_path)
        metrics = candidate["plan_metrics"]
        checkpoint_path = Path(str(candidate["checkpoint"]))
        if not checkpoint_path.is_absolute():
            checkpoint_path = Path(candidate["_base"]) / checkpoint_path
        checkpoint = str(checkpoint_path.resolve())
        samples_seen = int(
            candidate.get("provenance", {})
            .get("checkpoint", {})
            .get("samples_seen", -1)
        )
        rows.append(
            {
                "metrics": candidate["_path"],
                "checkpoint": checkpoint,
                "samples_seen": samples_seen,
                "observation_macro_f1": float(
                    metrics["plan_observation_macro_f1"]
                ),
                "group_macro_f1": float(metrics["plan_group_macro_f1"]),
                "global_macro_f1": float(metrics["plan_global_macro_f1"]),
                "hierarchy_consistency": float(
                    metrics["plan_hierarchy_consistency"]
                ),
            }
        )
    selected = max(
        rows,
        key=lambda row: (
            row["observation_macro_f1"],
            row["hierarchy_consistency"],
            row["group_macro_f1"],
            row["global_macro_f1"],
            -row["samples_seen"],
        ),
    )
    result = {
        "schema": "geoplan_stage_b_locked_validation_selection_v1",
        "test_accessed": False,
        "selection_rule": (
            "max_observation_macro_f1_then_hierarchy_consistency_"
            "then_group_macro_f1_then_global_macro_f1_then_fewer_samples"
        ),
        "rows": rows,
        "selected": selected,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output.with_suffix(".checkpoint.txt").write_text(
        selected["checkpoint"] + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
