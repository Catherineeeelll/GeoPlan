#!/usr/bin/env python
"""Compute locked-validation Stage-B ceilings and null/shuffle/oracle controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geoplan_mllm.ceiling_analysis import (
    label_alignment_audit,
    supported_text_ceiling,
)


def jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-jsonl", required=True)
    parser.add_argument("--parent-states", required=True)
    parser.add_argument("--planner-npz", required=True)
    parser.add_argument("--planner-metadata", required=True)
    parser.add_argument("--threshold-policy", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--nlg-protocol",
        default="pycocoevalcap_promptmrg_prediction_only_period_hyphen_v1",
    )
    args = parser.parse_args()
    paths = {
        "parent_jsonl": Path(args.parent_jsonl).resolve(),
        "parent_states": Path(args.parent_states).resolve(),
        "planner_npz": Path(args.planner_npz).resolve(),
        "planner_metadata": Path(args.planner_metadata).resolve(),
        "threshold_policy": Path(args.threshold_policy).resolve(),
    }
    rows = jsonl(paths["parent_jsonl"])
    state_npz = np.load(paths["parent_states"])
    planner_npz = np.load(paths["planner_npz"])
    planner_meta = json.loads(paths["planner_metadata"].read_text(encoding="utf-8"))
    threshold_policy = json.loads(
        paths["threshold_policy"].read_text(encoding="utf-8")
    )
    if planner_meta.get("test_accessed", True):
        raise ValueError("Stage-B ceiling refuses artifacts with test access")
    active = np.asarray(planner_npz["active_mask"], dtype=bool)
    targets = np.asarray(planner_npz["targets"], dtype=bool)
    reference_states = np.asarray(state_npz["reference_states"])
    parent_states = np.asarray(state_npz["prediction_states"])
    if active.shape != targets.shape or active.shape[1] != 13:
        raise ValueError("Planner export must contain active_mask/targets [N,13]")
    threshold_sets = (
        np.asarray(threshold_policy["positive_thresholds"], dtype=float),
        np.asarray(threshold_policy["grounding_thresholds"], dtype=float),
        np.asarray(threshold_policy["reliability_thresholds"], dtype=float),
    )
    if any(values.shape != (13,) for values in threshold_sets):
        raise ValueError("Threshold policy must contain three 13-value vectors")
    recomputed_active = (
        np.asarray(planner_npz["positive_probability"], dtype=float)
        >= threshold_sets[0]
    ) & (
        np.asarray(planner_npz["visual_plan_agreement"], dtype=float)
        >= threshold_sets[1]
    ) & (
        np.asarray(planner_npz["cross_level_support"], dtype=float)
        >= threshold_sets[2]
    )
    enabled = np.asarray(
        threshold_policy.get("enabled_conditions", [True] * 13), dtype=bool
    )
    if enabled.shape != (13,):
        raise ValueError("enabled_conditions must contain 13 values")
    recomputed_active &= enabled
    if not np.array_equal(active, recomputed_active):
        raise ValueError("Saved active mask differs from the frozen threshold policy")
    label_alignment = label_alignment_audit(targets, reference_states)
    expected_indices = planner_meta.get("locked_manifest_indices")
    actual_indices = [row.get("manifest_index") for row in rows]
    if expected_indices != actual_indices:
        raise ValueError("Parent/planner locked manifest order differs")
    references = [str(row["reference"]) for row in rows]
    predictions = [str(row["prediction"]) for row in rows]

    def ceiling(mask: np.ndarray) -> dict:
        result = supported_text_ceiling(
            references=references,
            parent_predictions=predictions,
            reference_states=reference_states,
            parent_states=parent_states,
            active_mask=mask,
            nlg_protocol=args.nlg_protocol,
            analysis_only=True,
        )
        result.pop("_texts")
        result.pop("_resolved_mask")
        return result

    planner_audit = dict(planner_meta.get("planner_audit", {}))
    policy_floors = threshold_policy["precision_floors"]
    precision_floor_audit = {}
    for index, row in enumerate(planner_audit.get("per_condition", [])):
        executed = int(row["predicted"]) > 0
        floor = float(policy_floors[index])
        precision_floor_audit[str(row["condition"])] = {
            "executed": executed,
            "actual_precision": float(row["precision"]),
            "precision_floor": floor,
            "passed": (not executed) or float(row["precision"]) >= floor,
        }
    planner_audit["precision_floors"] = precision_floor_audit
    reference_positive = reference_states[:, :13] == 1
    reference_oracle = ceiling(reference_positive)
    result = {
        "schema": "geoplan_stage_b_ceiling_audit_v1",
        "analysis_only": True,
        "formal_model_result": False,
        "test_accessed": False,
        "provenance": planner_meta.get("provenance"),
        "num_examples": len(rows),
        "inputs": {key: path.name for key, path in paths.items()},
        "patch_grounding": planner_meta.get("patch_grounding", {}),
        "label_source_alignment": label_alignment,
        "planner_audit": planner_audit,
        "predicted_plan_supported_ceiling": ceiling(active),
        "null_control": ceiling(np.zeros_like(active)),
        "shuffle_control": ceiling(np.roll(active, 1, axis=0)),
        "oracle_analysis_only": reference_oracle,
        "reference_text_oracle_analysis_only": reference_oracle,
        "annotation_label_oracle_analysis_only": ceiling(targets),
        "limitations": [
            "Reference support and extracted sentences are analysis-only.",
            "Planner annotation labels and CheXbert-extracted report states are distinct audited sources.",
            "Attention is weak evidence and is not a localization annotation.",
            "Projected clinical states are an optimistic ceiling, not generated-text relabeling.",
        ],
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
