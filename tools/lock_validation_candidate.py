#!/usr/bin/env python
"""Create a validation-only final configuration lock after C-final passes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from geoplan_mllm.config import load_config
from geoplan_mllm.protocol import semantic_config_payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--gate-result", required=True)
    parser.add_argument("--threshold-policy", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    checkpoint = Path(args.checkpoint).resolve()
    metrics_path = Path(args.metrics).resolve()
    gate_path = Path(args.gate_result).resolve()
    policy_path = Path(args.threshold_policy).resolve()
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if gate.get("gate") != "C-final" or not bool(gate.get("passed", False)):
        raise ValueError("Only a passed C-final validation gate may be locked")
    if gate.get("test_accessed", True):
        raise ValueError("Candidate lock rejects a test-derived gate")
    if Path(str(gate.get("metrics", ""))).resolve() != metrics_path:
        raise ValueError("C-final gate does not refer to the supplied metrics")
    if metrics.get("split") != "val" or metrics.get("test_accessed", False):
        raise ValueError("Candidate lock requires validation-only metrics")
    if (
        metrics.get("schema") != "geoplan_report_metrics_v1"
        or metrics.get("mode") != "stage-c-candidate"
        or not bool(metrics.get("formal_inference", False))
    ):
        raise ValueError("Candidate lock requires formal Stage C report metrics")
    expected_val = int(config["protocol"]["expected_usable_samples"]["val"])
    if int(metrics.get("num_examples", -1)) != expected_val:
        raise ValueError("Candidate lock requires complete validation evaluation")
    locked_indices = metrics.get("locked_manifest_indices")
    if not isinstance(locked_indices, list) or len(locked_indices) != expected_val:
        raise ValueError("Candidate metrics lack the complete validation manifest order")
    provenance = metrics.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Candidate metrics lack provenance")
    mismatches = []
    if provenance.get("config") != semantic_config_payload(config):
        mismatches.append("config")
    metric_checkpoint = provenance.get("checkpoint")
    if not isinstance(metric_checkpoint, dict):
        mismatches.append("checkpoint")
    else:
        if metric_checkpoint.get("stage") != "C":
            mismatches.append("checkpoint.stage")
        if metric_checkpoint.get("name") != checkpoint.name:
            mismatches.append("checkpoint.name")
    metric_policy = provenance.get("threshold_policy")
    if not isinstance(metric_policy, dict):
        mismatches.append("threshold_policy")
    elif metric_policy.get("name") != policy_path.name:
        mismatches.append("threshold_policy.name")
    if mismatches:
        raise ValueError(
            "Candidate metrics lineage mismatch: " + ", ".join(mismatches)
        )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "geoplan_locked_validation_candidate_v1",
        "lineage_kind": "independent_grounded_planner",
        "selected_on_split": "val",
        "test_accessed": False,
        "all_metric_gate_pass": True,
        "checkpoint_path": os.path.relpath(checkpoint, output.parent),
        "threshold_policy_path": os.path.relpath(policy_path, output.parent),
        "metrics_path": os.path.relpath(metrics_path, output.parent),
        "gate_result_path": os.path.relpath(gate_path, output.parent),
        "formal_test_command_released": True,
    }
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
