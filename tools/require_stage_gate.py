#!/usr/bin/env python
"""Evaluate a registered gate and exit nonzero on NO-GO."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from geoplan_mllm.config import load_config
from geoplan_mllm.stage_gates import (
    stage_a_gate,
    stage_b_gate,
    stage_c_generation_gate,
    stage_c_probe_gate,
)


def load(path: str) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("test_accessed", False):
        raise ValueError("Development gates reject test-derived metrics")
    provenance = payload.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Gate input lacks source/config/checkpoint provenance")
    if provenance.get("test_accessed", True):
        raise ValueError("Gate input provenance indicates test access")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gate",
        choices=("A-preflight", "A", "B", "C-probe", "C-512", "C-final"),
        required=True,
    )
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--baseline")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    metrics = load(args.metrics)
    baseline = load(args.baseline) if args.baseline else None
    if args.gate in {"A-preflight", "A"}:
        if baseline is None:
            raise ValueError("Stage A gates require --baseline")
        result = stage_a_gate(
            metrics,
            baseline,
            config["gates"],
            preflight=args.gate == "A-preflight",
        )
    elif args.gate == "B":
        result = stage_b_gate(metrics, config["stage_b"])
    elif args.gate == "C-probe":
        result = stage_c_probe_gate(metrics, config["stage_c"])
    else:
        if baseline is None:
            raise ValueError("Stage C generation gates require --baseline")
        settings = {**config["gates"], **config["stage_b"]}
        result = stage_c_generation_gate(
            metrics,
            baseline,
            settings,
            final=args.gate == "C-final",
        )
    result.update(
        {
            "schema": "geoplan_stage_gate_result_v1",
            "test_accessed": False,
            "metrics": str(Path(args.metrics).resolve()),
            "baseline": (
                str(Path(args.baseline).resolve()) if args.baseline else None
            ),
        }
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
