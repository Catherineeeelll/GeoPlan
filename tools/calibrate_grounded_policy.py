#!/usr/bin/env python
"""Calibrate per-condition triple thresholds on registered predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geoplan_mllm.config import load_config
from geoplan_mllm.grounded_calibration import (
    build_threshold_policy,
    select_condition_thresholds,
    save_threshold_policy,
)
from geoplan_mllm.plan_schema import CHEXPERT_LABELS


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--planner-npz", required=True)
    parser.add_argument("--planner-metadata", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--common-min-support", type=int, default=25)
    args = parser.parse_args()
    if args.common_min_support < 1:
        raise ValueError("--common-min-support must be positive")
    config = load_config(args.config)
    planner_path = Path(args.planner_npz).resolve()
    metadata_path = Path(args.planner_metadata).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("test_accessed", True):
        raise ValueError("Calibration metadata indicates test access")
    train_indices = metadata.get("calibration_subset_indices")
    validation_indices = metadata.get("locked_manifest_indices")
    provenance_split = (
        metadata.get("provenance", {}).get("split")
        or metadata.get("split")
        or ""
    )
    if train_indices:
        calibration_split = "train_natural_fixed"
        calibration_manifest_name = metadata_path.name
    elif validation_indices and str(provenance_split).lower() == "val":
        calibration_split = "validation_locked"
        locked_manifest = metadata.get("provenance", {}).get("manifest")
        if not isinstance(locked_manifest, dict):
            raise ValueError("Validation calibration metadata lacks a locked manifest")
        calibration_manifest_name = str(locked_manifest.get("name", ""))
        if not calibration_manifest_name:
            raise ValueError("Locked validation manifest name is missing")
    else:
        raise ValueError(
            "Calibration requires a fixed natural-train subset or locked validation manifest"
        )
    metadata_checkpoint_name = metadata.get("provenance", {}).get("checkpoint", {}).get("name")
    if metadata_checkpoint_name and metadata_checkpoint_name != checkpoint.name:
        raise ValueError("Calibration metadata/checkpoint name differs")
    arrays = np.load(planner_path)
    targets = np.asarray(arrays["targets"], dtype=bool)
    if targets.shape[1:] != (13,):
        raise ValueError("Natural training calibration requires targets [N,13]")
    support = targets.sum(axis=0)
    settings = config["stage_b"]
    floors = np.where(
        support >= int(args.common_min_support),
        float(settings["precision_floor_common"]),
        float(settings["precision_floor_rare"]),
    )
    positive, grounding, reliability, summaries = select_condition_thresholds(
        arrays["positive_probability"],
        arrays["visual_plan_agreement"],
        arrays["cross_level_support"],
        targets,
        precision_floors=floors,
    )
    provenance = {
        "schema": "geoplan_calibration_provenance_v1",
        "calibration_split": calibration_split,
        "calibration_manifest": calibration_manifest_name,
        "calibration_metadata": metadata_path.name,
        "calibration_artifact": planner_path.name,
        "checkpoint": checkpoint.name,
        "test_accessed": False,
        "num_examples": int(targets.shape[0]),
        "common_min_support": int(args.common_min_support),
    }
    if int(metadata.get("num_examples", -1)) != int(targets.shape[0]):
        raise ValueError("Calibration metadata/NPZ example count differs")
    policy = build_threshold_policy(
        positive_thresholds=positive,
        grounding_thresholds=grounding,
        reliability_thresholds=reliability,
        precision_floors=floors,
        provenance=provenance,
        enabled_conditions=np.asarray(
            [row["eligible"] for row in summaries], dtype=bool
        ),
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    save_threshold_policy(policy, output)
    summary = {
        "schema": "geoplan_threshold_calibration_summary_v1",
        "analysis_only": True,
        "formal_model_result": False,
        "test_accessed": False,
        "policy": output.name,
        "conditions": summaries,
        "all_executed_conditions_meet_training_precision_floor": all(
            (not row["eligible"]) or row["precision"] >= row["precision_floor"]
            for row in summaries
        ),
    }
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
