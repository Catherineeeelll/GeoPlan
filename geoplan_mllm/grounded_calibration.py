"""Per-condition calibration and Stage-B audit utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .grounded_planner import (
    ABNORMAL_CONDITION_COUNT,
    GroundedThresholdPolicy,
)
from .plan_schema import CHEXPERT_LABELS


def binary_statistics(predicted: np.ndarray, target: np.ndarray) -> dict[str, float]:
    predicted = np.asarray(predicted, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if predicted.shape != target.shape:
        raise ValueError("predicted/target shape mismatch")
    tp = int(np.logical_and(predicted, target).sum())
    fp = int(np.logical_and(predicted, ~target).sum())
    fn = int(np.logical_and(~predicted, target).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "support": int(target.sum()),
        "predicted": int(predicted.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _candidate_thresholds(values: np.ndarray, maximum: int = 24) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    quantiles = np.linspace(0.0, 1.0, min(maximum, max(len(values), 2)))
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], np.quantile(values, quantiles))))
    return np.clip(candidates, 0.0, 1.0)


def select_condition_thresholds(
    positive_probability: np.ndarray,
    grounding_confidence: np.ndarray,
    execution_reliability: np.ndarray,
    targets: np.ndarray,
    *,
    precision_floors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Select triple AND thresholds independently for each condition.

    Selection maximizes F1 subject to the preregistered precision floor.
    Ties choose the higher precision, then the stricter combined threshold.
    """

    arrays = [
        np.asarray(value, dtype=np.float64)
        for value in (
            positive_probability,
            grounding_confidence,
            execution_reliability,
        )
    ]
    targets = np.asarray(targets, dtype=bool)
    expected = (targets.shape[0], ABNORMAL_CONDITION_COUNT)
    if targets.shape != expected or any(value.shape != expected for value in arrays):
        raise ValueError("Calibration arrays must be [N,13]")
    precision_floors = np.asarray(precision_floors, dtype=np.float64)
    if precision_floors.shape != (ABNORMAL_CONDITION_COUNT,):
        raise ValueError("precision_floors must contain 13 values")
    selected = [np.zeros(ABNORMAL_CONDITION_COUNT) for _ in range(3)]
    summaries: list[dict[str, Any]] = []
    for condition in range(ABNORMAL_CONDITION_COUNT):
        candidate_sets = [
            _candidate_thresholds(value[:, condition]) for value in arrays
        ]
        best: tuple[tuple[float, float, float], tuple[float, float, float], dict] | None = None
        for positive_threshold in candidate_sets[0]:
            positive_pass = arrays[0][:, condition] >= positive_threshold
            for grounding_threshold in candidate_sets[1]:
                first_two = positive_pass & (
                    arrays[1][:, condition] >= grounding_threshold
                )
                for reliability_threshold in candidate_sets[2]:
                    predicted = first_two & (
                        arrays[2][:, condition] >= reliability_threshold
                    )
                    stats = binary_statistics(predicted, targets[:, condition])
                    if (
                        stats["predicted"] > 0
                        and stats["precision"] >= precision_floors[condition]
                    ):
                        key = (
                            stats["f1"],
                            stats["precision"],
                            positive_threshold
                            + grounding_threshold
                            + reliability_threshold,
                        )
                        thresholds = (
                            float(positive_threshold),
                            float(grounding_threshold),
                            float(reliability_threshold),
                        )
                        if best is None or key > best[0]:
                            best = (key, thresholds, stats)
        if best is None:
            thresholds = (1.0, 1.0, 1.0)
            stats = binary_statistics(
                np.zeros(targets.shape[0], dtype=bool), targets[:, condition]
            )
            eligible = False
        else:
            _, thresholds, stats = best
            eligible = True
        for index, threshold in enumerate(thresholds):
            selected[index][condition] = threshold
        summaries.append(
            {
                "condition": CHEXPERT_LABELS[condition],
                "eligible": eligible,
                "precision_floor": float(precision_floors[condition]),
                "positive_threshold": thresholds[0],
                "grounding_threshold": thresholds[1],
                "reliability_threshold": thresholds[2],
                **stats,
            }
        )
    return selected[0], selected[1], selected[2], summaries


def build_threshold_policy(
    *,
    positive_thresholds: np.ndarray,
    grounding_thresholds: np.ndarray,
    reliability_thresholds: np.ndarray,
    precision_floors: np.ndarray,
    provenance: dict[str, Any],
    enabled_conditions: np.ndarray | tuple[bool, ...] | None = None,
) -> GroundedThresholdPolicy:
    policy = GroundedThresholdPolicy(
        positive_thresholds=tuple(map(float, positive_thresholds)),
        grounding_thresholds=tuple(map(float, grounding_thresholds)),
        reliability_thresholds=tuple(map(float, reliability_thresholds)),
        precision_floors=tuple(map(float, precision_floors)),
        calibration_provenance=dict(provenance),
        enabled_conditions=(
            tuple(map(bool, enabled_conditions))
            if enabled_conditions is not None
            else None
        ),
    )
    policy.validate()
    return policy


def calibrate_threshold_policy(
    positive_probability: np.ndarray,
    grounding_confidence: np.ndarray,
    execution_reliability: np.ndarray,
    targets: np.ndarray,
    *,
    precision_floors: np.ndarray,
    provenance: dict[str, Any],
) -> GroundedThresholdPolicy:
    """Select thresholds and return the validated, provenance-bound policy."""

    positive, grounding, reliability, summaries = select_condition_thresholds(
        positive_probability,
        grounding_confidence,
        execution_reliability,
        targets,
        precision_floors=precision_floors,
    )
    return build_threshold_policy(
        positive_thresholds=positive,
        grounding_thresholds=grounding,
        reliability_thresholds=reliability,
        precision_floors=precision_floors,
        provenance=provenance,
        enabled_conditions=np.asarray(
            [row["eligible"] for row in summaries], dtype=bool
        ),
    )


def save_threshold_policy(
    policy: GroundedThresholdPolicy,
    path: str | Path,
) -> None:
    policy.validate()
    payload = {
        "schema": "geoplan_grounded_threshold_policy_v1",
        "formal_inference": True,
        "positive_thresholds": list(policy.positive_thresholds),
        "grounding_thresholds": list(policy.grounding_thresholds),
        "reliability_thresholds": list(policy.reliability_thresholds),
        "precision_floors": list(policy.precision_floors),
        "enabled_conditions": (
            list(policy.enabled_conditions)
            if policy.enabled_conditions is not None
            else [True] * ABNORMAL_CONDITION_COUNT
        ),
        "calibration_provenance": dict(policy.calibration_provenance),
    }
    encoded = json.dumps(
        payload, sort_keys=True, indent=2, ensure_ascii=False
    ).encode("utf-8")
    path = Path(path)
    path.write_bytes(encoded + b"\n")


def load_threshold_policy(path: str | Path) -> GroundedThresholdPolicy:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "geoplan_grounded_threshold_policy_v1":
        raise ValueError("Unsupported grounded threshold policy")
    policy = GroundedThresholdPolicy(
        positive_thresholds=tuple(payload["positive_thresholds"]),
        grounding_thresholds=tuple(payload["grounding_thresholds"]),
        reliability_thresholds=tuple(payload["reliability_thresholds"]),
        precision_floors=tuple(payload["precision_floors"]),
        calibration_provenance=payload["calibration_provenance"],
        enabled_conditions=tuple(payload.get("enabled_conditions", [True] * 13)),
    )
    policy.validate()
    return policy


def planner_audit(
    active_mask: np.ndarray,
    targets: np.ndarray,
    *,
    common_min_support: int = 25,
) -> dict[str, Any]:
    active_mask = np.asarray(active_mask, dtype=bool)
    targets = np.asarray(targets, dtype=bool)
    if active_mask.shape != targets.shape or active_mask.shape[1] != 13:
        raise ValueError("Planner audit arrays must be [N,13]")
    per_condition = []
    for index, condition in enumerate(CHEXPERT_LABELS[:13]):
        stats = binary_statistics(active_mask[:, index], targets[:, index])
        per_condition.append(
            {
                "condition": condition,
                "frequency_group": (
                    "common" if stats["support"] >= common_min_support else "rare"
                ),
                **stats,
            }
        )
    positives = int(active_mask.sum())
    unsupported = int(np.logical_and(active_mask, ~targets).sum())
    rare = [
        row for row in per_condition if row["frequency_group"] == "rare"
    ]
    common = [
        row for row in per_condition if row["frequency_group"] == "common"
    ]

    def aggregate(rows: list[dict[str, Any]]) -> dict[str, float | int]:
        tp = sum(int(row["tp"]) for row in rows)
        fp = sum(int(row["fp"]) for row in rows)
        fn = sum(int(row["fn"]) for row in rows)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        return {
            "conditions": len(rows),
            "support": sum(int(row["support"]) for row in rows),
            "predicted": sum(int(row["predicted"]) for row in rows),
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        }

    return {
        "schema": "geoplan_stage_b_planner_audit_v1",
        "analysis_only": True,
        "formal_model_result": False,
        "plan_positive_count": positives,
        "unsupported_positive_count": unsupported,
        "unsupported_positive_rate": unsupported / max(positives, 1),
        "per_condition": per_condition,
        "rare_conditions": aggregate(rare),
        "common_conditions": aggregate(common),
    }
