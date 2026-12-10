"""Checkpoint and resume lineage for the independent GeoPlan model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from . import LINEAGE_KIND
from .integrity import OFFICIAL_LLAVA_RAD_COMMIT
from .protocol import semantic_config_payload


CHECKPOINT_SCHEMA = "geoplan_release_checkpoint_v4"
LEGACY_MARKERS = ("condition_adapter", "dual_branch", "conditioner.")


def threshold_policy_payload(threshold_policy: Any | None) -> dict[str, Any] | None:
    if threshold_policy is None:
        return None
    threshold_policy.validate()
    return {
        "positive_thresholds": list(threshold_policy.positive_thresholds),
        "grounding_thresholds": list(threshold_policy.grounding_thresholds),
        "reliability_thresholds": list(threshold_policy.reliability_thresholds),
        "precision_floors": list(threshold_policy.precision_floors),
        "enabled_conditions": list(
            threshold_policy.enabled_conditions
            if threshold_policy.enabled_conditions is not None
            else [True] * 13
        ),
        "calibration_provenance": dict(threshold_policy.calibration_provenance),
    }


def checkpoint_payload(
    model,
    *,
    config: Mapping[str, Any],
    stage: str,
    samples_seen: int,
    parent_checkpoint: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
    optimizer_state: Mapping[str, Any] | None = None,
    threshold_policy: Any | None = None,
    rng_state: Mapping[str, Any] | None = None,
    training_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a portable checkpoint without machine-specific paths."""
    stage = str(stage).upper()
    if stage not in {"A", "B", "C"}:
        raise ValueError("stage must be A, B, or C")
    policy_payload = threshold_policy_payload(threshold_policy)
    return {
        "schema": CHECKPOINT_SCHEMA,
        "lineage_kind": LINEAGE_KIND,
        "stage": stage,
        "samples_seen": int(samples_seen),
        "test_accessed": False,
        "config": semantic_config_payload(config),
        "third_party_official_commit": OFFICIAL_LLAVA_RAD_COMMIT,
        "threshold_policy": policy_payload,
        "parent_stage": "A" if stage == "B" else ("B" if stage == "C" else None),
        "resumed": resume_checkpoint is not None,
        "language_adapter": model.language_adapter_state_dict(),
        "grounding": model.grounded_core.evidence_pooler.state_dict(),
        "planner": model.grounded_core.planner.state_dict(),
        "grounded_executor": model.grounded_executor_state_dict(),
        "optimizer": dict(optimizer_state) if optimizer_state is not None else None,
        "rng_state": dict(rng_state) if rng_state is not None else None,
        "training_state": dict(training_state) if training_state is not None else None,
    }


def save_grounded_checkpoint(path: str | Path, payload: Mapping[str, Any]) -> None:
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Invalid checkpoint schema")
    if payload.get("lineage_kind") != LINEAGE_KIND:
        raise ValueError("Invalid grounded lineage")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(payload), Path(path))


def load_grounded_checkpoint(
    path: str | Path,
    model,
    *,
    expected_stage: str | None = None,
    strict: bool = True,
    allow_v3_parent: bool = False,
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    schema = payload.get("schema")
    stage = str(payload.get("stage", "")).upper()
    # Release-v3 Stage-A/B weights remain valid parents: the execution
    # projections were serialized but received no gradients.  A v3 Stage-C
    # checkpoint is not valid because those projections were not optimized.
    compatible_v3_parent = (
        allow_v3_parent
        and schema == "geoplan_release_checkpoint_v3"
        and stage in {"A", "B"}
    )
    if schema != CHECKPOINT_SCHEMA and not compatible_v3_parent:
        keys = " ".join(map(str, payload.keys()))
        if schema in {
            "geoplan_grounded_checkpoint_v1",
            "geoplan_faithful_checkpoint_v1",
            "geoplan_release_checkpoint_v2",
            "geoplan_release_checkpoint_v3",
        }:
            raise RuntimeError(
                "This earlier checkpoint cannot be used with the corrected "
                "execution-training scope. Release-v3 Stage-A/B checkpoints "
                "may be used only as parent weights; Stage C must be rerun."
            )
        if any(marker in keys for marker in LEGACY_MARKERS):
            raise RuntimeError("Legacy executor checkpoint is incompatible")
        raise RuntimeError("Checkpoint is not a release checkpoint")
    if payload.get("lineage_kind") != LINEAGE_KIND:
        raise RuntimeError("Checkpoint lineage is not independent_grounded_planner")
    if bool(payload.get("test_accessed", True)):
        raise RuntimeError("Checkpoint provenance indicates test access")
    if expected_stage and payload.get("stage") != str(expected_stage).upper():
        raise RuntimeError(f"Checkpoint stage {payload.get('stage')} != {expected_stage}")
    model.load_language_adapter_state_dict(payload["language_adapter"], strict=strict)
    model.grounded_core.evidence_pooler.load_state_dict(payload["grounding"], strict=strict)
    model.grounded_core.planner.load_state_dict(payload["planner"], strict=strict)
    model.load_grounded_executor_state_dict(payload["grounded_executor"], strict=strict)
    return payload


def resume_lineage(payload: Mapping[str, Any], resume_path: str | Path) -> dict[str, Any]:
    del resume_path
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Cannot resume an incompatible checkpoint")
    return {
        "original_parent_stage": payload.get("parent_stage"),
        "resumed": True,
    }
