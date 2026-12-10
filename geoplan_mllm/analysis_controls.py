"""Explicit analysis-only plan interventions."""

from __future__ import annotations

from typing import Any

import torch

from .grounded_core import GroundedCoreOutput, formal_execution_payload
from .grounded_planner import GroundedThresholdPolicy
from .plan_schema import NO_FINDING_INDEX, STATE_POSITIVE


def analysis_execution_payload(
    output: GroundedCoreOutput,
    policy: GroundedThresholdPolicy,
    *,
    control: str,
    analysis_only: bool,
    oracle_labels: torch.Tensor | None = None,
) -> dict[str, Any]:
    if not analysis_only:
        raise ValueError("Plan controls require analysis_only=True")
    control = str(control).lower()
    if control not in {"null", "shuffle", "oracle"}:
        raise ValueError("control must be null, shuffle, or oracle")
    payload = formal_execution_payload(output, policy)
    active = payload["active_condition_mask"]
    evidence = payload["condition_evidence"]
    strength = payload["gate_strength"]
    if control == "null":
        active = torch.zeros_like(active)
    elif control == "shuffle":
        if active.size(0) < 2:
            raise ValueError("shuffle requires batch size greater than one")
        active = active.roll(1, 0)
        evidence = evidence.roll(1, 0)
        strength = strength.roll(1, 0)
    else:
        if oracle_labels is None:
            raise ValueError("oracle control requires labels")
        if oracle_labels.ndim != 2 or oracle_labels.size(1) <= NO_FINDING_INDEX:
            raise ValueError("oracle_labels must contain canonical 14 states")
        active = oracle_labels[:, :NO_FINDING_INDEX] == STATE_POSITIVE
    return {
        **payload,
        "active_condition_mask": active,
        "condition_evidence": evidence,
        "gate_strength": strength,
        "control": control,
        "analysis_only": True,
        "formal_model_result": False,
        "reference_plan_used": control == "oracle",
    }

