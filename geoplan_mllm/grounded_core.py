"""Backbone-independent anatomy-grounded GeoPlan core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn

from .anatomy_grounding import (
    ANATOMY_GROUPS,
    AnatomyAwareEvidencePooler,
    AnatomyGroundingOutput,
    grounding_diversity_loss,
)
from .grounded_planner import (
    GroundedLorentzPlanner,
    GroundedThresholdPolicy,
    apply_grounded_gate,
    grounded_planner_loss,
)
from .plan_schema import CHEXPERT_LABELS


@dataclass
class GroundedCoreOutput:
    grounding: AnatomyGroundingOutput
    plan: dict[str, torch.Tensor]


class AnatomyGroundedGeoPlanCore(nn.Module):
    def __init__(
        self,
        *,
        visual_dimension: int,
        evidence_dimension: int = 512,
        plan_dimension: int = 128,
        num_attention_heads: int = 8,
        attention_dropout: float = 0.0,
        curvature: float = 1.0,
        radial_margin: float = 0.2,
        parent_margin: float = 0.2,
    ) -> None:
        super().__init__()
        self.evidence_pooler = AnatomyAwareEvidencePooler(
            visual_dimension=visual_dimension,
            hidden_dimension=evidence_dimension,
            num_attention_heads=num_attention_heads,
            dropout=attention_dropout,
        )
        self.planner = GroundedLorentzPlanner(
            evidence_dimension=evidence_dimension,
            plan_dimension=plan_dimension,
            curvature=curvature,
            radial_margin=radial_margin,
            parent_margin=parent_margin,
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,
        *,
        patch_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> GroundedCoreOutput:
        grounding = self.evidence_pooler(patch_tokens, patch_mask)
        plan = self.planner(
            grounding,
            labels=labels,
        )
        plan["loss_grounding_diversity"] = grounding_diversity_loss(grounding)
        return GroundedCoreOutput(grounding=grounding, plan=plan)


def anatomy_grounded_plan_loss(
    output: GroundedCoreOutput,
    *,
    grounding_diversity_weight: float = 0.0,
    global_state_weight: float = 1.0,
    group_state_weight: float = 1.0,
    observation_state_weight: float = 1.0,
    consistency_weight: float = 0.1,
    hierarchy_weight: float = 0.05,
    parent_relation_weight: float = 2.0,
    visual_plan_weight: float = 0.1,
) -> torch.Tensor:
    """Return the registered planner loss.

    Grounding diversity remains available as an audit diagnostic, but its
    default weight is zero because it is not part of the paper objective.
    """
    return grounded_planner_loss(
        output.plan,
        global_state_weight=global_state_weight,
        group_state_weight=group_state_weight,
        observation_state_weight=observation_state_weight,
        consistency_weight=consistency_weight,
        hierarchy_weight=hierarchy_weight,
        parent_relation_weight=parent_relation_weight,
        visual_plan_weight=visual_plan_weight,
    ) + float(grounding_diversity_weight) * output.plan[
        "loss_grounding_diversity"
    ]


def formal_execution_payload(
    output: GroundedCoreOutput,
    policy: GroundedThresholdPolicy,
) -> dict[str, Any]:
    gate = apply_grounded_gate(output.plan, policy)
    active = gate["active_condition_mask"]
    condition_evidence = output.plan["condition_continuous_evidence"][
        :, : active.size(1)
    ]
    # Authorization is discrete. Continuous strength carries visual-plan
    # agreement only; cross-level support has already been enforced by u >= tau.
    gate_strength = output.plan["visual_plan_agreement"][
        :, : active.size(1)
    ].float()
    return {
        **gate,
        "condition_evidence": condition_evidence,
        "gate_strength": gate_strength,
        "audit_plan": readable_audit_plan(output.plan, gate),
    }


def readable_audit_plan(
    plan: Mapping[str, torch.Tensor],
    gate: Mapping[str, torch.Tensor],
) -> list[dict[str, Any]]:
    """Build complete three-level audit records; never use them as decoder text."""

    global_state = plan["global_state_ids"].detach().cpu()
    global_probability = plan["global_probabilities"].detach().cpu()
    group_state = plan["group_state_ids"].detach().cpu()
    group_probability = plan["group_probabilities"].detach().cpu()
    state = plan["condition_state_ids"].detach().cpu()
    positive = plan["positive_probability"].detach().cpu()
    grounding = plan["visual_plan_agreement"].detach().cpu()
    reliability = plan["cross_level_support"].detach().cpu()
    consistency = plan["group_consistency"].detach().cpu()
    no_finding_consistency = plan["no_finding_hierarchy_consistency"].detach().cpu()
    no_finding_conflict_probability = plan[
        "no_finding_conflict_probability"
    ].detach().cpu()
    no_finding_hierarchy_conflict = gate[
        "plan_no_finding_hierarchy_conflict"
    ].detach().cpu()
    no_finding_authorization_conflict = gate[
        "plan_no_finding_authorization_conflict"
    ].detach().cpu()
    active = gate["active_condition_mask"].detach().cpu()
    records: list[dict[str, Any]] = []
    for batch_index in range(state.size(0)):
        observations = []
        for condition_index, name in enumerate(CHEXPERT_LABELS):
            executable = (
                condition_index < active.size(1)
                and bool(active[batch_index, condition_index])
            )
            observation = {
                "condition": name,
                "state_id": int(state[batch_index, condition_index]),
                "positive_probability": float(positive[batch_index, condition_index]),
                "visual_plan_agreement": float(grounding[batch_index, condition_index]),
                "execute": executable,
            }
            if condition_index < reliability.size(1):
                observation.update(
                    {
                        "cross_level_support": float(
                            reliability[batch_index, condition_index]
                        ),
                        "group_consistency": float(
                            consistency[batch_index, condition_index]
                        ),
                    }
                )
            else:
                observation.update(
                    {
                        "normal_hierarchy_consistency": float(
                            no_finding_consistency[batch_index]
                        ),
                        "hierarchy_conflict_probability": float(
                            no_finding_conflict_probability[batch_index]
                        ),
                        "hierarchy_conflict": bool(
                            no_finding_hierarchy_conflict[batch_index]
                        ),
                        "authorization_conflict": bool(
                            no_finding_authorization_conflict[batch_index]
                        ),
                    }
                )
            observations.append(observation)
        groups = [
            {
                "group": name,
                "state_id": int(group_state[batch_index, group_index]),
                "state_probabilities": [
                    float(value)
                    for value in group_probability[batch_index, group_index]
                ],
            }
            for group_index, name in enumerate(ANATOMY_GROUPS)
        ]
        records.append(
            {
                "global": {
                    "state_id": int(global_state[batch_index]),
                    "state_probabilities": [
                        float(value) for value in global_probability[batch_index]
                    ],
                },
                "groups": groups,
                "observations": observations,
            }
        )
    return records
