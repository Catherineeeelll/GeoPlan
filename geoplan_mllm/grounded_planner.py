"""Paper-locked three-level Lorentz clinical planner.

This module intentionally implements only the hierarchy described in the
submitted manuscript: global examination state -> five clinical groups ->
thirteen abnormal observations, with No Finding retained as a parallel
report-level state. Readable plan records are metadata; generation receives
only condition-local continuous evidence selected by the p/g/u gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .anatomy_grounding import ANATOMY_GROUPS, AnatomyGroundingOutput
from .hyperbolic import (
    expmap0,
    logmap0,
    manifold_error,
    normalized_centroid,
    pairwise_distance,
    radius,
)
from .plan_schema import (
    CHEXPERT_LABELS,
    GROUP_ACTIVE,
    NO_FINDING_INDEX,
    PATHOLOGY_GROUP_INDICES,
    PATHOLOGY_INDICES,
    STATE_POSITIVE,
    global_targets_from_labels,
    group_targets_from_labels,
    observation_tensor,
)


ABNORMAL_CONDITION_COUNT = NO_FINDING_INDEX


@dataclass(frozen=True)
class GroundedThresholdPolicy:
    positive_thresholds: tuple[float, ...]
    grounding_thresholds: tuple[float, ...]
    reliability_thresholds: tuple[float, ...]
    precision_floors: tuple[float, ...]
    calibration_provenance: Mapping[str, Any]
    enabled_conditions: tuple[bool, ...] | None = None

    def validate(self) -> None:
        for name, values in (
            ("positive", self.positive_thresholds),
            ("visual_plan", self.grounding_thresholds),
            ("cross_level", self.reliability_thresholds),
            ("precision_floor", self.precision_floors),
        ):
            if len(values) != ABNORMAL_CONDITION_COUNT:
                raise ValueError(f"{name} thresholds must contain 13 values")
            if any(not 0.0 <= float(value) <= 1.0 for value in values):
                raise ValueError(f"{name} thresholds must lie in [0,1]")
        required = {"schema", "calibration_split", "test_accessed"}
        missing = required - set(self.calibration_provenance)
        if missing:
            raise ValueError(f"Calibration provenance missing: {sorted(missing)}")
        split = str(self.calibration_provenance["calibration_split"]).lower()
        if bool(self.calibration_provenance["test_accessed"]) or "test" in split:
            raise ValueError("Formal thresholds may not use test")
        if self.enabled_conditions is not None and len(self.enabled_conditions) != 13:
            raise ValueError("enabled_conditions must contain 13 values")


def _threshold(values: tuple[float, ...], reference: torch.Tensor) -> torch.Tensor:
    # Preserve the same threshold boundaries used by calibration and its audit.
    return torch.tensor(values, device=reference.device, dtype=torch.float64)


def apply_grounded_gate(
    plan: Mapping[str, torch.Tensor],
    policy: GroundedThresholdPolicy,
) -> dict[str, torch.Tensor]:
    """Equation (5): authorize only conditions passing p, g and u."""

    policy.validate()
    forbidden = [key for key in plan if "reference" in key.lower() or "oracle" in key.lower()]
    if forbidden:
        raise ValueError(f"Formal gating rejects reference/oracle fields: {forbidden}")
    positive = plan["positive_probability"][:, :13].float()
    agreement = plan.get("visual_plan_agreement")
    cross_level = plan.get("cross_level_support")
    if agreement is None or cross_level is None:
        raise KeyError(
            "Formal gate requires visual_plan_agreement and cross_level_support"
        )
    agreement = agreement[:, :13].float()
    cross_level = cross_level[:, :13].float()
    positive_pass = positive >= _threshold(policy.positive_thresholds, positive)
    grounding_pass = agreement >= _threshold(policy.grounding_thresholds, agreement)
    reliability_pass = cross_level >= _threshold(
        policy.reliability_thresholds, cross_level
    )
    active = positive_pass & grounding_pass & reliability_pass
    if policy.enabled_conditions is not None:
        active &= torch.tensor(
            policy.enabled_conditions, device=active.device, dtype=torch.bool
        )
    no_finding_positive = plan["positive_probability"][:, NO_FINDING_INDEX] >= 0.5
    hierarchy_conflict = plan.get("no_finding_hierarchy_conflict")
    if hierarchy_conflict is None:
        raise KeyError("Formal gate requires no_finding_hierarchy_conflict")
    hierarchy_conflict = hierarchy_conflict.bool()
    # Devices may coexist with No Finding. This planner audit is distinct from
    # the paper's report NF-C metric, whose executable set still includes devices.
    authorization_conflict = no_finding_positive & active[:, PATHOLOGY_INDICES].any(dim=1)
    return {
        "active_condition_mask": active,
        "positive_pass": positive_pass,
        "grounding_pass": grounding_pass,
        "reliability_pass": reliability_pass,
        "no_finding_positive": no_finding_positive,
        "plan_no_finding_hierarchy_conflict": (
            no_finding_positive & hierarchy_conflict
        ),
        "plan_no_finding_authorization_conflict": authorization_conflict,
        # Backward-compatible alias used by the decoder audit record.  This is a
        # planner-side authorization conflict, not report-level NF-C.
        "no_finding_conflict": authorization_conflict,
    }


class GroundedLorentzPlanner(nn.Module):
    """Global/group/observation state induction and Lorentz organization."""

    def __init__(
        self,
        evidence_dimension: int,
        plan_dimension: int = 128,
        curvature: float = 1.0,
        radial_margin: float = 0.2,
        parent_margin: float = 0.2,
    ) -> None:
        super().__init__()
        self.evidence_dimension = int(evidence_dimension)
        self.plan_dimension = int(plan_dimension)
        self.curvature = float(curvature)
        self.radial_margin = float(radial_margin)
        self.parent_margin = float(parent_margin)
        if self.radial_margin <= 0.0 or self.parent_margin <= 0.0:
            raise ValueError("Geometry margins must be positive")
        self.observation_head = nn.Linear(evidence_dimension, 4)
        self.group_head = nn.Linear(evidence_dimension + 4, 3)
        self.global_head = nn.Linear(evidence_dimension + 15, 3)
        self.visual_plan_head = nn.Sequential(
            nn.LayerNorm(evidence_dimension + plan_dimension),
            nn.Linear(evidence_dimension + plan_dimension, evidence_dimension // 2),
            nn.GELU(),
            nn.Linear(evidence_dimension // 2, 1),
        )
        self.local_projection = nn.Linear(evidence_dimension, evidence_dimension)
        self.observation_plan_projection = nn.Linear(
            plan_dimension, evidence_dimension, bias=False
        )
        self.group_plan_projection = nn.Linear(
            plan_dimension, evidence_dimension, bias=False
        )
        self.global_plan_projection = nn.Linear(
            plan_dimension, evidence_dimension, bias=False
        )
        self.execution_norm = nn.LayerNorm(evidence_dimension)

        self.global_state_anchors = nn.Parameter(torch.empty(3, plan_dimension))
        self.group_state_anchors = nn.Parameter(
            torch.empty(len(ANATOMY_GROUPS), 3, plan_dimension)
        )
        self.observation_state_anchors = nn.Parameter(
            torch.empty(len(CHEXPERT_LABELS), 4, plan_dimension)
        )
        self.register_buffer(
            "state_class_weights",
            torch.ones(len(CHEXPERT_LABELS), 4, dtype=torch.float32),
            persistent=True,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.global_state_anchors, std=0.02)
        nn.init.normal_(self.group_state_anchors, std=0.02)
        nn.init.normal_(self.observation_state_anchors, std=0.02)
        with torch.no_grad():
            self.global_state_anchors.copy_(
                F.normalize(self.global_state_anchors, dim=-1) * 0.25
            )
            self.group_state_anchors.copy_(
                F.normalize(self.group_state_anchors, dim=-1) * 0.65
            )
            self.observation_state_anchors.copy_(
                F.normalize(self.observation_state_anchors, dim=-1) * 1.05
            )

    def set_state_class_weights(self, weights: torch.Tensor) -> None:
        if tuple(weights.shape) != (len(CHEXPERT_LABELS), 4):
            raise ValueError("state class weights must be [14,4]")
        weights = weights.detach().float()
        if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
            raise ValueError("state class weights must be finite and nonnegative")
        self.state_class_weights.copy_(weights.to(self.state_class_weights.device))

    @staticmethod
    def _anchor_refined_logits(
        evidence_logits: torch.Tensor,
        anchors: torch.Tensor,
    ) -> torch.Tensor:
        """Tie categorical state prediction to every admissible anchor.

        The preliminary evidence logits define a soft state mixture.  That
        mixture produces a tangent-space anchor point, and cosine compatibility
        with every state anchor refines the final logits.  Cross-entropy on the
        final logits therefore updates all admissible anchors, including states
        that are outside the executable abnormal hierarchy.  No extra loss term
        or checkpoint parameter is introduced.
        """

        probabilities = evidence_logits.float().softmax(dim=-1)
        anchor_values = anchors.float()
        if anchor_values.ndim == 2:
            mixed = torch.einsum("bs,sd->bd", probabilities, anchor_values)
            normalized_mixed = F.normalize(mixed, dim=-1, eps=1e-6)
            normalized_anchors = F.normalize(anchor_values, dim=-1, eps=1e-6)
            compatibility = torch.einsum(
                "bd,sd->bs", normalized_mixed, normalized_anchors
            )
        elif anchor_values.ndim == 3:
            mixed = torch.einsum("bcs,csd->bcd", probabilities, anchor_values)
            normalized_mixed = F.normalize(mixed, dim=-1, eps=1e-6)
            normalized_anchors = F.normalize(anchor_values, dim=-1, eps=1e-6)
            compatibility = torch.einsum(
                "bcd,csd->bcs", normalized_mixed, normalized_anchors
            )
        else:
            raise ValueError("State anchors must have shape [S,D] or [C,S,D]")
        return evidence_logits.float() + compatibility

    def _state_induction(
        self, grounding: AnatomyGroundingOutput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        observation_evidence_logits = self.observation_head(
            grounding.condition_evidence
        )
        observation_logits = self._anchor_refined_logits(
            observation_evidence_logits, self.observation_state_anchors
        )
        observation_probability = observation_logits.softmax(dim=-1)
        # NO_FINDING is a report-level conflict state, not a child of any
        # anatomy group.  Only the 13 abnormal observations can induce group
        # states.
        mapping = grounding.condition_to_group[:ABNORMAL_CONDITION_COUNT].float()
        child_probability = observation_probability[:, :ABNORMAL_CONDITION_COUNT]
        group_denominator = mapping.sum(dim=0).clamp_min(1.0)
        child_state = torch.einsum(
            "cg,bcs->bgs", mapping, child_probability.float()
        ) / group_denominator[None, :, None]
        group_context = torch.cat(
            [
                grounding.group_evidence,
                child_state.to(grounding.group_evidence.dtype),
            ],
            dim=-1,
        )
        group_evidence_logits = self.group_head(group_context)
        group_logits = self._anchor_refined_logits(
            group_evidence_logits, self.group_state_anchors
        )
        group_probability = group_logits.softmax(dim=-1)
        global_evidence = grounding.group_evidence.mean(dim=1)
        global_context = torch.cat(
            [
                global_evidence,
                group_probability.flatten(1).to(global_evidence.dtype),
            ],
            dim=-1,
        )
        global_evidence_logits = self.global_head(global_context)
        global_logits = self._anchor_refined_logits(
            global_evidence_logits, self.global_state_anchors
        )
        return global_logits, group_logits, observation_logits

    def _patient_points(
        self,
        global_probability: torch.Tensor,
        group_probability: torch.Tensor,
        observation_probability: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch = global_probability.size(0)
        global_anchors = expmap0(self.global_state_anchors, self.curvature)
        group_anchors = expmap0(self.group_state_anchors, self.curvature)
        observation_anchors = expmap0(
            self.observation_state_anchors, self.curvature
        )
        global_point = normalized_centroid(
            global_anchors.unsqueeze(0).expand(batch, -1, -1),
            global_probability,
            self.curvature,
        ).unsqueeze(1)
        group_point = normalized_centroid(
            group_anchors.unsqueeze(0).expand(batch, -1, -1, -1),
            group_probability,
            self.curvature,
        )
        observation_point = normalized_centroid(
            observation_anchors.unsqueeze(0).expand(batch, -1, -1, -1),
            observation_probability,
            self.curvature,
        )
        return {
            "global_plan_points": global_point,
            "group_plan_points": group_point,
            "condition_plan_points": observation_point,
            "global_plan_tangent": logmap0(global_point, self.curvature),
            "group_plan_tangent": logmap0(group_point, self.curvature),
            "condition_plan_tangent": logmap0(
                observation_point, self.curvature
            ),
        }

    def _geometry_loss(self) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(
            device_type=self.global_state_anchors.device.type, enabled=False
        ):
            global_anchor = expmap0(
                self.global_state_anchors[1:2], self.curvature
            )
            group_anchor = expmap0(
                self.group_state_anchors[:, GROUP_ACTIVE], self.curvature
            )
            observation_anchor = expmap0(
                self.observation_state_anchors[:13, STATE_POSITIVE], self.curvature
            )
            global_radius = radius(global_anchor, self.curvature)
            group_radius = radius(group_anchor, self.curvature)
            observation_radius = radius(observation_anchor, self.curvature)
            mapping = self._abnormal_mapping.to(group_radius.device)
            parent_radius = torch.einsum("cg,g->c", mapping, group_radius)
            radial = F.relu(
                global_radius + self.radial_margin - group_radius
            ).mean()
            radial = radial + F.relu(
                parent_radius + self.radial_margin - observation_radius
            ).mean()
            distances = pairwise_distance(
                observation_anchor, group_anchor, self.curvature
            )
            parent_distance = torch.einsum("cg,cg->c", mapping, distances)
            unrelated = mapping.eq(0)
            nearest_unrelated = distances.masked_fill(
                ~unrelated, float("inf")
            ).amin(dim=-1)
            parent = F.relu(
                parent_distance + self.parent_margin - nearest_unrelated
            ).mean()
            points = torch.cat([global_anchor, group_anchor, observation_anchor], dim=0)
            radial = radial + manifold_error(points, self.curvature).mean()
            return radial, parent

    @property
    def _abnormal_mapping(self) -> torch.Tensor:
        # NO_FINDING is excluded from executable geometry.
        from .anatomy_grounding import condition_to_group_matrix

        return condition_to_group_matrix(
            device=self.global_state_anchors.device,
            dtype=torch.float32,
        )[:13]

    def forward(
        self,
        grounding: AnatomyGroundingOutput,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        global_logits, group_logits, observation_logits = self._state_induction(
            grounding
        )
        global_probability = global_logits.softmax(dim=-1)
        group_probability = group_logits.softmax(dim=-1)
        observation_probability = observation_logits.softmax(dim=-1)
        points = self._patient_points(
            global_probability, group_probability, observation_probability
        )
        points["plan_points"] = torch.cat(
            [
                points["global_plan_points"],
                points["group_plan_points"],
                points["condition_plan_points"],
            ],
            dim=1,
        )
        observation_tangent = points["condition_plan_tangent"]
        mapped_group_tangent = torch.einsum(
            "cg,bgd->bcd",
            grounding.condition_to_group.float(),
            points["group_plan_tangent"],
        )
        global_tangent = points["global_plan_tangent"].expand(
            -1, len(CHEXPERT_LABELS), -1
        )
        visual_plan_logits = self.visual_plan_head(
            torch.cat(
                [
                    grounding.condition_evidence,
                    observation_tangent.to(grounding.condition_evidence.dtype),
                ],
                dim=-1,
            )
        ).squeeze(-1).float()
        visual_plan_agreement = torch.sigmoid(visual_plan_logits)
        positive_probability = observation_probability[..., STATE_POSITIVE]
        abnormal_mapping = grounding.condition_to_group[
            :ABNORMAL_CONDITION_COUNT
        ].float()
        mapped_group_active = torch.einsum(
            "cg,bg->bc",
            abnormal_mapping,
            group_probability[..., GROUP_ACTIVE].float(),
        )
        cross_level_support = (
            global_probability[:, 1:2].float() * mapped_group_active
        )
        cross_level_logits = torch.logit(
            cross_level_support.clamp(1e-6, 1.0 - 1e-6)
        )
        continuous_evidence = self.execution_norm(
            self.local_projection(grounding.condition_evidence)
            + self.observation_plan_projection(observation_tangent).to(
                grounding.condition_evidence.dtype
            )
            + self.group_plan_projection(mapped_group_tangent).to(
                grounding.condition_evidence.dtype
            )
            + self.global_plan_projection(global_tangent).to(
                grounding.condition_evidence.dtype
            )
        )

        zero = observation_logits.sum() * 0.0
        loss_global = zero
        loss_group = zero
        loss_observation = zero
        loss_visual_plan = zero
        if labels is not None:
            target = observation_tensor(labels)
            global_target = global_targets_from_labels(target)
            group_target = group_targets_from_labels(target)
            loss_global = F.cross_entropy(global_logits, global_target)
            loss_group = F.cross_entropy(
                group_logits.reshape(-1, 3), group_target.reshape(-1)
            )
            raw = F.cross_entropy(
                observation_logits.reshape(-1, 4),
                target.reshape(-1),
                reduction="none",
            ).view_as(target)
            weights = self.state_class_weights.to(raw.device).unsqueeze(0)
            weights = weights.expand(target.size(0), -1, -1).gather(
                -1, target.unsqueeze(-1)
            ).squeeze(-1)
            loss_observation = (raw * weights).sum() / weights.sum().clamp_min(1.0)
            loss_visual_plan = F.binary_cross_entropy_with_logits(
                visual_plan_logits,
                (target == STATE_POSITIVE).float(),
            )
        loss_state = loss_global + loss_group + loss_observation
        abnormal_positive = positive_probability[:, :13].float()
        abnormal_support = cross_level_support
        loss_consistency = (
            abnormal_positive * (1.0 - abnormal_support)
        ).mean()
        # Global abnormal support includes devices, so it cannot determine
        # pathology-only No Finding conflicts. Keep device targets and p/g/u
        # authorization unchanged and use the four non-device groups here.
        hierarchy_abnormal_probability = group_probability[
            :, PATHOLOGY_GROUP_INDICES, GROUP_ACTIVE
        ].float().amax(dim=1)
        no_finding_hierarchy_consistency = 1.0 - hierarchy_abnormal_probability
        no_finding_conflict_probability = (
            positive_probability[:, NO_FINDING_INDEX].float()
            * hierarchy_abnormal_probability
        )
        no_finding_hierarchy_conflict = hierarchy_abnormal_probability >= 0.5
        loss_no_finding = no_finding_conflict_probability.mean()
        loss_radial, loss_parent = self._geometry_loss()
        result = {
            "global_logits": global_logits,
            "group_logits": group_logits,
            "condition_state_logits": observation_logits,
            "state_logits": observation_logits,
            "global_probabilities": global_probability,
            "group_probabilities": group_probability,
            "state_probabilities": observation_probability,
            "condition_state_ids": observation_probability.argmax(dim=-1),
            "global_state_ids": global_probability.argmax(dim=-1),
            "group_state_ids": group_probability.argmax(dim=-1),
            "positive_probability": positive_probability,
            "visual_plan_agreement": visual_plan_agreement,
            "cross_level_support": cross_level_support,
            "execution_reliability_logits": cross_level_logits,
            "condition_continuous_evidence": continuous_evidence,
            "group_continuous_evidence": grounding.group_evidence,
            "condition_attention": grounding.condition_attention,
            "group_attention": grounding.group_attention,
            "attention_entropy": grounding.attention_entropy,
            "attention_concentration": grounding.attention_concentration,
            "loss_state": loss_state,
            "loss_global": loss_global,
            "loss_group_state": loss_group,
            "loss_observation": loss_observation,
            "loss_visual_plan": loss_visual_plan,
            "loss_group_consistency": loss_consistency,
            "loss_no_finding_conflict": loss_no_finding,
            "no_finding_hierarchy_consistency": no_finding_hierarchy_consistency,
            "no_finding_conflict_probability": no_finding_conflict_probability,
            "no_finding_hierarchy_conflict": no_finding_hierarchy_conflict,
            "loss_hierarchy": loss_radial,
            "loss_radial_relation": loss_radial,
            "loss_parent_relation": loss_parent,
            # Explicit zero aliases prevent accidental use of legacy-only heads.
            "loss_confidence": zero,
            "loss_reliability": zero,
            "loss_grounding_support": loss_visual_plan,
            "loss_unsupported_positive": loss_consistency,
            "group_consistency": 1.0 - (
                positive_probability.float() - torch.cat(
                    [
                        cross_level_support,
                        no_finding_hierarchy_consistency[:, None],
                    ],
                    dim=1,
                )
            ).abs(),
        }
        result.update(points)
        return result


def grounded_planner_loss(
    plan: Mapping[str, torch.Tensor],
    *,
    global_state_weight: float = 1.0,
    group_state_weight: float = 1.0,
    observation_state_weight: float = 1.0,
    consistency_weight: float = 0.1,
    hierarchy_weight: float = 0.05,
    parent_relation_weight: float = 2.0,
    visual_plan_weight: float = 0.1,
) -> torch.Tensor:
    """Registered planner objective; language loss is trained in Stage A/C.

    The consistency term is the sum of cross-level support and the explicit
    No Finding conflict penalty.
    """

    return (
        float(global_state_weight) * plan["loss_global"]
        + float(group_state_weight) * plan["loss_group_state"]
        + float(observation_state_weight) * plan["loss_observation"]
        + float(consistency_weight)
        * (
            plan["loss_group_consistency"]
            + plan["loss_no_finding_conflict"]
        )
        + float(hierarchy_weight)
        * (
            plan["loss_radial_relation"]
            + float(parent_relation_weight) * plan["loss_parent_relation"]
        )
        + float(visual_plan_weight) * plan["loss_visual_plan"]
    )
