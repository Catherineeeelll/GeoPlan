"""Recomputable Lorentz hierarchy diagnostics for validation exports."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from .hyperbolic import expmap0, pairwise_distance, radius
from .plan_schema import GROUP_ACTIVE, NO_FINDING_INDEX, STATE_POSITIVE


def hierarchy_geometry_sums(
    global_points: torch.Tensor,
    group_points: torch.Tensor,
    observation_points: torch.Tensor,
    mapping: torch.Tensor,
    *,
    curvature: float,
    radial_margin: float,
    parent_margin: float,
) -> dict[str, float]:
    """Return additive radial, parent, and normalized-margin statistics."""

    if global_points.ndim != 3 or global_points.size(1) != 1:
        raise ValueError("global_points must be [B,1,D]")
    batch = global_points.size(0)
    if group_points.ndim != 3 or group_points.shape[:2] != (batch, 5):
        raise ValueError("group_points must be [B,5,D]")
    if (
        observation_points.ndim != 3
        or observation_points.size(0) != batch
        or observation_points.size(1) < NO_FINDING_INDEX
    ):
        raise ValueError("observation_points must contain [B,13,D]")
    mapping = mapping[:NO_FINDING_INDEX].to(
        device=group_points.device, dtype=torch.float32
    )
    if mapping.shape != (NO_FINDING_INDEX, 5):
        raise ValueError("mapping must contain the 13-by-5 executable relation")

    global_radius = radius(global_points, curvature)
    group_radius = radius(group_points, curvature)
    observation_radius = radius(
        observation_points[:, :NO_FINDING_INDEX], curvature
    )
    parent_radius = torch.einsum("cg,bg->bc", mapping, group_radius)
    radial = torch.cat(
        [
            group_radius >= global_radius + float(radial_margin),
            observation_radius >= parent_radius + float(radial_margin),
        ],
        dim=1,
    )

    distances = pairwise_distance(
        observation_points[:, :NO_FINDING_INDEX], group_points, curvature
    )
    parent_distance = torch.einsum("cg,bcg->bc", mapping, distances)
    unrelated = mapping.eq(0).unsqueeze(0)
    nearest_unrelated = distances.masked_fill(
        ~unrelated, float("inf")
    ).amin(dim=-1)
    parent = nearest_unrelated >= parent_distance + float(parent_margin)

    group_distances = pairwise_distance(group_points, group_points, curvature)
    upper = torch.triu_indices(5, 5, offset=1, device=group_points.device)
    inter_group_median = group_distances[:, upper[0], upper[1]].median(dim=1).values
    normalized_gap = (
        (nearest_unrelated - parent_distance)
        / inter_group_median[:, None].clamp_min(1e-8)
    )
    return {
        "radial_pass": float(radial.sum().detach().cpu()),
        "radial_total": float(radial.numel()),
        "parent_pass": float(parent.sum().detach().cpu()),
        "parent_total": float(parent.numel()),
        "normalized_margin_sum": float(normalized_gap.sum().detach().cpu()),
        "normalized_margin_total": float(normalized_gap.numel()),
    }


def planner_anchor_geometry_sums(planner) -> dict[str, float]:
    """Evaluate the shared abnormal/active/positive anchor hierarchy."""

    curvature = float(planner.curvature)
    global_points = expmap0(
        planner.global_state_anchors[1:2], curvature
    ).unsqueeze(0)
    group_points = expmap0(
        planner.group_state_anchors[:, GROUP_ACTIVE], curvature
    ).unsqueeze(0)
    observation_points = expmap0(
        planner.observation_state_anchors[:, STATE_POSITIVE], curvature
    ).unsqueeze(0)
    return hierarchy_geometry_sums(
        global_points,
        group_points,
        observation_points,
        planner._abnormal_mapping,
        curvature=curvature,
        radial_margin=float(planner.radial_margin),
        parent_margin=float(planner.parent_margin),
    )


def finalize_geometry_sums(values: Mapping[str, float]) -> dict[str, float]:
    """Convert additive values to the three reported diagnostics."""

    return {
        "radial_accuracy": float(values["radial_pass"])
        / max(float(values["radial_total"]), 1.0),
        "parent_accuracy": float(values["parent_pass"])
        / max(float(values["parent_total"]), 1.0),
        "normalized_margin": float(values["normalized_margin_sum"])
        / max(float(values["normalized_margin_total"]), 1.0),
    }
