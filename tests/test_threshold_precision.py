from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import torch

from geoplan_mllm import ceiling_analysis
from geoplan_mllm.grounded_calibration import (
    build_threshold_policy,
    load_threshold_policy,
    planner_audit,
    save_threshold_policy,
    select_condition_thresholds,
)
from geoplan_mllm.grounded_planner import apply_grounded_gate
from geoplan_mllm.plan_schema import CHEXPERT_LABELS
from tools import audit_stage_b_ceiling


@pytest.mark.parametrize("score_axis", [0, 1, 2], ids=["positive", "grounding", "support"])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA is unavailable"
    )),
])
def test_calibrated_boundary_survives_gate_policy_roundtrip_and_audit(
    tmp_path, monkeypatch, score_axis, device
):
    # With 25 values, the 24-quantile search interpolates between adjacent
    # representable scores. Rounding the chosen threshold down admits a false
    # positive even though calibration found a precision-1.0 operating point.
    adjacent = np.empty(25, dtype=np.float32)
    adjacent[0] = 0.5
    for index in range(1, len(adjacent)):
        adjacent[index] = np.nextafter(adjacent[index - 1], np.float32(1.0))
    scores = [np.ones((25, 13), dtype=np.float32) for _ in range(3)]
    scores[score_axis][:, 0] = adjacent
    targets = np.zeros((25, 13), dtype=bool)
    targets[2:, 0] = True
    floors = np.ones(13)
    positive, grounding, support, summaries = select_condition_thresholds(
        *scores, targets, precision_floors=floors
    )
    policy = build_threshold_policy(
        positive_thresholds=positive,
        grounding_thresholds=grounding,
        reliability_thresholds=support,
        precision_floors=floors,
        provenance={
            "schema": "geoplan_calibration_provenance_v1",
            "calibration_split": "validation_locked",
            "test_accessed": False,
        },
        enabled_conditions=np.asarray([row["eligible"] for row in summaries]),
    )
    assert summaries[0]["predicted"] == 23
    assert summaries[0]["precision"] == 1.0

    plan = {
        "positive_probability": torch.tensor(np.pad(scores[0], ((0, 0), (0, 1))), device=device),
        "visual_plan_agreement": torch.tensor(np.pad(scores[1], ((0, 0), (0, 1))), device=device),
        "cross_level_support": torch.tensor(scores[2], device=device),
        "no_finding_hierarchy_conflict": torch.zeros(25, dtype=torch.bool, device=device),
    }
    active = apply_grounded_gate(plan, policy)["active_condition_mask"].cpu().numpy()
    np.testing.assert_array_equal(active, targets)
    audit = planner_audit(active, targets)
    assert audit["per_condition"][0]["precision"] == summaries[0]["precision"]
    assert audit["unsupported_positive_count"] == 0

    # Existing v1 JSON retains the calibrated boundary: loading a policy must
    # not require recalibration or alter which validation entries are active.
    policy_path = tmp_path / "threshold_policy.json"
    save_threshold_policy(policy, policy_path)
    reloaded = load_threshold_policy(policy_path)
    assert json.loads(policy_path.read_text(encoding="utf-8"))["schema"] == (
        "geoplan_grounded_threshold_policy_v1"
    )
    assert reloaded == policy
    reloaded_active = apply_grounded_gate(plan, reloaded)["active_condition_mask"].cpu().numpy()
    np.testing.assert_array_equal(reloaded_active, active)

    # Exercise the actual CLI's saved-mask audit rather than duplicating its
    # threshold comparison. Only unrelated external NLG scoring is replaced.
    monkeypatch.setattr(ceiling_analysis, "compute_nlg_metrics", lambda *args, **kwargs: {})
    rows = [
        {
            "manifest_index": index,
            "reference": (
                "enlarged cardiomediastinal silhouette."
                if targets[index, 0] else "no acute disease."
            ),
            "prediction": "no acute disease.",
        }
        for index in range(len(targets))
    ]
    parent_jsonl = tmp_path / "parent.jsonl"
    parent_jsonl.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    parent_states = tmp_path / "parent_states.npz"
    reference_states = np.pad(targets.astype(np.int64), ((0, 0), (0, 1)))
    np.savez(
        parent_states,
        reference_states=reference_states,
        prediction_states=np.zeros_like(reference_states),
    )
    planner_npz = tmp_path / "planner.npz"
    np.savez(
        planner_npz,
        positive_probability=scores[0],
        visual_plan_agreement=scores[1],
        cross_level_support=scores[2],
        active_mask=reloaded_active,
        targets=targets,
    )
    planner_metadata = tmp_path / "planner.json"
    planner_metadata.write_text(json.dumps({
        "test_accessed": False,
        "locked_manifest_indices": list(range(len(targets))),
        "planner_audit": audit,
    }), encoding="utf-8")
    output = tmp_path / "ceiling.json"
    monkeypatch.setattr(sys, "argv", [
        "audit_stage_b_ceiling",
        "--parent-jsonl", str(parent_jsonl),
        "--parent-states", str(parent_states),
        "--planner-npz", str(planner_npz),
        "--planner-metadata", str(planner_metadata),
        "--threshold-policy", str(policy_path),
        "--output", str(output),
    ])
    assert audit_stage_b_ceiling.main() == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    condition_audit = result["planner_audit"]["precision_floors"][CHEXPERT_LABELS[0]]
    assert condition_audit["passed"]
    assert condition_audit["actual_precision"] == 1.0
