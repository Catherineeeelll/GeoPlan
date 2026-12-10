from __future__ import annotations

import unittest

import torch

from geoplan_mllm.anatomy_grounding import AnatomyAwareEvidencePooler
from geoplan_mllm.grounded_planner import (
    GroundedLorentzPlanner,
    GroundedThresholdPolicy,
    apply_grounded_gate,
    grounded_planner_loss,
)
from geoplan_mllm.grounded_core import (
    AnatomyGroundedGeoPlanCore,
    formal_execution_payload,
)


def _provenance() -> dict:
    return {
        "schema": "paper_locked_test",
        "calibration_split": "validation_locked",
        "test_accessed": False,
    }


class PaperLockedContractTests(unittest.TestCase):
    def test_registered_objective_matches_main_paper_factorization(self) -> None:
        plan = {
            "loss_global": torch.tensor(1.0),
            "loss_group_state": torch.tensor(2.0),
            "loss_observation": torch.tensor(3.0),
            "loss_group_consistency": torch.tensor(4.0),
            "loss_no_finding_conflict": torch.tensor(5.0),
            "loss_radial_relation": torch.tensor(6.0),
            "loss_parent_relation": torch.tensor(7.0),
            "loss_visual_plan": torch.tensor(8.0),
        }
        expected = 1.0 + 2.0 + 3.0 + 0.1 * (4.0 + 5.0)
        expected += 0.05 * (6.0 + 2.0 * 7.0) + 0.1 * 8.0
        self.assertAlmostEqual(
            float(grounded_planner_loss(plan)), expected, places=6
        )

    def test_exact_three_level_state_anchor_shapes(self) -> None:
        planner = GroundedLorentzPlanner(16, plan_dimension=8)
        self.assertEqual(tuple(planner.global_state_anchors.shape), (3, 8))
        self.assertEqual(tuple(planner.group_state_anchors.shape), (5, 3, 8))
        self.assertEqual(
            tuple(planner.observation_state_anchors.shape), (14, 4, 8)
        )
        parameter_names = {name for name, _ in planner.named_parameters()}
        self.assertFalse(any("severity" in name for name in parameter_names))
        self.assertFalse(any("confidence" in name for name in parameter_names))

    def test_categorical_state_loss_updates_every_state_anchor(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=16,
            evidence_dimension=16,
            plan_dimension=8,
            num_attention_heads=4,
        )
        labels = torch.tensor(
            [
                [0] * 13 + [1],
                [1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 0],
                [3] * 13 + [0],
            ],
            dtype=torch.long,
        )
        output = core(torch.randn(3, 11, 16), labels=labels)
        grounded_planner_loss(output.plan).backward()
        for anchors in (
            core.planner.global_state_anchors,
            core.planner.group_state_anchors,
            core.planner.observation_state_anchors,
        ):
            self.assertIsNotNone(anchors.grad)
            self.assertTrue(bool(torch.isfinite(anchors.grad).all()))
            per_state = anchors.grad.abs().sum(dim=-1)
            self.assertTrue(bool((per_state > 0).all()))

    def test_patient_plan_remains_separate_at_all_three_levels(self) -> None:
        pooler = AnatomyAwareEvidencePooler(16, 16, num_attention_heads=4)
        planner = GroundedLorentzPlanner(16, plan_dimension=8)
        output = planner(pooler(torch.randn(2, 11, 16)))
        self.assertEqual(tuple(output["global_plan_tangent"].shape), (2, 1, 8))
        self.assertEqual(tuple(output["group_plan_tangent"].shape), (2, 5, 8))
        self.assertEqual(
            tuple(output["condition_plan_tangent"].shape), (2, 14, 8)
        )
        self.assertEqual(
            tuple(output["condition_continuous_evidence"].shape), (2, 14, 16)
        )

    def test_p_g_u_gate_is_elementwise_and(self) -> None:
        policy = GroundedThresholdPolicy(
            positive_thresholds=(0.5,) * 13,
            grounding_thresholds=(0.6,) * 13,
            reliability_thresholds=(0.7,) * 13,
            precision_floors=(0.5,) * 13,
            calibration_provenance=_provenance(),
        )
        plan = {
            "positive_probability": torch.zeros(1, 14),
            "visual_plan_agreement": torch.ones(1, 14),
            "cross_level_support": torch.ones(1, 13),
            "no_finding_hierarchy_conflict": torch.zeros(1, dtype=torch.bool),
        }
        plan["positive_probability"][0, 0] = 0.9
        plan["positive_probability"][0, 13] = 0.9
        plan["no_finding_hierarchy_conflict"][0] = True
        gated = apply_grounded_gate(plan, policy)
        self.assertTrue(bool(gated["active_condition_mask"][0, 0]))
        self.assertTrue(bool(gated["plan_no_finding_authorization_conflict"][0]))
        plan["cross_level_support"][0, 0] = 0.69
        gated = apply_grounded_gate(plan, policy)
        self.assertFalse(bool(gated["active_condition_mask"][0, 0]))
        self.assertFalse(bool(gated["plan_no_finding_authorization_conflict"][0]))
        self.assertTrue(bool(gated["plan_no_finding_hierarchy_conflict"][0]))

    def test_audit_plan_exports_all_three_levels(self) -> None:
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=8,
            evidence_dimension=8,
            plan_dimension=4,
            num_attention_heads=2,
        )(torch.randn(1, 9, 8))
        policy = GroundedThresholdPolicy(
            positive_thresholds=(0.5,) * 13,
            grounding_thresholds=(0.5,) * 13,
            reliability_thresholds=(0.5,) * 13,
            precision_floors=(0.5,) * 13,
            calibration_provenance=_provenance(),
        )
        audit = formal_execution_payload(core, policy)["audit_plan"][0]
        self.assertEqual(set(audit), {"global", "groups", "observations"})
        self.assertEqual(len(audit["groups"]), 5)
        self.assertEqual(len(audit["observations"]), 14)
        no_finding = audit["observations"][-1]
        self.assertNotIn("cross_level_support", no_finding)
        self.assertIn("normal_hierarchy_consistency", no_finding)
        self.assertIn("hierarchy_conflict_probability", no_finding)
        self.assertIn("hierarchy_conflict", no_finding)
        self.assertIn("authorization_conflict", no_finding)


if __name__ == "__main__":
    unittest.main()
