from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from geoplan_mllm.anatomy_grounding import AnatomyAwareEvidencePooler
from geoplan_mllm.evaluation.clinical_metrics import compute_chexbert_metrics_from_states
from geoplan_mllm.grounded_planner import (
    GroundedLorentzPlanner,
    GroundedThresholdPolicy,
    apply_grounded_gate,
)
from geoplan_mllm.plan_schema import (
    CHEXPERT_LABELS,
    GLOBAL_ABNORMAL,
    GROUP_ACTIVE,
    GROUP_NAMES,
    NO_FINDING_INDEX,
    STATE_NEGATIVE,
    STATE_POSITIVE,
    global_targets_from_labels,
    group_targets_from_labels,
)


class NoFindingDeviceCompatibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(19)
        self.device_index = CHEXPERT_LABELS.index("SUPPORT_DEVICES")
        self.device_group = GROUP_NAMES.index("DEVICES")
        self.pathology_index = CHEXPERT_LABELS.index("EDEMA")
        pooler = AnatomyAwareEvidencePooler(8, 8, num_attention_heads=2)
        self.grounding = pooler(torch.randn(1, 9, 8))
        self.planner = GroundedLorentzPlanner(8, plan_dimension=4)
        self.policy = GroundedThresholdPolicy(
            positive_thresholds=(0.9,) * 13,
            grounding_thresholds=(0.0,) * 13,
            reliability_thresholds=(0.9,) * 13,
            precision_floors=(0.5,) * 13,
            calibration_provenance={
                "schema": "test",
                "calibration_split": "validation_locked",
                "test_accessed": False,
            },
        )

    @staticmethod
    def _logits(targets: torch.Tensor, classes: int) -> torch.Tensor:
        logits = torch.full((*targets.shape, classes), -8.0)
        return logits.scatter(-1, targets.unsqueeze(-1), 8.0).requires_grad_()

    def _controlled_plan(self, *, pathology: bool = False, no_finding: bool = True):
        labels = torch.full((1, len(CHEXPERT_LABELS)), STATE_NEGATIVE)
        labels[0, self.device_index] = STATE_POSITIVE
        if no_finding:
            labels[0, NO_FINDING_INDEX] = STATE_POSITIVE
        if pathology:
            labels[0, self.pathology_index] = STATE_POSITIVE
        global_targets = global_targets_from_labels(labels)
        group_targets = group_targets_from_labels(labels)
        logits = (
            self._logits(global_targets, 3),
            self._logits(group_targets, 3),
            self._logits(labels, 4),
        )
        # Fix only state logits; exercise the real planner forward and losses.
        with patch.object(self.planner, "_state_induction", return_value=logits):
            plan = self.planner(self.grounding, labels=labels)
        return labels, plan, logits

    def test_device_and_no_finding_are_compatible_without_changing_targets(self) -> None:
        labels, plan, logits = self._controlled_plan()
        self.assertEqual(int(global_targets_from_labels(labels)[0]), GLOBAL_ABNORMAL)
        self.assertEqual(
            int(group_targets_from_labels(labels)[0, self.device_group]), GROUP_ACTIVE
        )
        self.assertLess(float(plan["loss_state"]), 1e-5)
        self.assertLess(float(plan["loss_no_finding_conflict"]), 1e-5)
        self.assertGreater(float(plan["no_finding_hierarchy_consistency"][0]), 0.999)
        self.assertFalse(bool(plan["no_finding_hierarchy_conflict"][0]))
        gated = apply_grounded_gate(plan, self.policy)
        self.assertTrue(bool(gated["active_condition_mask"][0, self.device_index]))
        self.assertEqual(int(gated["active_condition_mask"].sum()), 1)
        self.assertFalse(bool(gated["plan_no_finding_authorization_conflict"][0]))
        self.assertFalse(bool(gated["plan_no_finding_hierarchy_conflict"][0]))
        gradients = torch.autograd.grad(plan["loss_no_finding_conflict"], logits[1:])
        self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))
        self.assertEqual(float(gradients[0][0, self.device_group].abs().sum()), 0.0)

    def test_pathology_with_devices_still_conflicts_with_no_finding(self) -> None:
        labels, plan, logits = self._controlled_plan(pathology=True)
        self.assertLess(float(plan["loss_state"]), 1e-5)
        self.assertGreater(float(plan["loss_no_finding_conflict"]), 0.999)
        self.assertTrue(bool(plan["no_finding_hierarchy_conflict"][0]))
        gated = apply_grounded_gate(plan, self.policy)
        self.assertTrue(bool(gated["active_condition_mask"][0, self.device_index]))
        self.assertTrue(bool(gated["active_condition_mask"][0, self.pathology_index]))
        self.assertTrue(bool(gated["plan_no_finding_authorization_conflict"][0]))
        self.assertTrue(bool(gated["plan_no_finding_hierarchy_conflict"][0]))
        group_gradient, observation_gradient = torch.autograd.grad(
            plan["loss_no_finding_conflict"], logits[1:]
        )
        self.assertGreater(
            float(observation_gradient[0, NO_FINDING_INDEX, STATE_POSITIVE]), 0.0
        )
        active_pathology_groups = group_targets_from_labels(labels)[0] == GROUP_ACTIVE
        active_pathology_groups[self.device_group] = False
        self.assertGreater(
            float(group_gradient[0, active_pathology_groups, GROUP_ACTIVE].sum()), 0.0
        )

    def test_device_authorization_still_requires_each_p_g_u_threshold(self) -> None:
        _, plan, _ = self._controlled_plan()
        expected_support = (
            plan["global_probabilities"][0, GLOBAL_ABNORMAL]
            * plan["group_probabilities"][0, self.device_group, GROUP_ACTIVE]
        )
        self.assertTrue(torch.equal(
            plan["cross_level_support"][0, self.device_index], expected_support
        ))
        policy = GroundedThresholdPolicy(
            positive_thresholds=self.policy.positive_thresholds,
            grounding_thresholds=(0.6,) * 13,
            reliability_thresholds=self.policy.reliability_thresholds,
            precision_floors=self.policy.precision_floors,
            calibration_provenance=self.policy.calibration_provenance,
        )
        gate_plan = {**plan, "visual_plan_agreement": torch.ones(1, 14)}
        self.assertTrue(bool(apply_grounded_gate(gate_plan, policy)[
            "active_condition_mask"
        ][0, self.device_index]))
        for key in ("positive_probability", "visual_plan_agreement", "cross_level_support"):
            with self.subTest(score=key):
                changed = {**gate_plan, key: gate_plan[key].clone()}
                changed[key][0, self.device_index] = 0.0
                self.assertFalse(bool(apply_grounded_gate(changed, policy)[
                    "active_condition_mask"
                ][0, self.device_index]))

    def test_pathology_without_positive_no_finding_has_no_conflict_penalty(self) -> None:
        _, plan, _ = self._controlled_plan(pathology=True, no_finding=False)
        self.assertLess(float(plan["loss_no_finding_conflict"]), 1e-5)
        gated = apply_grounded_gate(plan, self.policy)
        self.assertFalse(bool(gated["plan_no_finding_authorization_conflict"][0]))
        self.assertFalse(bool(gated["plan_no_finding_hierarchy_conflict"][0]))

    def test_report_nf_c_keeps_the_paper_scope_including_devices(self) -> None:
        labels, _, _ = self._controlled_plan()
        states = labels.numpy()
        metrics = compute_chexbert_metrics_from_states(states, states.copy())
        self.assertEqual(metrics["ce_f1"], 1.0)
        self.assertEqual(metrics["report_nf_c"], 1.0)


if __name__ == "__main__":
    unittest.main()
