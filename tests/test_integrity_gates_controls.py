from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np
import torch

from geoplan_mllm.analysis_controls import (
    analysis_execution_payload,
)
from geoplan_mllm.grounded_calibration import (
    calibrate_threshold_policy,
    planner_audit,
)
from geoplan_mllm.grounded_planner import (
    GroundedThresholdPolicy,
    apply_grounded_gate,
)
from geoplan_mllm.grounded_core import AnatomyGroundedGeoPlanCore
from geoplan_mllm.integrity import (
    OFFICIAL_LLAVA_RAD_COMMIT,
    verify_official_llava_rad,
)
from geoplan_mllm.stage_gates import (
    stage_a_gate,
    stage_c_generation_gate,
)


ROOT = Path(__file__).resolve().parents[1]


def _provenance() -> dict[str, object]:
    return {
        "schema": "geoplan_calibration_v1",
        "calibration_split": "train",
        "test_accessed": False,
    }


class IntegrityGateControlTests(unittest.TestCase):
    def test_third_party_source_is_untouched(self) -> None:
        source_root = Path(
            os.environ.get(
                "GEOPLAN_LLAVA_SOURCE_ROOT",
                ROOT / "third_party" / "llava-rad",
            )
        )
        if not source_root.is_dir():
            self.skipTest("External LLaVA-Rad source is not installed")
        audit = verify_official_llava_rad(source_root)
        self.assertTrue(audit["untouched"], audit["failures"])
        self.assertEqual(audit["official_commit"], OFFICIAL_LLAVA_RAD_COMMIT)
        if audit["detected_commit"] is not None:
            self.assertEqual(audit["detected_commit"], OFFICIAL_LLAVA_RAD_COMMIT)

    def test_triple_gate_and_no_finding_conflict(self) -> None:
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
            "no_finding_hierarchy_conflict": torch.ones(1, dtype=torch.bool),
        }
        plan["positive_probability"][0, 0] = 0.9
        plan["positive_probability"][0, 13] = 0.9
        gated = apply_grounded_gate(plan, policy)
        self.assertTrue(bool(gated["active_condition_mask"][0, 0]))
        self.assertTrue(bool(gated["no_finding_conflict"][0]))
        plan["visual_plan_agreement"][0, 0] = 0.1
        gated = apply_grounded_gate(plan, policy)
        self.assertFalse(bool(gated["active_condition_mask"][0, 0]))
        self.assertFalse(bool(gated["no_finding_conflict"][0]))
        self.assertTrue(bool(gated["plan_no_finding_hierarchy_conflict"][0]))
        plan["oracle_state"] = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "oracle"):
            apply_grounded_gate(plan, policy)

    def test_per_condition_calibration_and_rare_common_audit(self) -> None:
        rng = np.random.default_rng(3)
        targets = rng.random((300, 13)) < np.linspace(0.05, 0.45, 13)
        positive = targets * 0.75 + rng.random((300, 13)) * 0.35
        grounding = targets * 0.60 + rng.random((300, 13)) * 0.50
        reliability = targets * 0.65 + rng.random((300, 13)) * 0.45
        policy = calibrate_threshold_policy(
            positive,
            grounding,
            reliability,
            targets,
            precision_floors=np.full(13, 0.5),
            provenance=_provenance(),
        )
        policy.validate()
        active = (
            (positive >= np.asarray(policy.positive_thresholds))
            & (grounding >= np.asarray(policy.grounding_thresholds))
            & (reliability >= np.asarray(policy.reliability_thresholds))
        )
        audit = planner_audit(active, targets)
        self.assertIn("unsupported_positive_rate", audit)
        self.assertEqual(len(audit["per_condition"]), 13)
        self.assertIn("rare_conditions", audit)
        self.assertIn("common_conditions", audit)

    def test_null_shuffle_oracle_controls_are_analysis_only(self) -> None:
        policy = GroundedThresholdPolicy(
            positive_thresholds=(0.0,) * 13,
            grounding_thresholds=(0.0,) * 13,
            reliability_thresholds=(0.0,) * 13,
            precision_floors=(0.5,) * 13,
            calibration_provenance=_provenance(),
        )
        core = AnatomyGroundedGeoPlanCore(
            visual_dimension=8,
            evidence_dimension=8,
            plan_dimension=4,
            num_attention_heads=2,
        )(torch.randn(2, 9, 8))
        with self.assertRaisesRegex(ValueError, "analysis_only"):
            analysis_execution_payload(
                core, policy, control="null", analysis_only=False
            )
        null = analysis_execution_payload(
            core, policy, control="null", analysis_only=True
        )
        self.assertFalse(bool(null["active_condition_mask"].any()))
        shuffled = analysis_execution_payload(
            core, policy, control="shuffle", analysis_only=True
        )
        self.assertEqual(tuple(shuffled["active_condition_mask"].shape), (2, 13))
        oracle_labels = torch.zeros(2, 14, dtype=torch.long)
        oracle_labels[0, 4] = 1
        oracle = analysis_execution_payload(
            core,
            policy,
            control="oracle",
            analysis_only=True,
            oracle_labels=oracle_labels,
        )
        self.assertFalse(oracle["formal_model_result"])
        self.assertTrue(bool(oracle["active_condition_mask"][0, 4]))

    def test_stage_gates_fail_closed_without_real_metric_improvement(self) -> None:
        baseline = {
            "ce_f1": 0.47,
            "BLEU_1": 0.39,
            "BLEU_4": 0.09,
            "METEOR": 0.16,
            "ROUGE_L": 0.27,
            "unique_report_ratio": 0.8,
            "top_template_ratio": 0.05,
            "mean_report_words": 35.0,
            "early_eos_rate": 0.01,
        }
        candidate = dict(baseline)
        for key in ("BLEU_1", "BLEU_4", "METEOR", "ROUGE_L"):
            candidate[key] -= 0.001
        settings = {
            "unique_report_ratio_floor": 0.1,
            "top_template_ratio_ceiling": 0.25,
            "mean_report_words_floor": 20.0,
            "early_eos_rate_ceiling": 0.1,
        }
        self.assertFalse(
            stage_a_gate(candidate, baseline, settings, preflight=True)["passed"]
        )
        candidate.update(
            {
                "unsupported_positive_rate": 0.5,
                "report_nf_c": 0.0,
            }
        )
        baseline["report_nf_c"] = 0.0
        self.assertFalse(
            stage_c_generation_gate(
                candidate,
                baseline,
                {**settings, "unsupported_positive_rate_maximum": 0.25},
                final=False,
            )["passed"]
        )


if __name__ == "__main__":
    unittest.main()
