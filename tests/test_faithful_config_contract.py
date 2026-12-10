from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

from geoplan_mllm.config import load_config
from geoplan_mllm.protocol import semantic_config_payload


ROOT = Path(__file__).resolve().parents[1]


class FaithfulConfigContractTests(unittest.TestCase):
    def test_complete_locked_manifests_are_packaged(self) -> None:
        for split, expected in (("val", 2130), ("test", 3858)):
            path = ROOT / "data" / "protocol" / f"locked_{split}_sample_v1.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["split"], split)
            self.assertEqual(payload["sample_unit"], "image_report_entry")
            self.assertEqual(payload["indices"], list(range(expected)))

    def test_formal_stage_contracts_are_explicit(self) -> None:
        for stage, name in {
            "A": "stage_a_report_adaptation.yaml",
            "B": "stage_b_lorentz_planner.yaml",
            "C": "stage_c_condition_execution.yaml",
        }.items():
            config = load_config(ROOT / "configs" / name)
            self.assertEqual(config["experiment"]["seed"], 42)
            self.assertFalse(config["experiment"]["test_accessed"])
            self.assertEqual(config["training"]["stage"], stage)
            self.assertEqual(config["training"]["scheduler"], "cosine")
            self.assertEqual(config["training"]["warmup_updates"], 500)
            self.assertEqual(config["training"]["batch_size"], 1)
            self.assertEqual(
                config["training"]["gradient_accumulation_steps"], 16
            )
            self.assertEqual(
                config["protocol"]["expected_annotation_rows"],
                {"train": 270790, "val": 2130, "test": 3858},
            )
            self.assertEqual(
                config["protocol"]["expected_usable_samples"],
                {"train": 270745, "val": 2130, "test": 3858},
            )
            expected_passes = {"A": 3, "B": 8, "C": 3}[stage]
            stage_config = config[f"stage_{stage.lower()}"]
            self.assertEqual(stage_config["passes"], expected_passes)
            self.assertEqual(
                stage_config["max_samples"], 270745 * expected_passes
            )
        self.assertEqual(
            load_config(ROOT / "configs" / "stage_b_lorentz_planner.yaml")[
                "planner_loss"
            ],
            {
                "global_state_weight": 1.0,
                "group_state_weight": 1.0,
                "observation_state_weight": 1.0,
                "consistency_weight": 0.1,
                "hierarchy_weight": 0.05,
                "parent_relation_weight": 2.0,
                "visual_plan_weight": 0.1,
            },
        )
        stage_c = load_config(
            ROOT / "configs" / "stage_c_condition_execution.yaml"
        )["stage_c"]
        self.assertEqual(
            stage_c["language_objective"],
            "full_report_predicted_authorization_v1",
        )
        self.assertEqual(
            stage_c["credit_mode"], "all_predicted_authorization_v1"
        )
        self.assertEqual(stage_c["parent_preservation_weight"], 0.0)

    def test_environment_paths_do_not_change_semantic_hash(self) -> None:
        path = ROOT / "configs" / "stage_a_report_adaptation.yaml"
        before = load_config(path)
        old_data_root = os.environ.get("GEOPLAN_DATA_ROOT")
        try:
            os.environ["GEOPLAN_DATA_ROOT"] = str(ROOT / "runtime_data_elsewhere")
            after = load_config(path)
        finally:
            if old_data_root is None:
                os.environ.pop("GEOPLAN_DATA_ROOT", None)
            else:
                os.environ["GEOPLAN_DATA_ROOT"] = old_data_root
        self.assertEqual(semantic_config_payload(before), semantic_config_payload(after))

    def test_full_validation_script_materializes_the_final_candidate_lock(self) -> None:
        script = (ROOT / "scripts" / "run_faithful_full_validation.sh").read_text(
            encoding="utf-8"
        )
        gate_position = script.index("--gate C-final")
        lock_position = script.index("tools/lock_validation_candidate.py")
        self.assertGreater(lock_position, gate_position)
        self.assertIn("locked_validation_candidate.json", script[lock_position:])


if __name__ == "__main__":
    unittest.main()
