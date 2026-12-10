from __future__ import annotations

import unittest
from types import SimpleNamespace
import torch

from geoplan_mllm.trainer import GroundedStageTrainer


class _CapturingStageCModel:
    def __init__(self) -> None:
        self.received: dict | None = None
        self.backend = SimpleNamespace(tokenizer=object())

    def forward_stage_c(self, **kwargs):
        self.received = kwargs
        labels = kwargs["language_labels"]
        batch, length = labels.shape
        logits = torch.zeros(batch, length, 5, requires_grad=True)
        return {
            "language_output": SimpleNamespace(
                logits=logits,
                loss=logits.sum() * 0.0,
            ),
            "language_labels": labels,
            "parent_logits": torch.zeros_like(logits),
            "execution": {
                "active_condition_mask": torch.zeros(batch, 13, dtype=torch.bool)
            },
            "gradient_mask": torch.zeros(batch, 13, dtype=torch.bool),
        }


class StageCTrainingContractTests(unittest.TestCase):
    def test_stage_c_rejects_unreported_parent_preservation(self) -> None:
        trainer = object.__new__(GroundedStageTrainer)
        trainer.model = _CapturingStageCModel()
        trainer.threshold_policy = object()
        trainer.config = {
            "stage_c": {
                "language_objective": "full_report_predicted_authorization_v1",
                "credit_mode": "all_predicted_authorization_v1",
                "parent_preservation_weight": 1.0,
            }
        }
        clinical = torch.zeros(1, 14, dtype=torch.long)
        batch = {
            "images": torch.zeros(1, 3, 2, 2),
            "input_ids": torch.ones(1, 4, dtype=torch.long),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "language_labels": torch.tensor([[-100, 1, 2, 3]]),
            "clinical_labels": clinical,
        }
        with self.assertRaisesRegex(
            ValueError, "parent_preservation_weight=0.0"
        ):
            trainer._stage_c_loss(batch)

    def test_full_report_objective_uses_predicted_authorization_without_parent(self) -> None:
        trainer = object.__new__(GroundedStageTrainer)
        trainer.model = _CapturingStageCModel()
        trainer.threshold_policy = object()
        trainer.config = {
            "stage_c": {
                "language_objective": "full_report_predicted_authorization_v1",
                "credit_mode": "all_predicted_authorization_v1",
                "parent_preservation_weight": 0.0,
            }
        }
        batch = {
            "images": torch.zeros(1, 3, 2, 2),
            "input_ids": torch.ones(1, 4, dtype=torch.long),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "language_labels": torch.tensor([[-100, 1, 2, 3]]),
            "clinical_labels": torch.zeros(1, 14, dtype=torch.long),
        }
        _, details = trainer._stage_c_loss(batch)
        self.assertEqual(
            trainer.model.received["credit_mode"],
            "all_predicted_authorization_v1",
        )
        self.assertFalse(trainer.model.received["return_parent_logits"])
        self.assertEqual(
            details["language_objective"],
            "full_report_predicted_authorization_v1",
        )


if __name__ == "__main__":
    unittest.main()
