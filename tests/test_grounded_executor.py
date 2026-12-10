from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from geoplan_mllm.grounded_dual_executor import (
    GroundedConditionAdapterLinear,
    GroundedExecutionState,
)


def _adapter() -> GroundedConditionAdapterLinear:
    torch.manual_seed(11)
    module = GroundedConditionAdapterLinear(
        nn.Linear(7, 5, bias=False),
        num_conditions=3,
        evidence_dimension=4,
        rank=2,
        alpha=4.0,
        dropout=0.0,
        max_composed_norm=0.25,
    )
    with torch.no_grad():
        module.condition_b.normal_(std=0.1)
    return module


class GroundedExecutorTests(unittest.TestCase):
    def test_relevance_is_factorized_and_parameter_bounded(self) -> None:
        module = _adapter()
        self.assertFalse(hasattr(module, "token_relevance"))
        trainable = sum(
            parameter.numel()
            for name, parameter in module.named_parameters()
            if not name.startswith("base.")
        )
        unfactorized_relevance = (
            module.num_conditions
            * module.evidence_dimension
            * module.in_features
        )
        self.assertLess(trainable, 4 * unfactorized_relevance)

    def test_null_plan_is_exact_identity(self) -> None:
        module = _adapter()
        inputs = torch.randn(2, 4, 7)
        expected = module.base(inputs)
        module.set_execution_state(None)
        actual = module(inputs)
        self.assertTrue(torch.equal(actual, expected))

    def test_inactive_conditions_are_exact_identity(self) -> None:
        module = _adapter()
        inputs = torch.randn(2, 4, 7)
        state = GroundedExecutionState(
            active_mask=torch.zeros(2, 3, dtype=torch.bool),
            condition_evidence=torch.randn(2, 3, 4),
            gate_strength=torch.ones(2, 3),
        )
        module.set_execution_state(state)
        self.assertTrue(torch.equal(module(inputs), module.base(inputs)))

    def test_condition_specific_gradient_isolation(self) -> None:
        module = _adapter()
        inputs = torch.randn(1, 3, 7, requires_grad=True)
        module.set_execution_state(
            GroundedExecutionState(
                active_mask=torch.tensor([[True, True, False]]),
                condition_evidence=torch.randn(1, 3, 4),
                gate_strength=torch.ones(1, 3),
                gradient_mask=torch.tensor([[True, False, False]]),
            )
        )
        module(inputs).sum().backward()
        self.assertGreater(float(module.condition_b.grad[0].abs().sum()), 0.0)
        self.assertEqual(float(module.condition_b.grad[1].abs().sum()), 0.0)
        self.assertEqual(float(module.condition_b.grad[2].abs().sum()), 0.0)

    def test_multi_condition_composition_is_normalized_and_bounded(self) -> None:
        module = _adapter()
        inputs = torch.randn(2, 5, 7)
        module.set_execution_state(
            GroundedExecutionState(
                active_mask=torch.ones(2, 3, dtype=torch.bool),
                condition_evidence=torch.randn(2, 3, 4),
                gate_strength=torch.ones(2, 3),
            )
        )
        residual = module(inputs) - module.base(inputs)
        self.assertTrue(bool(torch.isfinite(residual).all()))
        self.assertLessEqual(
            float(residual.float().norm(dim=-1).max()),
            module.max_composed_norm + 1e-5,
        )

    def test_beam_expansion_repeats_mask_and_evidence_per_source(self) -> None:
        module = _adapter()
        source_inputs = torch.randn(2, 4, 7)
        active = torch.tensor([[True, False, False], [False, True, False]])
        evidence = torch.randn(2, 3, 4)
        gate = torch.ones(2, 3)
        module.set_execution_state(
            GroundedExecutionState(active, evidence, gate)
        )
        expanded_inputs = source_inputs.repeat_interleave(3, dim=0)
        expanded = module(expanded_inputs)
        source = module(source_inputs)
        self.assertTrue(
            torch.allclose(expanded, source.repeat_interleave(3, dim=0), atol=1e-6)
        )


if __name__ == "__main__":
    unittest.main()
