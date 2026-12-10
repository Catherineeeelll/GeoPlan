from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from geoplan_mllm.backends.llava_rad import (
    GroundedGeoPlanLlavaRad,
    LlavaRadBackend,
)
from geoplan_mllm.grounded_checkpoint import (
    CHECKPOINT_SCHEMA,
    checkpoint_payload,
    load_grounded_checkpoint,
    resume_lineage,
    save_grounded_checkpoint,
)
from geoplan_mllm.grounded_dual_executor import (
    GroundedConditionAdapterLinear,
    GroundedExecutionState,
)
from geoplan_mllm.grounded_core import anatomy_grounded_plan_loss
from geoplan_mllm.language_adapter import LoRALinear
from geoplan_mllm.protocol import validate_locked_decoding
from geoplan_mllm.report_normalization import clean_promptmrg_mimic_report
from geoplan_mllm.runtime import build_loader


ROOT = Path(__file__).resolve().parents[1]


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.v_proj = nn.Linear(8, 8, bias=False)


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _TinyDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Layer(), _Layer()])
        self.config = types.SimpleNamespace(hidden_size=8)

    def get_model(self):
        return self


class _TinyBackend(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _TinyDecoder()

    @property
    def visual_hidden_size(self) -> int:
        return 8

    @property
    def visual_device(self) -> torch.device:
        return next(self.model.parameters()).device

    def freeze(self) -> None:
        self.model.requires_grad_(False)
        self.model.eval()


def _tiny_model() -> GroundedGeoPlanLlavaRad:
    return GroundedGeoPlanLlavaRad(
        _TinyBackend(),
        evidence_dimension=8,
        plan_dimension=4,
        anatomy_attention_heads=2,
        language_lora_rank=2,
        language_lora_alpha=2,
        language_lora_dropout=0,
        executor_rank=2,
        executor_alpha=2,
        executor_dropout=0,
        executor_last_n_layers=1,
    )


class CheckpointScopeProtocolTests(unittest.TestCase):
    def test_grounded_core_is_placed_with_visual_tower(self) -> None:
        model = _tiny_model()
        core_devices = {
            parameter.device for parameter in model.grounded_core.parameters()
        }
        self.assertEqual(core_devices, {model.backend.visual_device})

    def test_checkpoint_save_load_round_trip(self) -> None:
        model = _tiny_model()
        model.configure_trainable_stage("A")
        config = {"project_root": str(ROOT), "training": {"stage": "A"}}
        payload = checkpoint_payload(
            model,
            config=config,
            stage="A",
            samples_seen=17,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_grounded_checkpoint(path, payload)
            before = {
                key: value.clone()
                for key, value in model.language_adapter_state_dict().items()
            }
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(0.25)
            loaded = load_grounded_checkpoint(
                path, model, expected_stage="A", strict=True
            )
        self.assertEqual(loaded["schema"], CHECKPOINT_SCHEMA)
        for key, value in before.items():
            self.assertTrue(torch.equal(model.language_adapter_state_dict()[key], value))

    def test_resume_lineage_rejects_legacy_checkpoint(self) -> None:
        model = _tiny_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            torch.save({"condition_adapter": {"rank": 4}}, path)
            with self.assertRaisesRegex(RuntimeError, "Legacy executor"):
                load_grounded_checkpoint(path, model)
        with self.assertRaises(ValueError):
            resume_lineage({"schema": "v8"}, "old.pt")

    def test_v3_stage_b_is_a_valid_parent_but_v3_stage_c_is_rejected(self) -> None:
        model = _tiny_model()
        payload = checkpoint_payload(
            model,
            config={"training": {"stage": "B"}},
            stage="B",
            samples_seen=17,
        )
        payload["schema"] = "geoplan_release_checkpoint_v3"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "v3.pt"
            torch.save(payload, path)
            loaded = load_grounded_checkpoint(
                path,
                model,
                expected_stage="B",
                allow_v3_parent=True,
            )
            self.assertEqual(loaded["stage"], "B")
            with self.assertRaisesRegex(RuntimeError, "Stage C must be rerun"):
                load_grounded_checkpoint(path, model, expected_stage="B")
            payload["stage"] = "C"
            torch.save(payload, path)
            with self.assertRaisesRegex(RuntimeError, "Stage C must be rerun"):
                load_grounded_checkpoint(path, model, expected_stage="C")

    def test_planner_and_executor_parameter_scopes_do_not_overlap(self) -> None:
        model = _tiny_model()
        model.configure_trainable_stage("B")
        trainable_b = {
            name for name, value in model.named_parameters() if value.requires_grad
        }
        self.assertTrue(trainable_b)
        self.assertTrue(all(name.startswith("grounded_core.") for name in trainable_b))
        model.configure_trainable_stage("C")
        trainable_c = {
            name for name, value in model.named_parameters() if value.requires_grad
        }
        self.assertTrue(trainable_c)
        executor_suffixes = {
            "condition_a",
            "condition_b",
            "evidence_to_rank",
            "relevance_evidence",
            "relevance_hidden",
            "relevance_bias",
        }
        execution_projection_prefixes = (
            "grounded_core.planner.local_projection.",
            "grounded_core.planner.observation_plan_projection.",
            "grounded_core.planner.group_plan_projection.",
            "grounded_core.planner.global_plan_projection.",
            "grounded_core.planner.execution_norm.",
        )
        self.assertTrue(
            all(
                name.rsplit(".", 1)[-1] in executor_suffixes
                or name.startswith(execution_projection_prefixes)
                for name in trainable_c
            )
        )
        self.assertTrue(
            any(name.startswith(execution_projection_prefixes) for name in trainable_c)
        )
        self.assertTrue(trainable_b.isdisjoint(trainable_c))
        model.configure_trainable_stage("A")
        modules = list(model.modules())
        self.assertTrue(any(isinstance(item, LoRALinear) for item in modules))
        self.assertTrue(
            any(isinstance(item, GroundedConditionAdapterLinear) for item in modules)
        )

    def test_planner_only_and_executor_only_backward_gradients(self) -> None:
        model = _tiny_model()
        model.configure_trainable_stage("B")
        core_output = model.grounded_core(
            torch.randn(2, 9, 8),
            labels=torch.randint(0, 4, (2, 14)),
        )
        anatomy_grounded_plan_loss(core_output).backward()
        self.assertTrue(
            any(
                parameter.grad is not None
                for parameter in model.grounded_core.parameters()
            )
        )
        self.assertTrue(
            all(
                parameter.grad is None
                for module in model.modules()
                if isinstance(module, GroundedConditionAdapterLinear)
                for parameter in module.parameters()
                if parameter is not module.base.weight
            )
        )
        model.zero_grad(set_to_none=True)
        model.configure_trainable_stage("C")
        adapter = next(
            item
            for item in model.modules()
            if isinstance(item, GroundedConditionAdapterLinear)
        )
        adapter.set_execution_state(
            GroundedExecutionState(
                active_mask=torch.tensor([[True] + [False] * 12]),
                condition_evidence=torch.randn(1, 13, 8),
                gate_strength=torch.ones(1, 13),
            )
        )
        adapter(torch.randn(1, 3, 8)).sum().backward()
        self.assertIsNotNone(adapter.condition_b.grad)
        self.assertTrue(
            all(
                parameter.grad is None
                for name, parameter in model.grounded_core.named_parameters()
                if not name.startswith(
                    (
                        "planner.local_projection.",
                        "planner.observation_plan_projection.",
                        "planner.group_plan_projection.",
                        "planner.global_plan_projection.",
                        "planner.execution_norm.",
                    )
                )
            )
        )

    def test_stage_c_condition_evidence_projections_receive_gradients(self) -> None:
        model = _tiny_model()
        model.configure_trainable_stage("C")
        output = model.grounded_core(torch.randn(2, 9, 8))
        output.plan["condition_continuous_evidence"].square().mean().backward()
        projection_names = (
            "planner.local_projection.",
            "planner.observation_plan_projection.",
            "planner.group_plan_projection.",
            "planner.global_plan_projection.",
            "planner.execution_norm.",
        )
        projection_parameters = [
            parameter
            for name, parameter in model.grounded_core.named_parameters()
            if name.startswith(projection_names)
        ]
        frozen_parameters = [
            parameter
            for name, parameter in model.grounded_core.named_parameters()
            if not name.startswith(projection_names)
        ]
        self.assertTrue(projection_parameters)
        self.assertTrue(all(parameter.grad is not None for parameter in projection_parameters))
        self.assertTrue(all(parameter.grad is None for parameter in frozen_parameters))

    def test_executor_routes_one_gradient_path_to_condition_evidence(self) -> None:
        model = _tiny_model()
        model.configure_trainable_stage("C")
        adapter = next(
            item
            for item in model.modules()
            if isinstance(item, GroundedConditionAdapterLinear)
        )
        with torch.no_grad():
            adapter.condition_b.fill_(0.1)
        evidence = torch.randn(1, 13, 8, requires_grad=True)
        active = torch.tensor([[True] + [False] * 12])
        adapter.set_execution_state(
            GroundedExecutionState(
                active_mask=active,
                condition_evidence=evidence,
                gate_strength=torch.ones(1, 13),
                gradient_mask=active,
            )
        )
        adapter(torch.randn(1, 3, 8)).sum().backward()
        self.assertIsNotNone(evidence.grad)
        self.assertGreater(float(evidence.grad.abs().sum()), 0.0)
        self.assertTrue(torch.equal(evidence.grad[:, 1:], torch.zeros_like(evidence.grad[:, 1:])))

    def test_formal_inference_rejects_reference_and_oracle(self) -> None:
        with self.assertRaisesRegex(ValueError, "reference"):
            GroundedGeoPlanLlavaRad._reject_extras({"reference_report": "hidden"})
        with self.assertRaisesRegex(ValueError, "oracle"):
            GroundedGeoPlanLlavaRad._reject_extras({"oracle_plan": [1]})
        GroundedGeoPlanLlavaRad._reject_extras({})
        with self.assertRaisesRegex(ValueError, "Test split is locked"):
            build_loader(
                {},
                None,
                "test",
                batch_size=1,
                shuffle=False,
            )

    def test_protocol_and_normalization_golden(self) -> None:
        cleaned = clean_promptmrg_mimic_report(
            '1. Mild left opacity... 2. No "pleural-effusion".'
        )
        self.assertEqual(cleaned, "mild left opacity . no pleuraleffusion .")
        config = {
            "evaluation": {
                "num_beams": 3,
                "max_new_tokens": 160,
                "min_new_tokens": 1,
                "length_penalty": 1.0,
                "repetition_penalty": 1.0,
            }
        }
        generation = {
            "do_sample": False,
            "temperature": 0.0,
            "top_p": 1.0,
            **config["evaluation"],
        }
        self.assertEqual(validate_locked_decoding(config, generation)["num_beams"], 3)
        generation["num_beams"] = 4
        with self.assertRaisesRegex(ValueError, "decoding drift"):
            validate_locked_decoding(config, generation)


if __name__ == "__main__":
    unittest.main()
