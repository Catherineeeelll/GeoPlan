from __future__ import annotations

import types
import unittest

import torch
import torch.nn as nn

from geoplan_mllm.backends.llava_rad import GroundedGeoPlanLlavaRad


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.v_proj = nn.Linear(8, 8, bias=False)


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _MixedDeviceDecoder(nn.Module):
    """CPU decoder plus a parameterized meta-device vision tower."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Layer()])
        self.vision_tower = nn.Linear(8, 8, bias=False, device="meta")
        self.config = types.SimpleNamespace(hidden_size=8)

    def get_model(self):
        return self

    def get_vision_tower(self):
        return self.vision_tower


class _MixedDeviceBackend(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _MixedDeviceDecoder()

    @property
    def visual_hidden_size(self) -> int:
        return 8

    @property
    def visual_device(self) -> torch.device:
        return next(self.model.get_vision_tower().parameters()).device

    def freeze(self) -> None:
        self.model.requires_grad_(False)
        self.model.eval()


class RuntimeDeviceScopeTests(unittest.TestCase):
    def test_grounded_core_follows_visual_not_first_decoder_parameter(self) -> None:
        model = GroundedGeoPlanLlavaRad(
            _MixedDeviceBackend(),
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
        self.assertEqual(next(model.backend.model.parameters()).device.type, "cpu")
        self.assertEqual(model.backend.visual_device.type, "meta")
        self.assertEqual(
            {parameter.device.type for parameter in model.grounded_core.parameters()},
            {"meta"},
        )


if __name__ == "__main__":
    unittest.main()
