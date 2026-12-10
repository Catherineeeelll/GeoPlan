"""Report-adaptation LoRA layers for a frozen language model."""

from __future__ import annotations

import math
from contextlib import contextmanager
from collections.abc import Iterator

import torch
import torch.nn as nn

from .lora_targets import LORA_TARGET_PRESETS, resolve_lora_targets


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Module,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        if not all(hasattr(base, name) for name in ("weight", "in_features", "out_features")):
            raise TypeError("LoRA base projection must expose weight/in_features/out_features")
        self.base = base
        self.base.requires_grad_(False)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(float(dropout))
        self.adapter_enabled = True
        device = base.weight.device
        self.lora_a = nn.Linear(
            base.in_features, rank, bias=False, device=device, dtype=torch.float32
        )
        self.lora_b = nn.Linear(
            rank, base.out_features, bias=False, device=device, dtype=torch.float32
        )
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        if not self.adapter_enabled:
            return base_output
        adapter_inputs = self.dropout(inputs)
        # CUDA autocast keeps saved activations compact while retaining FP32
        # master weights. In inference there are no saved activations, so an
        # explicit cast is both compatible and inexpensive.
        if not torch.is_autocast_enabled():
            adapter_inputs = adapter_inputs.to(self.lora_a.weight.dtype)
        adapter_output = self.lora_b(self.lora_a(adapter_inputs)) * self.scaling
        return base_output + adapter_output.to(base_output.dtype)


@contextmanager
def disable_lora_adapters(model: nn.Module) -> Iterator[None]:
    """Temporarily disable report-adaptation LoRA and restore its prior state."""

    adapters = [module for module in model.modules() if isinstance(module, LoRALinear)]
    previous = [module.adapter_enabled for module in adapters]
    try:
        for module in adapters:
            module.adapter_enabled = False
        yield
    finally:
        # `previous` is constructed from the same adapter list. Avoid
        # zip(strict=True), which is unavailable in the project's deployed
        # Python 3.9 environment and otherwise breaks adapter restoration.
        for module, enabled in zip(adapters, previous):
            module.adapter_enabled = enabled


def install_attention_lora(
    model: nn.Module,
    rank: int,
    alpha: float,
    dropout: float,
    targets: tuple[str, ...] | str = ("q_proj", "v_proj"),
) -> int:
    if rank <= 0:
        return 0
    targets = resolve_lora_targets(targets)
    language_model = model.get_model()
    layers = getattr(language_model, "layers", None)
    if layers is None:
        raise RuntimeError("Language model does not expose transformer layers")
    installed = 0
    for layer in layers:
        for name in targets:
            module = None
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, name):
                module = layer.self_attn
            elif hasattr(layer, "mlp") and hasattr(layer.mlp, name):
                module = layer.mlp
            if module is None:
                raise RuntimeError(f"Transformer layer does not expose LoRA target '{name}'")
            projection = getattr(module, name)
            if isinstance(projection, LoRALinear):
                continue
            setattr(
                module,
                name,
                LoRALinear(projection, rank=rank, alpha=alpha, dropout=dropout),
            )
            installed += 1
    return installed


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if ".lora_a." in name or ".lora_b." in name
    }


def load_adapter_state_dict(
    model: nn.Module, state: dict[str, torch.Tensor], strict: bool = True
) -> None:
    parameters = dict(model.named_parameters())
    expected = {
        name for name in parameters if ".lora_a." in name or ".lora_b." in name
    }
    supplied = set(state)
    if strict and supplied != expected:
        missing = sorted(expected - supplied)
        unexpected = sorted(supplied - expected)
        raise RuntimeError(
            f"Language adapter state mismatch; missing={missing}, unexpected={unexpected}"
        )
    with torch.no_grad():
        for name in expected & supplied:
            parameters[name].copy_(
                state[name].to(device=parameters[name].device, dtype=parameters[name].dtype)
            )
