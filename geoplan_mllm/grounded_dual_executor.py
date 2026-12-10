"""Grounded asymmetric dual execution in decoder q/v projections."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn

from .lora_targets import resolve_lora_targets


@dataclass
class GroundedExecutionState:
    active_mask: torch.Tensor
    condition_evidence: torch.Tensor
    gate_strength: torch.Tensor
    gradient_mask: torch.Tensor | None = None

    def validate(self, num_conditions: int, evidence_dimension: int) -> None:
        if self.active_mask.ndim != 2 or self.active_mask.size(1) != num_conditions:
            raise ValueError("active_mask must be [B,conditions]")
        expected = (*self.active_mask.shape, evidence_dimension)
        if self.condition_evidence.shape != expected:
            raise ValueError(
                f"condition_evidence must be {expected}, got "
                f"{tuple(self.condition_evidence.shape)}"
            )
        if self.gate_strength.shape != self.active_mask.shape:
            raise ValueError("gate_strength must match active_mask")
        if self.gradient_mask is not None:
            if self.gradient_mask.shape != self.active_mask.shape:
                raise ValueError("gradient_mask must match active_mask")
            if bool((self.gradient_mask & ~self.active_mask).any()):
                raise ValueError("gradient_mask may select only active conditions")


class GroundedConditionAdapterLinear(nn.Module):
    """Condition-isolated low-rank residual modulated by local visual evidence."""

    def __init__(
        self,
        base: nn.Module,
        *,
        num_conditions: int,
        evidence_dimension: int,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
        max_composed_norm: float = 1.0,
    ) -> None:
        super().__init__()
        if not all(
            hasattr(base, name) for name in ("weight", "in_features", "out_features")
        ):
            raise TypeError("Adapter base must expose weight/in_features/out_features")
        if num_conditions < 1 or evidence_dimension < 1 or rank < 1:
            raise ValueError("num_conditions, evidence_dimension and rank must be positive")
        self.base = base
        self.base.requires_grad_(False)
        self.num_conditions = int(num_conditions)
        self.evidence_dimension = int(evidence_dimension)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.max_composed_norm = float(max_composed_norm)
        if self.max_composed_norm <= 0:
            raise ValueError("max_composed_norm must be positive")
        device = base.weight.device
        self.condition_a = nn.Parameter(
            torch.empty(
                num_conditions,
                rank,
                int(base.in_features),
                dtype=torch.float32,
                device=device,
            )
        )
        self.condition_b = nn.Parameter(
            torch.zeros(
                num_conditions,
                int(base.out_features),
                rank,
                dtype=torch.float32,
                device=device,
            )
        )
        self.evidence_to_rank = nn.Parameter(
            torch.empty(
                num_conditions,
                evidence_dimension,
                rank,
                dtype=torch.float32,
                device=device,
            )
        )
        # A full [condition, evidence, hidden] bilinear tensor looks low-rank
        # only at the output adapter and is prohibitively large for a 7B
        # decoder (roughly 436M parameters over 16 q/v sites).  Keep the token
        # gate condition-isolated, but factor its evidence and hidden axes
        # through the registered adapter rank.
        self.relevance_evidence = nn.Parameter(
            torch.empty(
                num_conditions,
                evidence_dimension,
                rank,
                dtype=torch.float32,
                device=device,
            )
        )
        self.relevance_hidden = nn.Parameter(
            torch.empty(
                num_conditions,
                rank,
                int(base.in_features),
                dtype=torch.float32,
                device=device,
            )
        )
        self.relevance_bias = nn.Parameter(
            torch.full(
                (num_conditions,),
                -2.0,
                dtype=torch.float32,
                device=device,
            )
        )
        self.dropout = nn.Dropout(float(dropout))
        self._execution_state: GroundedExecutionState | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for condition_index in range(self.num_conditions):
            nn.init.kaiming_uniform_(
                self.condition_a[condition_index],
                a=math.sqrt(5),
            )
        nn.init.normal_(self.evidence_to_rank, std=0.01)
        nn.init.normal_(self.relevance_evidence, std=0.01)
        nn.init.normal_(self.relevance_hidden, std=0.01)
        nn.init.zeros_(self.condition_b)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def in_features(self) -> int:
        return int(self.base.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base.out_features)

    @staticmethod
    def _expand(tensor: torch.Tensor, target_batch: int) -> torch.Tensor:
        if tensor.size(0) == target_batch:
            return tensor
        if target_batch % tensor.size(0):
            raise RuntimeError(
                "Decoder/beam batch is not an integer multiple of source batch: "
                f"{target_batch} vs {tensor.size(0)}"
            )
        return tensor.repeat_interleave(target_batch // tensor.size(0), dim=0)

    def set_execution_state(self, state: GroundedExecutionState | None) -> None:
        if state is not None:
            state.validate(self.num_conditions, self.evidence_dimension)
        self._execution_state = state

    def _delta(
        self,
        inputs: torch.Tensor,
        active_weight: torch.Tensor,
        evidence: torch.Tensor,
        *,
        detach_parameters: bool,
    ) -> torch.Tensor:
        condition_a = self.condition_a
        condition_b = self.condition_b
        evidence_to_rank = self.evidence_to_rank
        relevance_evidence = self.relevance_evidence
        relevance_hidden = self.relevance_hidden
        relevance_bias = self.relevance_bias
        if detach_parameters:
            condition_a = condition_a.detach()
            condition_b = condition_b.detach()
            evidence_to_rank = evidence_to_rank.detach()
            relevance_evidence = relevance_evidence.detach()
            relevance_hidden = relevance_hidden.detach()
            relevance_bias = relevance_bias.detach()
        adapter_inputs = self.dropout(inputs)
        if not torch.is_autocast_enabled():
            adapter_inputs = adapter_inputs.to(condition_a.dtype)
        evidence = evidence.to(evidence_to_rank.dtype)
        hidden = torch.einsum("bti,cri->btcr", adapter_inputs, condition_a)
        evidence_rank = torch.einsum("bce,cer->bcr", evidence, evidence_to_rank)
        hidden = hidden + evidence_rank[:, None, :, :]
        # Factorized bilinear token/evidence relevance.  Both factors retain a
        # condition axis, so selecting condition c cannot update any other
        # condition's relevance parameters.
        evidence_key = torch.einsum(
            "bce,cer->bcr", evidence, relevance_evidence
        )
        token_key = torch.einsum(
            "bti,cri->btcr", adapter_inputs, relevance_hidden
        )
        relevance = torch.einsum("btcr,bcr->btc", token_key, evidence_key)
        relevance = relevance / math.sqrt(float(self.rank))
        relevance = torch.sigmoid(relevance + relevance_bias[None, None, :])
        hidden = (
            hidden
            * relevance.unsqueeze(-1)
            * active_weight[:, None, :, None].to(hidden.dtype)
        )
        return torch.einsum("btcr,cor->bto", hidden, condition_b)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        state = self._execution_state
        if state is None or not bool(state.active_mask.any()):
            return base_output
        active = self._expand(state.active_mask, inputs.size(0)).to(inputs.device)
        evidence = self._expand(state.condition_evidence, inputs.size(0)).to(
            inputs.device
        )
        gate = self._expand(state.gate_strength, inputs.size(0)).to(inputs.device)
        count = active.long().sum(dim=1).clamp_min(1).sqrt().float()
        active_weight = active.float() * gate.float() / count.unsqueeze(1)
        if state.gradient_mask is None:
            delta = self._delta(
                inputs,
                active_weight,
                evidence,
                detach_parameters=False,
            )
        else:
            gradient = self._expand(state.gradient_mask, inputs.size(0)).to(
                inputs.device
            )
            gradient_weight = gradient.float() * gate.float() / count.unsqueeze(1)
            formal = self._delta(
                inputs,
                active_weight,
                # The formal branch supplies the exact forward value only.
                # Detaching evidence prevents the Stage-C projections from
                # receiving the same gradient once here and once again through
                # the selected straight-through branch below.
                evidence.detach(),
                detach_parameters=True,
            )
            selected = self._delta(
                inputs,
                gradient_weight,
                evidence,
                detach_parameters=False,
            )
            delta = formal + selected - selected.detach()
        # The public cap applies to the actual additive residual.  Apply LoRA
        # scaling before clipping; clipping the unscaled delta would permit an
        # alpha/rank > 1 residual to exceed max_composed_norm.
        scaled_delta = self.scaling * delta
        delta_norm = scaled_delta.float().norm(dim=-1, keepdim=True)
        cap = torch.clamp(
            self.max_composed_norm / delta_norm.clamp_min(1e-12),
            max=1.0,
        ).to(scaled_delta.dtype)
        return base_output + (scaled_delta * cap).to(base_output.dtype)


def install_grounded_condition_adapters(
    model: nn.Module,
    *,
    num_conditions: int,
    evidence_dimension: int,
    rank: int,
    alpha: float,
    dropout: float,
    last_n_layers: int,
    targets: tuple[str, ...] | str = ("q_proj", "v_proj"),
    max_composed_norm: float = 1.0,
) -> int:
    if rank <= 0:
        return 0
    targets = resolve_lora_targets(targets)
    if any(target not in {"q_proj", "v_proj"} for target in targets):
        raise ValueError("Grounded executor is restricted to q_proj/v_proj")
    layers = getattr(model.get_model(), "layers", None)
    if layers is None:
        raise RuntimeError("Language model does not expose transformer layers")
    if last_n_layers < 1 or last_n_layers > len(layers):
        raise ValueError("Invalid grounded executor layer count")
    installed = 0
    for layer in layers[-int(last_n_layers) :]:
        for name in targets:
            if not hasattr(layer.self_attn, name):
                raise RuntimeError(f"Decoder attention lacks {name}")
            base = getattr(layer.self_attn, name)
            if isinstance(base, GroundedConditionAdapterLinear):
                continue
            setattr(
                layer.self_attn,
                name,
                GroundedConditionAdapterLinear(
                    base,
                    num_conditions=num_conditions,
                    evidence_dimension=evidence_dimension,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                    max_composed_norm=max_composed_norm,
                ),
            )
            installed += 1
    return installed


def grounded_executor_parameters(model: nn.Module) -> list[nn.Parameter]:
    parameters: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, GroundedConditionAdapterLinear):
            parameters.extend(
                [
                    module.condition_a,
                    module.condition_b,
                    module.evidence_to_rank,
                    module.relevance_evidence,
                    module.relevance_hidden,
                    module.relevance_bias,
                ]
            )
    return parameters


def grounded_executor_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    state = {}
    names = {
        "condition_a",
        "condition_b",
        "evidence_to_rank",
        "relevance_evidence",
        "relevance_hidden",
        "relevance_bias",
    }
    for name, parameter in model.named_parameters():
        if name.rsplit(".", 1)[-1] in names:
            state[name] = parameter.detach().cpu()
    return state


def load_grounded_executor_state_dict(
    model: nn.Module,
    state: dict[str, torch.Tensor],
    *,
    strict: bool = True,
) -> None:
    parameters = dict(model.named_parameters())
    expected = set(grounded_executor_state_dict(model))
    supplied = set(state)
    if strict and expected != supplied:
        raise RuntimeError(
            f"Grounded executor mismatch: missing={sorted(expected-supplied)}, "
            f"unexpected={sorted(supplied-expected)}"
        )
    with torch.no_grad():
        for name in expected & supplied:
            parameters[name].copy_(
                state[name].to(parameters[name].device, parameters[name].dtype)
            )


@contextmanager
def use_grounded_executor(
    model: nn.Module,
    state: GroundedExecutionState | None,
) -> Iterator[None]:
    if state is not None and not bool(state.active_mask.any()):
        state = None
    adapters = [
        module
        for module in model.modules()
        if isinstance(module, GroundedConditionAdapterLinear)
    ]
    previous = [module._execution_state for module in adapters]
    try:
        for module in adapters:
            module.set_execution_state(state)
        yield
    finally:
        for module, old_state in zip(adapters, previous):
            module.set_execution_state(old_state)
