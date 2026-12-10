"""Exercise the formal Stage-C entry point without loading a pretrained model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="Stage-C gradient regression requires PyTorch")
pytest.importorskip("transformers", reason="Stage-C backend import requires transformers")

from geoplan_mllm.backends import llava_rad
from geoplan_mllm.grounded_dual_executor import (
    GroundedConditionAdapterLinear,
    GroundedExecutionState,
    use_grounded_executor,
)
from geoplan_mllm.grounded_core import formal_execution_payload
from geoplan_mllm.grounded_planner import GroundedThresholdPolicy


def test_formal_stage_c_preserves_ordinary_gradients_and_diagnostic_mask(monkeypatch):
    """All predicted authorizations must use one ordinary autograd path.

    Two nonzero execution layers expose a repeated input-gradient contribution
    in a later layer through the first layer's trainable parameters. The image
    and planner boundaries are stubbed; the Stage-C method, adapters, execution
    context manager, and backward computation are the production implementations.
    """

    adapters = [
        GroundedConditionAdapterLinear(
            torch.nn.Linear(4, 4, bias=False),
            num_conditions=13,
            evidence_dimension=4,
            rank=2,
            alpha=2.0,
            dropout=0.0,
            max_composed_norm=1000.0,
        )
        for _ in range(2)
    ]
    # Keep the residual nonzero and comfortably below the cap. A zero B matrix
    # would conceal the incorrect input derivative at initialization.
    with torch.no_grad():
        for index, adapter in enumerate(adapters):
            adapter.base.weight.copy_(torch.eye(4) * 0.8)
            adapter.condition_a.fill_(0.2)
            adapter.condition_b.fill_(0.1 + index * 0.05)
            adapter.evidence_to_rank.fill_(0.1)
            adapter.relevance_evidence.fill_(0.1)
            adapter.relevance_hidden.fill_(0.1)
            adapter.relevance_bias.fill_(-0.2)
    decoder = torch.nn.Sequential(*adapters)
    hidden = torch.linspace(0.1, 0.9, 12).reshape(1, 3, 4).requires_grad_()
    evidence = torch.linspace(-0.2, 0.8, 52).reshape(1, 13, 4).requires_grad_()
    active = torch.tensor([[True, True] + [False] * 11])
    gate = torch.full((1, 13), 0.7)
    labels = torch.tensor([[-100, 1, 2]])
    prepared = SimpleNamespace(input_embeddings=hidden, labels=labels)
    captured_states = []

    def language_forward(batch):
        captured_states.extend(adapter._execution_state for adapter in adapters)
        logits = decoder(batch.input_embeddings)
        return SimpleNamespace(logits=logits, loss=logits.square().mean())

    backend = SimpleNamespace(
        model=decoder,
        visual_device=hidden.device,
        prepare_multimodal=lambda *args, **kwargs: prepared,
        language_forward=language_forward,
    )
    core = object()
    policy = object()
    execution = {
        "active_condition_mask": active,
        "condition_evidence": evidence,
        "gate_strength": gate,
    }

    def execution_payload(actual_core, actual_policy):
        assert actual_core is core
        assert actual_policy is policy
        return execution

    monkeypatch.setattr(llava_rad, "formal_execution_payload", execution_payload)
    model = SimpleNamespace(
        current_stage="C",
        _patches=lambda images: (images, object()),
        grounded_core=lambda patches: core,
        backend=backend,
    )
    result = llava_rad.GroundedGeoPlanLlavaRad.forward_stage_c(
        model,
        images=torch.zeros(1, 3, 2, 2),
        input_ids=torch.ones(1, 3, dtype=torch.long),
        attention_mask=torch.ones(1, 3, dtype=torch.long),
        language_labels=labels,
        threshold_policy=policy,
    )

    assert len(captured_states) == 2
    assert all(state is not None for state in captured_states)
    assert all(state.gradient_mask is None for state in captured_states)
    assert all(torch.equal(state.active_mask, active) for state in captured_states)
    assert torch.equal(result["gradient_mask"], active)
    assert result["execution"] is execution
    assert all(adapter._execution_state is None for adapter in adapters)

    differentiation_targets = (hidden, evidence, adapters[0].condition_b)
    actual_gradients = torch.autograd.grad(result["loss"], differentiation_targets)
    ordinary_state = GroundedExecutionState(active, evidence, gate)
    with use_grounded_executor(decoder, ordinary_state):
        ordinary_output = language_forward(prepared)
    expected_gradients = torch.autograd.grad(
        ordinary_output.loss, differentiation_targets
    )

    torch.testing.assert_close(result["loss"], ordinary_output.loss)
    for actual, expected in zip(actual_gradients, expected_gradients):
        assert torch.isfinite(actual).all()
        assert torch.isfinite(expected).all()
        assert actual.abs().sum().item() > 0.0
        assert expected.abs().sum().item() > 0.0
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_stage_c_amp_preserves_calibrated_frontend_and_projection_gradients(device):
    """Real Stage-C scoping must preserve authorization and decoder AMP together."""
    if device == "cuda" and not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ):
        pytest.skip("CUDA BF16 is unavailable")
    torch.manual_seed(42)

    class TinyDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = torch.nn.Linear(8, 8, bias=False)
            attention = torch.nn.Module()
            attention.q_proj = torch.nn.Linear(8, 8, bias=False)
            attention.v_proj = torch.nn.Linear(8, 8, bias=False)
            layer = torch.nn.Module()
            layer.self_attn = attention
            self.layers = torch.nn.ModuleList([layer])

        def get_model(self):
            return self

        def forward(self, hidden):
            attention = self.layers[0].self_attn
            return attention.q_proj(hidden) + attention.v_proj(hidden)

    class TinyBackend(torch.nn.Module):
        visual_hidden_size = 8

        def __init__(self):
            super().__init__()
            self.model = TinyDecoder().to(device)
            self.register_buffer("hidden", torch.randn(4, 3, 8, device=device))
            self.vision_amp = []
            self.decoder_amp = []

        @property
        def visual_device(self):
            return self.model.vision.weight.device

        def freeze(self):
            self.model.requires_grad_(False)
            self.model.eval()

        def cast_images(self, images):
            return images.to(self.model.vision.weight)

        def extract_patch_tokens(self, images):
            self.vision_amp.append(torch.is_autocast_enabled(device))
            return self.model.vision(images)

        def prepare_multimodal(self, input_ids, attention_mask, images, labels, **kwargs):
            return SimpleNamespace(input_embeddings=self.hidden, labels=labels)

        def language_forward(self, batch):
            self.decoder_amp.append(torch.is_autocast_enabled(device))
            logits = self.model(batch.input_embeddings)
            return SimpleNamespace(logits=logits, loss=logits.float().square().mean())

    backend = TinyBackend()
    model = llava_rad.GroundedGeoPlanLlavaRad(
        backend,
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
        executor_max_composed_norm=1000,
    )
    model.configure_trainable_stage("C")
    with torch.no_grad():
        for module in backend.model.modules():
            if isinstance(module, GroundedConditionAdapterLinear):
                module.condition_b.normal_(std=0.1)

    # CPU source images also verify that the precision island follows the
    # vision device, which may differ from the incoming image tensor's device.
    images = torch.randn(4, 9, 8)
    baseline = model.predict_plan(images)
    policy = GroundedThresholdPolicy(
        positive_thresholds=tuple(
            baseline.plan["positive_probability"][:, :13].sort(dim=0).values[2].tolist()
        ),
        grounding_thresholds=(0.0,) * 13,
        reliability_thresholds=(0.0,) * 13,
        precision_floors=(0.5,) * 13,
        calibration_provenance={
            "schema": "test",
            "calibration_split": "validation_locked",
            "test_accessed": False,
        },
    )
    expected = formal_execution_payload(baseline, policy)
    assert bool(expected["active_condition_mask"].any())
    model.train()
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        result = model.forward_stage_c(
            images=images,
            input_ids=torch.ones(4, 3, dtype=torch.long, device=device),
            attention_mask=torch.ones(4, 3, dtype=torch.long, device=device),
            language_labels=torch.ones(4, 3, dtype=torch.long, device=device),
            threshold_policy=policy,
        )
    assert backend.vision_amp == [False, False]
    assert backend.decoder_amp == [True]
    assert result["language_output"].logits.dtype == torch.bfloat16
    assert torch.equal(result["execution"]["active_condition_mask"], expected["active_condition_mask"])
    assert torch.equal(result["gradient_mask"], expected["active_condition_mask"])
    torch.testing.assert_close(
        result["execution"]["condition_evidence"], expected["condition_evidence"],
        atol=0, rtol=0,
    )
    for name in ("positive_probability", "visual_plan_agreement", "cross_level_support"):
        torch.testing.assert_close(result["core_output"].plan[name], baseline.plan[name], atol=0, rtol=0)

    result["loss"].backward()
    projections = model._execution_projection_parameters()
    assert all(parameter.grad is not None for parameter in projections)
    assert all(bool(torch.isfinite(parameter.grad).all()) for parameter in projections)
    assert sum(parameter.grad.abs().sum().item() for parameter in projections) > 0
    projection_ids = {id(parameter) for parameter in projections}
    frozen_planner = [
        parameter for parameter in model.grounded_core.parameters()
        if id(parameter) not in projection_ids
    ]
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in frozen_planner)
    assert all(parameter.grad is None for parameter in backend.model.vision.parameters())
