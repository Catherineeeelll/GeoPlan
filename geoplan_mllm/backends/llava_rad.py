"""Wrapper-only integration with the unmodified official LLaVA-Rad source."""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any, Mapping

import torch
import torch.nn as nn
from transformers import LlamaForCausalLM

from ..grounded_core import (
    AnatomyGroundedGeoPlanCore,
    GroundedCoreOutput,
    anatomy_grounded_plan_loss,
    formal_execution_payload,
)
from ..grounded_dual_executor import (
    GroundedExecutionState,
    grounded_executor_parameters,
    grounded_executor_state_dict,
    install_grounded_condition_adapters,
    load_grounded_executor_state_dict,
    use_grounded_executor,
)
from ..grounded_planner import GroundedThresholdPolicy
from ..language_adapter import (
    LoRALinear,
    adapter_state_dict,
    disable_lora_adapters,
    install_attention_lora,
    load_adapter_state_dict,
)
from ..plan_schema import NO_FINDING_INDEX


BIOMEDBERT_REPO = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
FORMAL_FORBIDDEN = ("reference", "oracle", "ground_truth", "target_report")


@dataclass
class PreparedBatch:
    attention_mask: torch.Tensor
    past_key_values: Any
    input_embeddings: torch.Tensor
    labels: torch.Tensor | None


def _base_generation_forward(model: nn.Module, *args: Any, **kwargs: Any):
    kwargs.pop("images", None)
    kwargs.pop("image_sizes", None)
    return LlamaForCausalLM.forward(model, *args, **kwargs)


def _has_biomedbert_metadata(path: Path) -> bool:
    return (path / "config.json").is_file() and (path / "vocab.txt").is_file()


def resolve_local_biomedbert(
    model_path: Path, explicit_path: str | Path | None = None
) -> Path:
    if explicit_path is not None:
        configured = Path(explicit_path).resolve()
        if not _has_biomedbert_metadata(configured):
            raise FileNotFoundError(f"Incomplete BiomedBERT asset: {configured}")
        return configured
    local = model_path.parent / "biomedbert"
    if _has_biomedbert_metadata(local):
        return local
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(BIOMEDBERT_REPO, "config.json")
        if isinstance(cached, str) and _has_biomedbert_metadata(Path(cached).parent):
            return Path(cached).parent
    except (ImportError, OSError):
        pass
    raise FileNotFoundError("BiomedBERT metadata is unavailable offline")


class LlavaRadBackend(nn.Module):
    """Load official LLaVA-Rad and expose public patch/multimodal APIs."""

    def __init__(
        self,
        source_root: str | Path,
        model_path: str | Path,
        model_base_path: str | Path,
        biomedbert_path: str | Path | None = None,
        device: str = "cuda",
        load_4bit: bool = False,
    ) -> None:
        super().__init__()
        source_root = Path(source_root).resolve()
        if not (source_root / "llava").is_dir():
            raise FileNotFoundError(f"Official source not found: {source_root}")
        if str(source_root) not in sys.path:
            sys.path.insert(0, str(source_root))
        try:
            from llava.model import builder as builder_module
        except ImportError as exc:
            raise ImportError("Could not import official LLaVA-Rad") from exc
        model_path = Path(model_path).resolve()
        model_base_path = Path(model_base_path).resolve()
        biomedbert = resolve_local_biomedbert(model_path, biomedbert_path)
        temporary = tempfile.TemporaryDirectory(prefix="grounded_llava_config_")
        packaged = model_path / "biomedclipcxr_518.json"
        if not packaged.is_file():
            raise FileNotFoundError(f"Missing BiomedCLIP config: {packaged}")
        payload = json.loads(packaged.read_text(encoding="utf-8"))
        payload["text_cfg"]["hf_model_name"] = str(biomedbert)
        payload["text_cfg"]["hf_tokenizer_name"] = str(biomedbert)
        runtime_config = Path(temporary.name) / packaged.name
        runtime_config.write_text(json.dumps(payload), encoding="utf-8")
        original_auto_config = builder_module.AutoConfig
        original_from_pretrained = original_auto_config.from_pretrained

        def load_local_config(*args, **kwargs):
            config = original_from_pretrained(*args, **kwargs)
            if hasattr(config, "mm_vision_tower_config"):
                config.mm_vision_tower_config = str(runtime_config)
            if hasattr(config, "mm_vision_tower_checkpoint"):
                checkpoint = Path(config.mm_vision_tower_checkpoint)
                if not checkpoint.is_absolute():
                    config.mm_vision_tower_checkpoint = str(model_path / checkpoint)
            return config

        class LocalAutoConfig:
            from_pretrained = staticmethod(load_local_config)

        builder_module.AutoConfig = LocalAutoConfig
        try:
            loaded = builder_module.load_pretrained_model(
                model_path=str(model_path),
                model_base=str(model_base_path),
                model_name="llavarad",
                load_4bit=load_4bit,
                device=device,
            )
        finally:
            builder_module.AutoConfig = original_auto_config
            temporary.cleanup()
        self.tokenizer, self.model, self.image_processor, self.context_length = loaded
        if not hasattr(self.model, "pretraining_tp"):
            self.model.pretraining_tp = int(
                getattr(self.model.config, "pretraining_tp", 1)
            )
        if not hasattr(self.model, "vocab_size"):
            self.model.vocab_size = int(self.model.config.vocab_size)

    @property
    def language_hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @property
    def visual_hidden_size(self) -> int:
        tower = self.model.get_vision_tower()
        return int(getattr(tower, "hidden_size", self.model.config.mm_hidden_size))

    @property
    def visual_device(self) -> torch.device:
        """Device that produces the public patch tokens.

        LLaVA may expose a mixed-device module tree, so the first parameter of
        the full decoder is not a reliable proxy for the vision-tower device.
        """

        try:
            return next(self.model.get_vision_tower().parameters()).device
        except StopIteration as exc:
            raise RuntimeError("Official vision tower exposes no parameters") from exc

    def freeze(self) -> None:
        self.model.requires_grad_(False)
        self.model.eval()

    def configure_language_gradient_checkpointing(self, enabled: bool) -> None:
        """Configure the public HF Llama checkpointing flag in our wrapper."""

        language_model = self.model.get_model()
        if not hasattr(language_model, "gradient_checkpointing"):
            raise RuntimeError(
                "Loaded LLaVA-Rad language model does not support checkpointing"
            )
        language_model.gradient_checkpointing = bool(enabled)

    def cast_images(self, images: torch.Tensor) -> torch.Tensor:
        parameter = next(self.model.get_vision_tower().parameters())
        return images.to(device=parameter.device, dtype=parameter.dtype)

    def extract_patch_tokens(self, images: torch.Tensor) -> torch.Tensor:
        """Read public patch output without hooks or third-party edits."""

        output = self.model.get_vision_tower()(images)
        if hasattr(output, "last_hidden_state"):
            output = output.last_hidden_state
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not isinstance(output, torch.Tensor) or output.ndim != 3:
            raise ValueError("Official vision tower must return [B,P,D]")
        if output.size(1) < 2:
            raise ValueError("Vision tower returned fewer than two patches")
        return output

    extract_visual_features = extract_patch_tokens

    def prepare_multimodal(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        images: torch.Tensor,
        labels: torch.Tensor | None,
        *,
        patch_tokens: torch.Tensor,
    ) -> PreparedBatch:
        projector = self.model.get_model().mm_projector
        parameter = next(projector.parameters())
        with torch.no_grad():
            projected = projector(
                patch_tokens.to(device=parameter.device, dtype=parameter.dtype)
            )
        original = self.model.encode_images

        def cached(_model, _images):
            return projected

        self.model.encode_images = MethodType(cached, self.model)
        try:
            prepared = self.model.prepare_inputs_labels_for_multimodal(
                input_ids, attention_mask, None, labels, images
            )
        finally:
            self.model.encode_images = original
        if len(prepared) != 5:
            raise RuntimeError("Expected official five-value multimodal API")
        _, new_attention, past, embeddings, new_labels = prepared
        if embeddings is None:
            raise RuntimeError("No multimodal embeddings returned")
        return PreparedBatch(new_attention, past, embeddings, new_labels)

    def language_forward(self, prepared: PreparedBatch):
        return LlamaForCausalLM.forward(
            self.model,
            input_ids=None,
            attention_mask=prepared.attention_mask,
            past_key_values=prepared.past_key_values,
            inputs_embeds=prepared.input_embeddings,
            labels=prepared.labels,
            use_cache=False,
            return_dict=True,
        )

    @torch.inference_mode()
    def generate_from_embeddings(
        self,
        prepared: PreparedBatch,
        *,
        max_new_tokens: int,
        min_new_tokens: int,
        num_beams: int,
        length_penalty: float,
        repetition_penalty: float,
    ) -> torch.Tensor:
        original = self.model.forward
        self.model.forward = MethodType(_base_generation_forward, self.model)
        try:
            return self.model.generate(
                inputs_embeds=prepared.input_embeddings,
                attention_mask=prepared.attention_mask,
                do_sample=False,
                num_beams=int(num_beams),
                max_new_tokens=int(max_new_tokens),
                min_new_tokens=int(min_new_tokens),
                length_penalty=float(length_penalty),
                repetition_penalty=float(repetition_penalty),
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        finally:
            self.model.forward = original


class GroundedGeoPlanLlavaRad(nn.Module):
    lineage_kind = "independent_grounded_planner"

    def __init__(
        self,
        backend: LlavaRadBackend,
        *,
        evidence_dimension: int = 512,
        plan_dimension: int = 128,
        anatomy_attention_heads: int = 8,
        anatomy_attention_dropout: float = 0.0,
        curvature: float = 1.0,
        radial_margin: float = 0.2,
        parent_margin: float = 0.2,
        language_lora_rank: int = 8,
        language_lora_alpha: float = 16.0,
        language_lora_dropout: float = 0.05,
        language_lora_targets: tuple[str, ...] | str = ("q_proj", "v_proj"),
        executor_rank: int = 4,
        executor_alpha: float = 8.0,
        executor_dropout: float = 0.0,
        executor_last_n_layers: int = 8,
        executor_targets: tuple[str, ...] | str = ("q_proj", "v_proj"),
        executor_max_composed_norm: float = 1.0,
        language_gradient_checkpointing: bool = True,
        planner_loss_weights: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.backend = backend
        backend.freeze()
        self.grounded_executor_layers = install_grounded_condition_adapters(
            backend.model,
            num_conditions=NO_FINDING_INDEX,
            evidence_dimension=evidence_dimension,
            rank=executor_rank,
            alpha=executor_alpha,
            dropout=executor_dropout,
            last_n_layers=executor_last_n_layers,
            targets=executor_targets,
            max_composed_norm=executor_max_composed_norm,
        )
        self.language_lora_layers = install_attention_lora(
            backend.model,
            rank=language_lora_rank,
            alpha=language_lora_alpha,
            dropout=language_lora_dropout,
            targets=language_lora_targets,
        )
        self.grounded_core = AnatomyGroundedGeoPlanCore(
            visual_dimension=backend.visual_hidden_size,
            evidence_dimension=evidence_dimension,
            plan_dimension=plan_dimension,
            num_attention_heads=anatomy_attention_heads,
            attention_dropout=anatomy_attention_dropout,
            curvature=curvature,
            radial_margin=radial_margin,
            parent_margin=parent_margin,
        )
        # The official builder may expose a mixed-device module tree.  The
        # grounded planner consumes public vision-tower patch tokens, so its
        # placement must follow the vision tower rather than the first decoder
        # parameter (which can legitimately remain on CPU).
        visual_device = getattr(backend, "visual_device", None)
        if visual_device is None:
            visual_device = next(backend.model.parameters()).device
        self.grounded_core.to(device=visual_device)
        self.language_gradient_checkpointing = bool(
            language_gradient_checkpointing
        )
        expected_loss_weights = {
            "global_state_weight",
            "group_state_weight",
            "observation_state_weight",
            "consistency_weight",
            "hierarchy_weight",
            "parent_relation_weight",
            "visual_plan_weight",
        }
        self.planner_loss_weights = dict(planner_loss_weights or {})
        unknown = set(self.planner_loss_weights) - expected_loss_weights
        if unknown:
            raise ValueError(f"Unknown planner loss weights: {sorted(unknown)}")
        if any(float(value) < 0.0 for value in self.planner_loss_weights.values()):
            raise ValueError("Planner loss weights must be nonnegative")
        self.current_stage = "B"
        self.configure_trainable_stage("B")

    def _language_parameters(self) -> list[nn.Parameter]:
        return [
            value
            for name, value in self.backend.model.named_parameters()
            if ".lora_a." in name or ".lora_b." in name
        ]

    def _execution_projection_parameters(self) -> list[nn.Parameter]:
        """Parameters that construct E_c and belong to the Stage-C interface."""

        planner = self.grounded_core.planner
        modules = (
            planner.local_projection,
            planner.observation_plan_projection,
            planner.group_plan_projection,
            planner.global_plan_projection,
            planner.execution_norm,
        )
        return [parameter for module in modules for parameter in module.parameters()]

    def configure_trainable_stage(self, stage: str) -> None:
        stage = str(stage).upper()
        if stage not in {"A", "B", "C"}:
            raise ValueError("stage must be A, B, or C")
        self.backend.model.requires_grad_(False)
        self.grounded_core.requires_grad_(stage == "B")
        # E_c is consumed only by the language-model objective.  Keep its
        # projections out of Stage B, then optimize them together with the
        # decoder-side condition adapters in Stage C while all state,
        # grounding, geometry, and authorization parameters remain frozen.
        for parameter in self._execution_projection_parameters():
            parameter.requires_grad_(stage == "C")
        for parameter in self._language_parameters():
            parameter.requires_grad_(stage == "A")
        for parameter in grounded_executor_parameters(self.backend.model):
            parameter.requires_grad_(stage == "C")
        # Stage C stores execution state in a forward-scoped context manager.
        # Reentrant checkpoint recomputation happens after that context exits,
        # so checkpointing is deliberately restricted to Stage A.
        checkpointing = self.language_gradient_checkpointing and stage == "A"
        configure = getattr(
            self.backend, "configure_language_gradient_checkpointing", None
        )
        if configure is not None:
            configure(checkpointing)
        self.current_stage = stage

    def train(self, mode: bool = True):
        super().train(mode)
        self.backend.model.eval()
        if (
            mode
            and self.current_stage == "A"
            and self.language_gradient_checkpointing
        ):
            # HF Llama only activates layer checkpointing while its inner
            # model is in training mode. Frozen backbone weights stay frozen.
            self.backend.model.get_model().train()
            vision_tower = getattr(self.backend.model, "get_vision_tower", None)
            if vision_tower is not None:
                vision_tower().eval()
        self.grounded_core.train(mode and self.current_stage == "B")
        for module in self.backend.model.modules():
            if isinstance(module, LoRALinear):
                module.train(mode and self.current_stage == "A")
        return self

    def language_adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return adapter_state_dict(self.backend.model)

    def load_language_adapter_state_dict(
        self, state: dict[str, torch.Tensor], strict: bool = True
    ) -> None:
        load_adapter_state_dict(self.backend.model, state, strict=strict)

    def grounded_executor_state_dict(self) -> dict[str, torch.Tensor]:
        return grounded_executor_state_dict(self.backend.model)

    def load_grounded_executor_state_dict(
        self, state: dict[str, torch.Tensor], strict: bool = True
    ) -> None:
        load_grounded_executor_state_dict(self.backend.model, state, strict=strict)

    def language_adapters_disabled(self):
        return disable_lora_adapters(self.backend.model)

    def _patches(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        images = self.backend.cast_images(images)
        with torch.no_grad():
            patches = self.backend.extract_patch_tokens(images)
        core_device = next(self.grounded_core.parameters()).device
        if patches.device != core_device:
            raise RuntimeError(
                "Grounded core and public patch tokens are on different devices: "
                f"{core_device} vs {patches.device}"
            )
        return images, patches

    def forward_stage_a(
        self,
        *,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        language_labels: torch.Tensor,
        return_parent_logits: bool = False,
        **_unused: torch.Tensor,
    ) -> dict[str, Any]:
        if self.current_stage != "A":
            raise RuntimeError("Scope is not Stage A")
        images, patches = self._patches(images)
        prepared = self.backend.prepare_multimodal(
            input_ids,
            attention_mask,
            images,
            language_labels,
            patch_tokens=patches,
        )
        parent_logits = None
        if return_parent_logits:
            # Run the frozen parent first. Otherwise the child activation graph
            # remains resident during a second 7B forward and raises the peak.
            with torch.no_grad(), self.language_adapters_disabled():
                parent_logits = self.backend.language_forward(prepared).logits.detach()
        if (
            self.training
            and self.language_gradient_checkpointing
            and torch.is_grad_enabled()
            and not prepared.input_embeddings.requires_grad
        ):
            # Reentrant checkpointing requires at least one grad-carrying
            # input even though the embedding/backbone parameters are frozen.
            prepared.input_embeddings.requires_grad_(True)
        output = self.backend.language_forward(prepared)
        result = {
            "loss": output.loss,
            "loss_language": output.loss,
            "language_output": output,
            "language_labels": prepared.labels,
        }
        if parent_logits is not None:
            result["parent_logits"] = parent_logits
        return result

    def forward_stage_b(
        self,
        *,
        images: torch.Tensor,
        clinical_labels: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if self.current_stage != "B":
            raise RuntimeError("Scope is not Stage B")
        _, patches = self._patches(images)
        core = self.grounded_core(
            patches,
            patch_mask=patch_mask,
            labels=clinical_labels,
        )
        loss = anatomy_grounded_plan_loss(core, **self.planner_loss_weights)
        return {"loss": loss, "loss_plan": loss, "core_output": core, "plan": core.plan}

    def forward_stage_c(
        self,
        *,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        language_labels: torch.Tensor,
        threshold_policy: GroundedThresholdPolicy,
        credit_mode: str = "all_predicted_authorization_v1",
        return_parent_logits: bool = False,
    ) -> dict[str, Any]:
        if self.current_stage != "C":
            raise RuntimeError("Scope is not Stage C")
        # Match the frozen frontend precision used for calibration/generation.
        # Keep autograd enabled for the Stage-C evidence projections; only
        # autocast is disabled here, and the decoder retains the caller's AMP.
        with torch.autocast(device_type=self.backend.visual_device.type, enabled=False):
            images, patches = self._patches(images)
            core = self.grounded_core(patches)
            execution = formal_execution_payload(core, threshold_policy)
        prepared = self.backend.prepare_multimodal(
            input_ids,
            attention_mask,
            images,
            language_labels,
            patch_tokens=patches,
        )
        parent_logits = None
        if return_parent_logits:
            # Preserve the parent before constructing the executor graph so
            # the two 7B forwards do not overlap in activation memory.
            with torch.no_grad(), use_grounded_executor(self.backend.model, None):
                parent_logits = self.backend.language_forward(prepared).logits.detach()
        if credit_mode != "all_predicted_authorization_v1":
            raise ValueError(
                "Formal Stage C requires all_predicted_authorization_v1"
            )
        # The planner is frozen, authorization is predicted, and every
        # authorized condition-local interface is optimized by report LM.
        selected_gradient_mask = execution["active_condition_mask"]
        # Use ordinary backpropagation for the full-report objective. Keep
        # the active mask for diagnostics, not the selective gradient branch.
        state = GroundedExecutionState(
            execution["active_condition_mask"],
            execution["condition_evidence"],
            execution["gate_strength"],
        )
        with use_grounded_executor(self.backend.model, state):
            output = self.backend.language_forward(prepared)
        result = {
            "loss": output.loss,
            "loss_language": output.loss,
            "language_output": output,
            "language_labels": prepared.labels,
            "core_output": core,
            "execution": execution,
            "gradient_mask": selected_gradient_mask,
        }
        if parent_logits is not None:
            result["parent_logits"] = parent_logits
        return result

    def forward(self, stage: str, **kwargs: Any) -> dict[str, Any]:
        stage = str(stage).upper()
        if stage == "A":
            return self.forward_stage_a(**kwargs)
        if stage == "B":
            return self.forward_stage_b(**kwargs)
        if stage == "C":
            return self.forward_stage_c(**kwargs)
        raise ValueError("stage must be A, B, or C")

    @torch.inference_mode()
    def predict_plan(self, images: torch.Tensor) -> GroundedCoreOutput:
        self.eval()
        _, patches = self._patches(images)
        return self.grounded_core(patches)

    @staticmethod
    def _reject_extras(extras: Mapping[str, Any]) -> None:
        forbidden = [
            key for key in extras if any(term in key.lower() for term in FORMAL_FORBIDDEN)
        ]
        if forbidden:
            raise ValueError(f"Formal image-only inference rejects {sorted(forbidden)}")
        if extras:
            raise TypeError(f"Unexpected formal inputs: {sorted(extras)}")

    @torch.inference_mode()
    def generate(
        self,
        *,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        threshold_policy: GroundedThresholdPolicy,
        max_new_tokens: int = 160,
        min_new_tokens: int = 1,
        num_beams: int = 1,
        length_penalty: float = 1.0,
        repetition_penalty: float = 1.0,
        **extras: Any,
    ) -> dict[str, Any]:
        """Formal image-only path; reference/oracle inputs do not exist."""

        self._reject_extras(extras)
        self.eval()
        images, patches = self._patches(images)
        core = self.grounded_core(patches)
        execution = formal_execution_payload(core, threshold_policy)
        prepared = self.backend.prepare_multimodal(
            input_ids, attention_mask, images, None, patch_tokens=patches
        )
        state = GroundedExecutionState(
            execution["active_condition_mask"],
            execution["condition_evidence"],
            execution["gate_strength"],
        )
        with use_grounded_executor(self.backend.model, state):
            ids = self.backend.generate_from_embeddings(
                prepared,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                repetition_penalty=repetition_penalty,
            )
        reports = self.backend.tokenizer.batch_decode(ids, skip_special_tokens=True)
        return {
            "generated_ids": ids,
            "reports": [" ".join(report.split()) for report in reports],
            "audit_plan": execution["audit_plan"],
            "active_condition_mask": execution["active_condition_mask"],
            "plan_no_finding_hierarchy_conflict": execution[
                "plan_no_finding_hierarchy_conflict"
            ],
            "plan_no_finding_authorization_conflict": execution[
                "plan_no_finding_authorization_conflict"
            ],
            # Backward-compatible planner-side alias. This is not report NF-C.
            "no_finding_conflict": execution["no_finding_conflict"],
            "formal_inference": True,
            "reference_plan_used": False,
            "lineage_kind": self.lineage_kind,
        }

    @torch.inference_mode()
    def generate_language_parent(
        self,
        *,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 160,
        min_new_tokens: int = 1,
        num_beams: int = 1,
        length_penalty: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> dict[str, Any]:
        """Stage-A image-only parent with planner and executor fully bypassed."""

        self.eval()
        images, patches = self._patches(images)
        prepared = self.backend.prepare_multimodal(
            input_ids, attention_mask, images, None, patch_tokens=patches
        )
        with use_grounded_executor(self.backend.model, None):
            ids = self.backend.generate_from_embeddings(
                prepared,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                repetition_penalty=repetition_penalty,
            )
        reports = self.backend.tokenizer.batch_decode(ids, skip_special_tokens=True)
        return {
            "generated_ids": ids,
            "reports": [" ".join(report.split()) for report in reports],
            "formal_inference": True,
            "planner_used": False,
            "executor_used": False,
            "reference_plan_used": False,
            "lineage_kind": self.lineage_kind,
        }
