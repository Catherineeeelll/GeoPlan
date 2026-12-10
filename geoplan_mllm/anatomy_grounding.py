"""Anatomy-query pooling over public LLaVA-Rad patch tokens.

The returned attention is weakly supervised evidence, not a localization label.
No condition classifier in this module receives a shared mean-pooled image
vector.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .plan_schema import CHEXPERT_LABELS


ANATOMY_GROUPS = (
    "CARDIAC_MEDIASTINAL",
    "LUNGS_PARENCHYMA",
    "PLEURAL",
    "SKELETAL",
    "SUPPORT_DEVICES",
)

# The ontology mapping has exactly one parent for every abnormal condition.
# NO_FINDING is a parallel report-level state and has no anatomy parent.
CONDITION_TO_ANATOMY = {
    "ENLARGED_CARDIOMEDIASTINUM": ("CARDIAC_MEDIASTINAL",),
    "CARDIOMEGALY": ("CARDIAC_MEDIASTINAL",),
    "LUNG_OPACITY": ("LUNGS_PARENCHYMA",),
    "LUNG_LESION": ("LUNGS_PARENCHYMA",),
    "EDEMA": ("LUNGS_PARENCHYMA",),
    "CONSOLIDATION": ("LUNGS_PARENCHYMA",),
    "PNEUMONIA": ("LUNGS_PARENCHYMA",),
    "ATELECTASIS": ("LUNGS_PARENCHYMA",),
    "PNEUMOTHORAX": ("PLEURAL",),
    "PLEURAL_EFFUSION": ("PLEURAL",),
    "PLEURAL_OTHER": ("PLEURAL",),
    "FRACTURE": ("SKELETAL",),
    "SUPPORT_DEVICES": ("SUPPORT_DEVICES",),
    "NO_FINDING": (),
}

def condition_to_group_matrix(
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the fixed mapping; the parentless No Finding row is all zero."""

    matrix = torch.zeros(
        len(CHEXPERT_LABELS),
        len(ANATOMY_GROUPS),
        device=device,
        dtype=dtype,
    )
    group_index = {name: index for index, name in enumerate(ANATOMY_GROUPS)}
    for condition_index, condition in enumerate(CHEXPERT_LABELS):
        groups = CONDITION_TO_ANATOMY[condition]
        if not groups:
            continue
        weight = 1.0 / float(len(groups))
        for group in groups:
            matrix[condition_index, group_index[group]] = weight
    return matrix


@dataclass
class AnatomyGroundingOutput:
    group_evidence: torch.Tensor
    condition_evidence: torch.Tensor
    group_attention: torch.Tensor
    condition_attention: torch.Tensor
    attention_entropy: torch.Tensor
    attention_concentration: torch.Tensor
    condition_to_group: torch.Tensor


class AnatomyAwareEvidencePooler(nn.Module):
    """Two-stage group/condition cross-attention over visual patch tokens."""

    def __init__(
        self,
        visual_dimension: int,
        hidden_dimension: int = 512,
        num_attention_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dimension % num_attention_heads:
            raise ValueError("hidden_dimension must be divisible by num_attention_heads")
        if tuple(CONDITION_TO_ANATOMY) != tuple(CHEXPERT_LABELS):
            raise ValueError("Condition-to-anatomy mapping must follow CHEXPERT_LABELS")
        self.visual_dimension = int(visual_dimension)
        self.hidden_dimension = int(hidden_dimension)
        self.num_attention_heads = int(num_attention_heads)
        self.patch_projection = nn.Sequential(
            nn.LayerNorm(visual_dimension),
            nn.Linear(visual_dimension, hidden_dimension),
        )
        self.group_queries = nn.Parameter(
            torch.empty(len(ANATOMY_GROUPS), hidden_dimension)
        )
        self.condition_queries = nn.Parameter(
            torch.empty(len(CHEXPERT_LABELS), hidden_dimension)
        )
        self.group_attention = nn.MultiheadAttention(
            hidden_dimension,
            num_attention_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.condition_attention = nn.MultiheadAttention(
            hidden_dimension,
            num_attention_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.group_norm = nn.LayerNorm(hidden_dimension)
        self.condition_norm = nn.LayerNorm(hidden_dimension)
        self.condition_group_fusion = nn.Linear(
            2 * hidden_dimension,
            hidden_dimension,
        )
        self.register_buffer(
            "condition_to_group",
            condition_to_group_matrix(),
            # This is a fixed method definition, not learned checkpoint state.
            persistent=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.group_queries, std=0.02)
        nn.init.normal_(self.condition_queries, std=0.02)
        nn.init.xavier_uniform_(self.condition_group_fusion.weight)
        nn.init.zeros_(self.condition_group_fusion.bias)

    @staticmethod
    def _validate_patch_mask(
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError(
                f"Expected patch tokens [B,P,D], got {tuple(patch_tokens.shape)}"
            )
        if patch_tokens.size(1) < 2:
            raise ValueError("Anatomy grounding requires at least two patch tokens")
        if patch_mask is None:
            return torch.ones(
                patch_tokens.shape[:2],
                dtype=torch.bool,
                device=patch_tokens.device,
            )
        if patch_mask.shape != patch_tokens.shape[:2]:
            raise ValueError(
                "patch_mask must match [B,P]: "
                f"{tuple(patch_mask.shape)} vs {tuple(patch_tokens.shape[:2])}"
            )
        patch_mask = patch_mask.to(device=patch_tokens.device, dtype=torch.bool)
        if bool((~patch_mask).all(dim=1).any()):
            raise ValueError("Every image must contain at least one valid patch")
        return patch_mask

    @staticmethod
    def _entropy(
        attention: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Attention is [B,C,A,P]. Compute this calibration signal in float32.
        probability = attention.float().clamp_min(1e-8)
        entropy = -(probability * probability.log()).sum(dim=-1)
        valid_count = patch_mask.long().sum(dim=1).clamp_min(2).float()
        normalized = entropy / valid_count.log()[:, None, None]
        normalized = normalized.clamp(0.0, 1.0)
        normalized = normalized.mean(dim=2)
        return normalized, 1.0 - normalized

    def forward(
        self,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> AnatomyGroundingOutput:
        patch_mask = self._validate_patch_mask(patch_tokens, patch_mask)
        # Vision patches are normally FP16/BF16, while grounded checkpoints
        # retain FP32 master parameters. Training autocast handles this
        # boundary implicitly, but standalone planner evaluation does not.
        projection_dtype = self.patch_projection[0].weight.dtype
        if patch_tokens.dtype != projection_dtype:
            patch_tokens = patch_tokens.to(dtype=projection_dtype)
        patch_hidden = self.patch_projection(patch_tokens)
        batch_size = patch_hidden.size(0)
        group_query = self.group_queries.unsqueeze(0).expand(batch_size, -1, -1)
        group_evidence, group_attention = self.group_attention(
            group_query,
            patch_hidden,
            patch_hidden,
            key_padding_mask=~patch_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        group_evidence = self.group_norm(group_evidence + group_query)
        # PyTorch returns [B,A,G,P]; expose the auditable [B,G,A,P] contract.
        group_attention = group_attention.permute(0, 2, 1, 3).contiguous()

        mapping = self.condition_to_group.to(
            device=group_evidence.device,
            dtype=group_evidence.dtype,
        )
        mapped_group = torch.einsum("cg,bgh->bch", mapping, group_evidence)
        condition_query = self.condition_queries.unsqueeze(0).expand(
            batch_size, -1, -1
        )
        condition_query = self.condition_group_fusion(
            torch.cat([condition_query, mapped_group], dim=-1)
        )
        condition_evidence, condition_attention = self.condition_attention(
            condition_query,
            patch_hidden,
            patch_hidden,
            key_padding_mask=~patch_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        condition_evidence = self.condition_norm(
            condition_evidence + condition_query + mapped_group
        )
        condition_attention = condition_attention.permute(0, 2, 1, 3).contiguous()
        entropy, concentration = self._entropy(condition_attention, patch_mask)
        return AnatomyGroundingOutput(
            group_evidence=group_evidence,
            condition_evidence=condition_evidence,
            group_attention=group_attention,
            condition_attention=condition_attention,
            attention_entropy=entropy,
            attention_concentration=concentration,
            condition_to_group=mapping,
        )


def grounding_diversity_loss(output: AnatomyGroundingOutput) -> torch.Tensor:
    """Penalize identical condition attention within a batch.

    This is only a non-collapse regularizer. It does not create localization
    supervision and must not be reported as a localization metric.
    """

    # Anti-collapse applies to the five anatomy queries. Forcing related
    # observations (for example opacity/consolidation/pneumonia) to attend
    # different patches would manufacture an explanation rather than improve
    # grounding.
    attention = output.group_attention.float().mean(dim=2)
    attention = F.normalize(attention, dim=-1)
    similarity = attention @ attention.transpose(1, 2)
    identity = torch.eye(
        similarity.size(-1),
        device=similarity.device,
        dtype=torch.bool,
    )
    off_diagonal = similarity.masked_select(~identity.unsqueeze(0))
    return off_diagonal.square().mean()
