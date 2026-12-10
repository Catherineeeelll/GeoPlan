"""Report loss, free-generation gates, and analysis-only phrase probes."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F

from .plan_schema import CHEXPERT_LABELS


# Used only by the causal executor probe. Formal training always applies the
# standard full-report language-modeling objective and never token reweighting.
PROBE_CONDITION_PHRASES = {
    "ENLARGED_CARDIOMEDIASTINUM": (
        "enlarged cardiomediastinal silhouette",
        "widened mediastinum",
    ),
    "CARDIOMEGALY": (
        "cardiomegaly",
        "cardiac enlargement",
        "enlarged cardiac silhouette",
        "heart is enlarged",
    ),
    "LUNG_OPACITY": (
        "lung opacity",
        "lung opacities",
        "pulmonary opacity",
        "airspace opacity",
        "opacification",
        "infiltrate",
    ),
    "LUNG_LESION": (
        "lung lesion",
        "pulmonary nodule",
        "lung nodule",
        "pulmonary mass",
    ),
    "EDEMA": ("pulmonary edema", "interstitial edema", "vascular congestion"),
    "CONSOLIDATION": ("consolidation", "airspace disease"),
    "PNEUMONIA": ("pneumonia", "infectious infiltrate"),
    "ATELECTASIS": ("atelectasis", "atelectatic"),
    "PNEUMOTHORAX": ("pneumothorax",),
    "PLEURAL_EFFUSION": ("pleural effusion", "pleural effusions"),
    "PLEURAL_OTHER": ("pleural thickening", "pleural abnormality"),
    "FRACTURE": ("fracture", "fractures"),
    "SUPPORT_DEVICES": (
        "support device",
        "chest tube",
        "endotracheal tube",
        "enteric tube",
        "central venous catheter",
        "picc line",
        "pacemaker",
    ),
}


def _phrase_tokenizations(tokenizer, phrase: str) -> list[list[int]]:
    variants: list[list[int]] = []
    for text in (phrase, f" {phrase}"):
        encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        ids = [int(value) for value in encoded]
        if ids and ids not in variants:
            variants.append(ids)
    return variants


def condition_phrase_token_mask(
    labels: torch.Tensor,
    selected_conditions: torch.Tensor,
    tokenizer,
) -> torch.Tensor:
    """Return conservative phrase spans for the analysis-only causal probe."""

    if labels.ndim != 2 or selected_conditions.ndim != 2:
        raise ValueError("labels and selected_conditions must be rank two")
    if labels.size(0) != selected_conditions.size(0):
        raise ValueError("language and selected-condition batch sizes differ")
    if selected_conditions.size(1) != len(CHEXPERT_LABELS) - 1:
        raise ValueError("selected_conditions must contain 13 conditions")
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for condition_index, condition in enumerate(CHEXPERT_LABELS[:-1]):
        if not bool(selected_conditions[:, condition_index].any()):
            continue
        patterns = [
            ids
            for phrase in PROBE_CONDITION_PHRASES[condition]
            for ids in _phrase_tokenizations(tokenizer, phrase)
        ]
        for batch_index in range(labels.size(0)):
            if not bool(selected_conditions[batch_index, condition_index]):
                continue
            sequence = labels[batch_index]
            for pattern in patterns:
                phrase_ids = torch.tensor(
                    pattern, device=labels.device, dtype=labels.dtype
                )
                for start in range(0, sequence.numel() - phrase_ids.numel() + 1):
                    if torch.equal(
                        sequence[start : start + phrase_ids.numel()], phrase_ids
                    ):
                        mask[
                            batch_index, start : start + phrase_ids.numel()
                        ] = True
    return mask


def shifted_causal_tensors(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected logits [B,T,V] and labels [B,T]")
    shifted_logits = logits[:, :-1].contiguous()
    shifted_labels = labels[:, 1:].contiguous()
    valid = shifted_labels >= 0
    return shifted_logits, shifted_labels, valid


def report_language_modeling_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Standard shifted causal language-modeling loss over report tokens."""

    shifted_logits, shifted_labels, valid = shifted_causal_tensors(logits, labels)
    safe_labels = shifted_labels.masked_fill(~valid, 0)
    raw = F.cross_entropy(
        shifted_logits.float().reshape(-1, shifted_logits.size(-1)),
        safe_labels.reshape(-1),
        reduction="none",
    ).view_as(shifted_labels)
    weight = valid.to(raw.dtype)
    if not bool(weight.any()):
        return shifted_logits.sum() * 0.0
    return (raw * weight).sum() / weight.sum().clamp_min(1.0)


def stage_a_free_generation_gate(
    candidate: Mapping[str, float],
    parent: Mapping[str, float],
) -> tuple[bool, list[str]]:
    """Reject loss-only selection and all-NLG regression."""

    required = (
        "ce_example_f1",
        "BLEU_1",
        "BLEU_4",
        "METEOR",
        "ROUGE_L",
        "unique_report_ratio",
        "top_template_ratio",
        "mean_report_words",
        "early_eos_rate",
    )
    missing = [
        f"{side}.{key}"
        for side, payload in (("candidate", candidate), ("parent", parent))
        for key in required
        if key not in payload
    ]
    if missing:
        return False, [f"missing metrics: {', '.join(missing)}"]
    failures: list[str] = []
    nlg = ("BLEU_1", "BLEU_4", "METEOR", "ROUGE_L")
    if all(float(candidate[key]) < float(parent[key]) for key in nlg):
        failures.append("all four NLG metrics declined")
    if float(candidate["unique_report_ratio"]) < 0.95 * float(
        parent["unique_report_ratio"]
    ):
        failures.append("unique report ratio regressed by more than 5%")
    if float(candidate["top_template_ratio"]) > max(
        0.10, 1.20 * float(parent["top_template_ratio"])
    ):
        failures.append("top template ratio collapsed")
    if float(candidate["mean_report_words"]) < 0.85 * float(
        parent["mean_report_words"]
    ):
        failures.append("mean report length regressed by more than 15%")
    if float(candidate["early_eos_rate"]) > float(parent["early_eos_rate"]) + 0.02:
        failures.append("early EOS rate worsened")
    if float(candidate["ce_example_f1"]) < float(parent["ce_example_f1"]) - 0.01:
        failures.append("CE Example-F1 regressed by more than 0.01")
    return not failures, failures
