"""LLaVA-Rad conversation construction for the existing GeoPlan dataset."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch


def common_prefix_length(left: torch.Tensor, right: torch.Tensor) -> int:
    length = min(left.numel(), right.numel())
    if length == 0:
        return 0
    unequal = torch.where(left[:length] != right[:length])[0]
    return int(unequal[0].item()) if unequal.numel() else length


class LlavaRadCollator:
    def __init__(
        self,
        source_root: str | Path,
        tokenizer,
        instruction: str = "Provide a description of the findings in the radiology image.",
        max_length: int = 512,
        ignore_index: int = -100,
        include_clinical_context: bool = False,
        clinical_context_template: str = "Clinical indication: {context}",
    ) -> None:
        source_root = Path(source_root).resolve()
        if str(source_root) not in sys.path:
            sys.path.insert(0, str(source_root))
        try:
            from llava.constants import DEFAULT_IMAGE_TOKEN
            from llava.conversation import conv_templates
            from llava.mm_utils import tokenizer_image_token
        except ImportError as exc:
            raise ImportError("Official LLaVA-Rad source is required by the collator") from exc
        self.tokenizer = tokenizer
        self.instruction = instruction
        self.max_length = int(max_length)
        self.ignore_index = int(ignore_index)
        self.include_clinical_context = bool(include_clinical_context)
        self.clinical_context_template = str(clinical_context_template)
        if "{context}" not in self.clinical_context_template:
            raise ValueError("clinical_context_template must contain {context}")
        self.default_image_token = DEFAULT_IMAGE_TOKEN
        self.conv_templates = conv_templates
        self.tokenizer_image_token = tokenizer_image_token
        self.template_name = "v1"

    def _query(self, clinical_context: str = "") -> str:
        parts = [self.default_image_token]
        context = " ".join(str(clinical_context).split())
        if self.include_clinical_context and context:
            parts.append(self.clinical_context_template.format(context=context))
        parts.append(self.instruction)
        return "\n".join(parts)

    def prompt_text(self, clinical_context: str = "") -> str:
        conversation = self.conv_templates[self.template_name].copy()
        conversation.append_message(conversation.roles[0], self._query(clinical_context))
        conversation.append_message(conversation.roles[1], None)
        return conversation.get_prompt()

    def _tokenize(self, text: str) -> torch.Tensor:
        ids = self.tokenizer_image_token(
            text, self.tokenizer, return_tensors="pt"
        )
        return ids[: self.max_length]

    def _conversation_ids(
        self, report: str, clinical_context: str = ""
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not str(report).strip():
            raise ValueError(
                "Reference report is empty after normalization; the dataset "
                "must exclude non-report rows before collation"
            )
        query = self._query(clinical_context)
        prefix = self.conv_templates["v1"].copy()
        prefix.append_message(prefix.roles[0], query)
        prefix.append_message(prefix.roles[1], None)
        prefix_ids = self._tokenize(prefix.get_prompt())

        full = self.conv_templates["v1"].copy()
        full.append_message(full.roles[0], query)
        full.append_message(full.roles[1], report)
        input_ids = self._tokenize(full.get_prompt())
        prefix_length = common_prefix_length(prefix_ids, input_ids)
        if prefix_length < 4:
            raise RuntimeError("Conversation template prefix does not match the full prompt")
        labels = input_ids.clone()
        labels[:prefix_length] = self.ignore_index
        if not bool((labels != self.ignore_index).any()):
            raise RuntimeError(
                "Non-empty report was fully truncated; increase max_length or "
                "reduce the non-supervised prompt token budget"
            )
        return input_ids, labels

    def prompt_ids(self, clinical_context: str = "") -> torch.Tensor:
        return self._tokenize(self.prompt_text(clinical_context))

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        contexts = [str(sample.get("clinical_context", "")) for sample in samples]
        tokenized = [
            self._conversation_ids(sample["report"], context)
            for sample, context in zip(samples, contexts)
        ]
        max_length = max(ids.numel() for ids, _ in tokenized)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        input_ids = torch.full((len(samples), max_length), pad_id, dtype=torch.long)
        labels = torch.full(
            (len(samples), max_length), self.ignore_index, dtype=torch.long
        )
        attention_mask = torch.zeros((len(samples), max_length), dtype=torch.long)
        for index, (ids, targets) in enumerate(tokenized):
            length = ids.numel()
            input_ids[index, :length] = ids
            labels[index, :length] = targets
            attention_mask[index, :length] = 1
        return {
            "images": torch.stack([sample["pixel_values"] for sample in samples]),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "language_labels": labels,
            "clinical_labels": torch.stack([sample["labels"] for sample in samples]),
            "study_ids": [sample["study_id"] for sample in samples],
            "report_ids": [sample.get("report_id") for sample in samples],
            "image_ids": [
                sample.get("image_id")
                or sample.get("dicom_id")
                or sample.get("image_path", "")
                for sample in samples
            ],
            "reports": [sample["report"] for sample in samples],
            "clinical_contexts": contexts,
        }


class LlavaRadGenerationCollator(LlavaRadCollator):
    """Build image-only prompts without leaking reference reports into generation."""

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        contexts = [str(sample.get("clinical_context", "")) for sample in samples]
        tokenized = [self.prompt_ids(context) for context in contexts]
        max_length = max(ids.numel() for ids in tokenized)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        input_ids = torch.full((len(samples), max_length), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(samples), max_length), dtype=torch.long)
        for index, ids in enumerate(tokenized):
            input_ids[index, : ids.numel()] = ids
            attention_mask[index, : ids.numel()] = 1
        return {
            "images": torch.stack([sample["pixel_values"] for sample in samples]),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "clinical_labels": torch.stack([sample["labels"] for sample in samples]),
            "study_ids": [sample["study_id"] for sample in samples],
            "report_ids": [sample.get("report_id") for sample in samples],
            "image_ids": [
                sample.get("image_id")
                or sample.get("dicom_id")
                or sample.get("image_path", "")
                for sample in samples
            ],
            "reports": [sample["report"] for sample in samples],
            "clinical_contexts": contexts,
        }
