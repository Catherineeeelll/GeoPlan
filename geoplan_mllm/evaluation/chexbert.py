"""CheXbert label extractor used for Clinical Efficacy evaluation."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import BertConfig, BertModel, BertTokenizer

from .clinical_metrics import compute_chexbert_metrics_from_states


class CheXbert(nn.Module):
    def __init__(self, checkpoint_path: str | Path, bert_path: str | Path, device: str):
        super().__init__()
        self.device_name = device
        self.tokenizer = BertTokenizer.from_pretrained(bert_path, local_files_only=True)
        config = BertConfig.from_pretrained(bert_path, local_files_only=True)
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(0.1)
        hidden_size = self.bert.pooler.dense.in_features
        self.linear_heads = nn.ModuleList(
            [nn.Linear(hidden_size, 4) for _ in range(13)] + [nn.Linear(hidden_size, 2)]
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        source = checkpoint["model_state_dict"]
        converted = OrderedDict()
        for key, value in source.items():
            if "bert" in key:
                converted[key.replace("module.bert.", "bert.")] = value
            elif "linear_heads" in key:
                converted[key.replace("module.linear_heads.", "linear_heads.")] = value
        # Transformers releases disagree on whether these BERT buffers are
        # persistent state. Match the installed model instead of hard-coding them.
        expected = self.state_dict()
        converted = OrderedDict(
            (key, value) for key, value in converted.items() if key in expected
        )
        for buffer_name in (
            "bert.embeddings.position_ids",
            "bert.embeddings.token_type_ids",
        ):
            if buffer_name in expected and buffer_name not in converted:
                converted[buffer_name] = expected[buffer_name]
        self.load_state_dict(converted, strict=True)
        self.to(device).eval()

    @torch.inference_mode()
    def forward(self, reports: list[str]) -> torch.Tensor:
        cleaned = [" ".join(report.replace("\n", " ").split()) for report in reports]
        tokenized = self.tokenizer(
            cleaned,
            padding="longest",
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        tokenized = {key: value.to(self.device_name) for key, value in tokenized.items()}
        cls = self.dropout(self.bert(**tokenized).last_hidden_state[:, 0])
        return torch.stack([head(cls).argmax(dim=1) for head in self.linear_heads], dim=1)


def compute_chexbert_metrics(
    references: list[str],
    predictions: list[str],
    checkpoint_path: str | Path,
    bert_path: str | Path,
    device: str = "cuda",
    batch_size: int = 16,
    states_output_path: str | Path | None = None,
) -> dict[str, float]:
    extractor = CheXbert(checkpoint_path, bert_path, device)
    reference_states = []
    prediction_states = []
    for start in range(0, len(references), batch_size):
        reference_states.append(extractor(references[start : start + batch_size]).cpu())
        prediction_states.append(extractor(predictions[start : start + batch_size]).cpu())
    reference_array = torch.cat(reference_states).numpy()
    prediction_array = torch.cat(prediction_states).numpy()
    if states_output_path is not None:
        states_output_path = Path(states_output_path)
        states_output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            states_output_path,
            reference_states=reference_array,
            prediction_states=prediction_array,
        )
    return compute_chexbert_metrics_from_states(reference_array, prediction_array)
