from __future__ import annotations

import unittest

import torch

from geoplan_mllm.language_alignment import (
    condition_phrase_token_mask,
    report_language_modeling_loss,
)


class _WhitespaceTokenizer:
    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}

    def __call__(self, text: str, add_special_tokens: bool = False):
        del add_special_tokens
        ids = []
        for token in text.strip().split():
            if token not in self.vocabulary:
                self.vocabulary[token] = len(self.vocabulary) + 1
            ids.append(self.vocabulary[token])
        return {"input_ids": ids}


class ReportLanguageModelingTests(unittest.TestCase):
    def test_analysis_probe_marks_only_selected_condition_phrase(self) -> None:
        tokenizer = _WhitespaceTokenizer()
        words = "mild cardiomegaly with small pleural effusion".split()
        labels = torch.tensor(
            [[tokenizer(word, add_special_tokens=False)["input_ids"][0] for word in words]]
        )
        selected = torch.zeros(1, 13, dtype=torch.bool)
        selected[0, 9] = True
        mask = condition_phrase_token_mask(labels, selected, tokenizer)
        self.assertEqual(mask.tolist(), [[False, False, False, False, True, True]])

    def test_empty_supervision_has_exact_zero_loss(self) -> None:
        logits = torch.randn(1, 4, 7, requires_grad=True)
        labels = torch.full((1, 4), -100, dtype=torch.long)
        loss = report_language_modeling_loss(
            logits, labels
        )
        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertEqual(float(logits.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
