#!/usr/bin/env python
"""128-sample teacher-forced causal probe for the grounded local executor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from geoplan_mllm.config import load_config
from geoplan_mllm.grounded_checkpoint import (
    load_grounded_checkpoint,
    threshold_policy_payload,
)
from geoplan_mllm.grounded_core import formal_execution_payload
from geoplan_mllm.grounded_dual_executor import (
    GroundedExecutionState,
    use_grounded_executor,
)
from geoplan_mllm.grounded_calibration import load_threshold_policy
from geoplan_mllm.language_alignment import condition_phrase_token_mask
from geoplan_mllm.runtime import (
    build_loader,
    build_model,
    move_batch,
    seed_everything,
)
from geoplan_mllm.protocol import development_artifact_provenance


def token_logprob(
    logits: torch.Tensor,
    labels: torch.Tensor,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    shifted_labels = labels[:, 1:]
    valid = shifted_labels.ne(-100)
    if token_mask is not None:
        if token_mask.shape != labels.shape:
            raise ValueError("token_mask must match labels")
        valid = valid & token_mask[:, 1:].bool()
    safe = shifted_labels.masked_fill(~valid, 0)
    logprob = logits[:, :-1].float().log_softmax(dim=-1)
    selected = logprob.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return selected[valid]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threshold-policy", required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", required=True)
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Grounded executor probe requires CUDA")
    if args.samples != 128:
        raise ValueError("The preregistered causal probe uses exactly 128 samples")
    config = load_config(args.config)
    seed_everything(int(config["experiment"]["seed"]))
    model = build_model(config, load_4bit=args.load_4bit)
    checkpoint_payload = load_grounded_checkpoint(
        args.checkpoint, model, expected_stage="C", strict=True
    )
    policy = load_threshold_policy(args.threshold_policy)
    if checkpoint_payload.get("threshold_policy") != threshold_policy_payload(policy):
        raise RuntimeError("Probe threshold policy differs from checkpoint lineage")
    model.configure_trainable_stage("C")
    model.eval()
    loader = build_loader(
        config,
        model,
        config["data"]["train_split"],
        batch_size=int(args.batch_size),
        shuffle=False,
        generation=False,
    )
    matched_logprob: list[torch.Tensor] = []
    parent_logprob: list[torch.Tensor] = []
    shuffled_logprob: list[torch.Tensor] = []
    matched_non_target_logprob: list[torch.Tensor] = []
    parent_non_target_logprob: list[torch.Tensor] = []
    effect_samples = 0
    active_samples = 0
    null_identity_max = 0.0
    inactive_identity_max = 0.0
    seen = 0
    for raw in loader:
        batch = move_batch(raw)
        remaining = args.samples - seen
        if batch["images"].size(0) > remaining:
            batch = {
                key: value[:remaining] if isinstance(value, torch.Tensor) else value[:remaining]
                for key, value in batch.items()
            }
        images, patches = model._patches(batch["images"])
        with torch.no_grad():
            core = model.grounded_core(patches)
            execution = formal_execution_payload(core, policy)
            prepared = model.backend.prepare_multimodal(
                batch["input_ids"],
                batch["attention_mask"],
                images,
                batch["language_labels"],
                patch_tokens=patches,
            )
            full_state = GroundedExecutionState(
                execution["active_condition_mask"],
                execution["condition_evidence"],
                execution["gate_strength"],
            )
            with use_grounded_executor(model.backend.model, full_state):
                matched = model.backend.language_forward(prepared).logits
            with use_grounded_executor(model.backend.model, None):
                parent = model.backend.language_forward(prepared).logits
                null_repeat = model.backend.language_forward(prepared).logits
            inactive_state = GroundedExecutionState(
                torch.zeros_like(execution["active_condition_mask"]),
                execution["condition_evidence"],
                execution["gate_strength"],
            )
            with use_grounded_executor(model.backend.model, inactive_state):
                inactive = model.backend.language_forward(prepared).logits
            if matched.size(0) > 1:
                shuffled_state = GroundedExecutionState(
                    execution["active_condition_mask"].roll(1, 0),
                    execution["condition_evidence"].roll(1, 0),
                    execution["gate_strength"].roll(1, 0),
                )
                with use_grounded_executor(model.backend.model, shuffled_state):
                    shuffled = model.backend.language_forward(prepared).logits
            else:
                shuffled = parent
        labels = prepared.labels
        supported_active = execution["active_condition_mask"] & (
            batch["clinical_labels"][:, :13] == 1
        )
        local_mask = condition_phrase_token_mask(
            labels,
            supported_active,
            model.backend.tokenizer,
        )
        if bool(local_mask.any()):
            matched_logprob.append(
                token_logprob(matched, labels, local_mask).cpu()
            )
            parent_logprob.append(
                token_logprob(parent, labels, local_mask).cpu()
            )
            shuffled_logprob.append(
                token_logprob(shuffled, labels, local_mask).cpu()
            )
        non_target_mask = ~local_mask
        matched_non_target_logprob.append(
            token_logprob(matched, labels, non_target_mask).cpu()
        )
        parent_non_target_logprob.append(
            token_logprob(parent, labels, non_target_mask).cpu()
        )
        active_sample = execution["active_condition_mask"].any(dim=1)
        differences = (matched.float() - parent.float()).abs().flatten(1).max(dim=1).values
        active_samples += int(active_sample.sum())
        effect_samples += int((active_sample & differences.gt(0)).sum())
        null_identity_max = max(
            null_identity_max,
            float((null_repeat - parent).abs().max().cpu()),
        )
        inactive_identity_max = max(
            inactive_identity_max,
            float((inactive - parent).abs().max().cpu()),
        )
        seen += int(batch["images"].size(0))
        if seen >= args.samples:
            break
    if seen != args.samples:
        raise RuntimeError(f"Probe expected 128 samples, observed {seen}")
    if not matched_logprob:
        raise RuntimeError(
            "Probe found no recognized local positive phrase tokens; "
            "condition-local execution cannot be audited"
        )
    matched_tokens = torch.cat(matched_logprob)
    parent_tokens = torch.cat(parent_logprob)
    shuffled_tokens = torch.cat(shuffled_logprob)
    matched_mean = float(matched_tokens.mean())
    parent_mean = float(parent_tokens.mean())
    shuffled_mean = float(shuffled_tokens.mean())
    matched_non_target_mean = float(
        torch.cat(matched_non_target_logprob).mean()
    )
    parent_non_target_mean = float(
        torch.cat(parent_non_target_logprob).mean()
    )
    result = {
        "schema": "geoplan_grounded_executor_causal_probe_v1",
        "analysis_only": True,
        "formal_model_result": False,
        "test_accessed": False,
        "provenance": development_artifact_provenance(
            config,
            checkpoint=args.checkpoint,
            checkpoint_payload=checkpoint_payload,
            split="train",
            threshold_policy=args.threshold_policy,
        ),
        "num_examples": seen,
        "active_examples": active_samples,
        "local_phrase_tokens": int(matched_tokens.numel()),
        "causal_effect_rate": effect_samples / max(active_samples, 1),
        "null_identity_max_abs": null_identity_max,
        "inactive_identity_max_abs": inactive_identity_max,
        "matched_target_logprob": matched_mean,
        "parent_target_logprob": parent_mean,
        "shuffle_target_logprob": shuffled_mean,
        "matched_target_logprob_delta": matched_mean - parent_mean,
        "matched_minus_shuffle_target_logprob": matched_mean - shuffled_mean,
        "matched_non_target_logprob": matched_non_target_mean,
        "parent_non_target_logprob": parent_non_target_mean,
        "non_target_logprob_delta": (
            matched_non_target_mean - parent_non_target_mean
        ),
        "teacher_forced_probe_only": True,
        "free_generation_gate_still_required": True,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
