"""Auditable Stage A/B/C training loop with strict parameter scopes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from .data import canonicalize_label_sequence
from .grounded_checkpoint import checkpoint_payload, save_grounded_checkpoint
from .grounded_planner import GroundedThresholdPolicy
from .integrity import verify_official_llava_rad
from .language_alignment import report_language_modeling_loss
from .runtime import (
    DeterministicEpochSampler,
    capture_rng_state,
    move_batch,
    restore_rng_state,
)


class GroundedStageTrainer:
    def __init__(
        self,
        *,
        model,
        loader,
        config: dict[str, Any],
        stage: str,
        output_dir: str | Path,
        max_samples: int,
        threshold_policy: GroundedThresholdPolicy | None = None,
        parent_checkpoint: str | Path | None = None,
        resume_checkpoint: str | Path | None = None,
        resume_payload: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.loader = loader
        self.config = config
        self.stage = str(stage).upper()
        if self.stage not in {"A", "B", "C"}:
            raise ValueError("stage must be A, B, or C")
        if self.stage == "C" and threshold_policy is None:
            raise ValueError("Stage C requires a locked threshold policy")
        self.threshold_policy = threshold_policy
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_samples = int(max_samples)
        if self.max_samples < 1:
            raise ValueError("max_samples must be positive")
        self.parent_checkpoint = parent_checkpoint or (
            (resume_payload or {}).get("parent_checkpoint")
        )
        self.resume_checkpoint = resume_checkpoint
        self.samples_seen = int(
            (resume_payload or {}).get("samples_seen", 0)
        )
        if resume_payload is not None and self.max_samples <= self.samples_seen:
            raise ValueError(
                "Resume max_samples is a total target and must exceed samples_seen"
            )
        self.dataset_size = len(loader.dataset)
        if self.dataset_size < 1:
            raise ValueError("Training dataset is empty")
        if not isinstance(loader.sampler, DeterministicEpochSampler):
            raise ValueError(
                "Training requires DeterministicEpochSampler for exact resume"
            )
        if resume_payload is not None:
            training_state = resume_payload.get("training_state")
            if not isinstance(training_state, dict):
                raise RuntimeError("Resume checkpoint lacks training_state")
            if training_state.get("sampler_schema") != loader.sampler.schema:
                raise RuntimeError("Resume sampler schema differs from runtime")
            if int(training_state.get("dataset_size", -1)) != self.dataset_size:
                raise RuntimeError("Resume dataset size differs from checkpoint")
        self.model.configure_trainable_stage(self.stage)
        if self.stage == "B":
            strategy = str(
                config["stage_b"].get("state_class_balance", "")
            )
            if strategy != "inverse_sqrt_train_frequency_v1":
                raise ValueError(
                    "Stage B requires registered train-only state balancing"
                )
            self.model.grounded_core.planner.set_state_class_weights(
                self._stage_b_state_class_weights(loader)
            )
        parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        if not parameters:
            raise RuntimeError(f"Stage {self.stage} has no trainable parameters")
        stage_config = config[f"stage_{self.stage.lower()}"]
        self.base_learning_rate = float(stage_config["learning_rate"])
        self.optimizer = torch.optim.AdamW(
            parameters,
            lr=self.base_learning_rate,
            weight_decay=float(config["training"].get("weight_decay", 0.01)),
            betas=(
                float(config["training"].get("adam_beta1", 0.9)),
                float(config["training"].get("adam_beta2", 0.999)),
            ),
            eps=float(config["training"].get("adam_epsilon", 1e-8)),
        )
        if resume_payload and resume_payload.get("optimizer"):
            self.optimizer.load_state_dict(resume_payload["optimizer"])
        self.accumulation = int(
            config["training"].get("gradient_accumulation_steps", 1)
        )
        if self.accumulation < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        self.scheduler_name = str(
            config["training"].get("scheduler", "cosine")
        ).lower()
        if self.scheduler_name not in {"constant", "cosine"}:
            raise ValueError("scheduler must be 'constant' or 'cosine'")
        self.warmup_updates = int(config["training"].get("warmup_updates", 500))
        if self.warmup_updates < 0:
            raise ValueError("warmup_updates must be nonnegative")
        # Command-line max_samples can stop a preflight early, but must never
        # redefine the registered schedule that a resumed formal run follows.
        self.schedule_total_samples = int(stage_config["max_samples"])
        if self.schedule_total_samples < self.max_samples:
            raise ValueError(
                "max_samples cannot exceed the registered schedule total"
            )
        if resume_payload is not None:
            training_state = resume_payload["training_state"]
            if int(training_state.get("sampler_seed", -1)) != loader.sampler.seed:
                raise RuntimeError("Resume sampler seed differs from config")
            if int(
                training_state.get("gradient_accumulation_steps", -1)
            ) != self.accumulation:
                raise RuntimeError(
                    "Resume gradient accumulation differs from checkpoint"
                )
            if training_state.get("optimizer_boundary") is not True:
                raise RuntimeError("Resume checkpoint is mid optimizer step")
            expected_schedule = {
                "scheduler": self.scheduler_name,
                "warmup_updates": self.warmup_updates,
                "schedule_total_samples": self.schedule_total_samples,
                "base_learning_rate": self.base_learning_rate,
            }
            actual_schedule = training_state.get("learning_rate_schedule")
            if actual_schedule != expected_schedule:
                raise RuntimeError("Resume learning-rate schedule differs from config")
        self.max_grad_norm = float(config["training"].get("max_grad_norm", 1.0))
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        self.bf16 = bool(config["training"].get("bf16", True))
        self.checkpoint_interval = int(
            config["training"].get("checkpoint_interval_samples", 512)
        )
        if self.checkpoint_interval < 1:
            raise ValueError("checkpoint_interval_samples must be positive")
        third_party = verify_official_llava_rad(
            config["model"]["source_root"]
        )
        if not third_party["untouched"]:
            raise RuntimeError(f"Third-party source mismatch: {third_party['failures']}")
        self.log_path = self.output_dir / "training_log.jsonl"
        if resume_payload is not None:
            rng_state = resume_payload.get("rng_state")
            if not isinstance(rng_state, dict):
                raise RuntimeError("Resume checkpoint lacks RNG state")
            restore_rng_state(rng_state)

    def _stage_b_state_class_weights(self, loader) -> torch.Tensor:
        """Derive fixed weights from train annotations without loading images."""

        dataset = loader.dataset
        samples = getattr(dataset, "samples", None)
        mapping = getattr(dataset, "label_mapping", None)
        if samples is None or mapping is None:
            raise ValueError(
                "Stage B class weights require the full natural train dataset"
            )
        counts = torch.zeros(14, 4, dtype=torch.float64)
        for sample in samples:
            labels = canonicalize_label_sequence(
                sample.get("labels", []), mapping
            )
            for condition, state in enumerate(labels):
                counts[condition, int(state)] += 1.0
        if bool(counts.sum(dim=1).eq(0).any()):
            raise ValueError("A condition has no registered training labels")
        weights = torch.zeros_like(counts)
        present = counts > 0
        weights[present] = counts[present].rsqrt()
        # Normalize each condition to expected sample weight one. Clipping is
        # fixed by protocol, not selected on validation/test.
        normalizer = (
            (counts * weights).sum(dim=1)
            / counts.sum(dim=1).clamp_min(1.0)
        )
        weights = weights / normalizer[:, None].clamp_min(1e-12)
        weights = weights.clamp(0.25, 4.0)
        weights[~present] = 0.0
        return weights.float()

    def _learning_rate_multiplier(self, samples_seen: int) -> float:
        if self.scheduler_name == "constant":
            return 1.0
        total = float(self.schedule_total_samples)
        progress = min(max(float(samples_seen), 0.0), total)
        micro_batch = int(self.config["training"].get("batch_size", 1))
        warmup = float(self.warmup_updates * self.accumulation * micro_batch)
        if warmup > 0.0 and progress <= warmup:
            return progress / warmup
        decay_total = max(total - warmup, 1.0)
        decay_progress = min(max((progress - warmup) / decay_total, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * decay_progress))

    def _set_learning_rate(self) -> float:
        learning_rate = self.base_learning_rate * self._learning_rate_multiplier(
            self.samples_seen
        )
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate

    def _stage_a_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict]:
        output = self.model.forward_stage_a(
            images=batch["images"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            language_labels=batch["language_labels"],
            clinical_labels=batch["clinical_labels"],
            return_parent_logits=False,
        )
        labels = output["language_labels"]
        language = output["language_output"].loss
        if language is None:
            language = report_language_modeling_loss(
                output["language_output"].logits,
                labels,
            )
        return language, {"language": float(language.detach())}

    def _stage_b_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict]:
        output = self.model.forward_stage_b(
            images=batch["images"],
            clinical_labels=batch["clinical_labels"],
        )
        plan = output["plan"]
        return output["loss"], {
            "state": float(plan["loss_state"].detach()),
            "group_state": float(plan["loss_group_state"].detach()),
            "visual_plan": float(plan["loss_visual_plan"].detach()),
            "cross_level_consistency": float(
                plan["loss_group_consistency"].detach()
            ),
            "unsupported_positive": float(
                plan["loss_unsupported_positive"].detach()
            ),
            "group_consistency": float(
                plan["loss_group_consistency"].detach()
            ),
            "no_finding_conflict": float(
                plan["loss_no_finding_conflict"].detach()
            ),
            "hierarchy": float(plan["loss_hierarchy"].detach()),
            "grounding_diversity": float(
                plan["loss_grounding_diversity"].detach()
            ),
        }

    def _stage_c_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict]:
        settings = self.config["stage_c"]
        objective = str(
            settings.get(
                "language_objective",
                "full_report_predicted_authorization_v1",
            )
        )
        preservation_weight = float(
            settings.get("parent_preservation_weight", 0.0)
        )
        if preservation_weight != 0.0:
            raise ValueError(
                "Formal Stage C requires parent_preservation_weight=0.0"
            )
        output = self.model.forward_stage_c(
            images=batch["images"],
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            language_labels=batch["language_labels"],
            threshold_policy=self.threshold_policy,
            credit_mode=str(
                settings.get(
                    "credit_mode",
                    "all_predicted_authorization_v1",
                )
            ),
            return_parent_logits=False,
        )
        labels = output["language_labels"]
        if objective == "full_report_predicted_authorization_v1":
            # The submitted paper specifies standard language modeling with the
            # frozen planner's predicted authorization. Do not use reference or
            # oracle authorization here; labels are only the report target.
            local_token_mask = labels >= 0
            language = output["language_output"].loss
            if language is None:
                language = report_language_modeling_loss(
                    output["language_output"].logits,
                    labels,
                )
        else:
            raise ValueError(
                f"Unsupported Stage-C language_objective: {objective!r}"
            )
        preservation = language.detach() * 0.0
        loss = language
        active = output["execution"]["active_condition_mask"]
        return loss, {
            "language": float(language.detach()),
            "parent_kl": float(preservation.detach()),
            "active_rate": float(active.float().mean().detach()),
            "credited_condition_rate": float(
                output["gradient_mask"].float().mean().detach()
            ),
            "report_token_rate": float(
                local_token_mask.float().mean().detach()
            ),
            "language_objective": objective,
        }

    def _save(self, name: str) -> Path:
        path = self.output_dir / name
        payload = checkpoint_payload(
            self.model,
            config=self.config,
            stage=self.stage,
            samples_seen=self.samples_seen,
            parent_checkpoint=self.parent_checkpoint,
            resume_checkpoint=self.resume_checkpoint,
            optimizer_state=self.optimizer.state_dict(),
            threshold_policy=self.threshold_policy,
            rng_state=capture_rng_state(),
            training_state={
                "dataset_size": self.dataset_size,
                "sampler_schema": self.loader.sampler.schema,
                "sampler_seed": self.loader.sampler.seed,
                "gradient_accumulation_steps": self.accumulation,
                "optimizer_boundary": True,
                "learning_rate_schedule": {
                    "scheduler": self.scheduler_name,
                    "warmup_updates": self.warmup_updates,
                    "schedule_total_samples": self.schedule_total_samples,
                    "base_learning_rate": self.base_learning_rate,
                },
            },
        )
        save_grounded_checkpoint(path, payload)
        return path

    def run(self) -> Path:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        micro_step = 0
        pending_backward = False
        checkpoint_bucket = self.samples_seen // self.checkpoint_interval
        while self.samples_seen < self.max_samples:
            self.loader.sampler.set_samples_seen(self.samples_seen)
            progressed = False
            for raw_batch in self.loader:
                progressed = True
                batch = move_batch(raw_batch)
                batch_size = int(batch["images"].size(0))
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=self.bf16,
                ):
                    if self.stage == "A":
                        loss, details = self._stage_a_loss(batch)
                    elif self.stage == "B":
                        loss, details = self._stage_b_loss(batch)
                    else:
                        loss, details = self._stage_c_loss(batch)
                    scaled = loss / float(self.accumulation)
                differentiable = bool(scaled.requires_grad)
                if differentiable:
                    scaled.backward()
                    pending_backward = True
                micro_step += 1
                self.samples_seen += batch_size
                if micro_step % self.accumulation == 0:
                    if pending_backward:
                        torch.nn.utils.clip_grad_norm_(
                            [
                                parameter
                                for parameter in self.model.parameters()
                                if parameter.requires_grad
                            ],
                            self.max_grad_norm,
                        )
                        self._set_learning_rate()
                        self.optimizer.step()
                        pending_backward = False
                    self.optimizer.zero_grad(set_to_none=True)
                record = {
                    "stage": self.stage,
                    "samples_seen": self.samples_seen,
                    "loss": float(loss.detach()),
                    "differentiable": differentiable,
                    "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                    **details,
                }
                with self.log_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
                current_bucket = self.samples_seen // self.checkpoint_interval
                optimizer_boundary = (
                    micro_step % self.accumulation == 0 and not pending_backward
                )
                if current_bucket > checkpoint_bucket and optimizer_boundary:
                    self._save(f"checkpoint_{self.samples_seen:08d}.pt")
                    checkpoint_bucket = current_bucket
                if self.samples_seen >= self.max_samples:
                    break
            if not progressed:
                raise RuntimeError("Training loader yielded no batches")
        if micro_step % self.accumulation and pending_backward:
            torch.nn.utils.clip_grad_norm_(
                [
                    parameter
                    for parameter in self.model.parameters()
                    if parameter.requires_grad
                ],
                self.max_grad_norm,
            )
            self._set_learning_rate()
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        return self._save("checkpoint_final.pt")
