#!/usr/bin/env python
"""Single staged training entry for the independent grounded lineage."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from geoplan_mllm.config import load_config
from geoplan_mllm.grounded_calibration import load_threshold_policy
from geoplan_mllm.grounded_checkpoint import (
    load_grounded_checkpoint,
    threshold_policy_payload,
)
from geoplan_mllm.runtime import (
    build_loader,
    build_model,
    seed_everything,
    trainable_parameter_summary,
)
from geoplan_mllm.protocol import semantic_config_payload
from geoplan_mllm.trainer import GroundedStageTrainer


def _cross_stage_contract(config: dict) -> dict:
    semantic = semantic_config_payload(config)
    training = semantic.get("training", {})
    return {
        "experiment": {
            key: semantic.get("experiment", {}).get(key)
            for key in ("seed", "deterministic", "lineage_kind", "test_accessed")
        },
        "protocol": semantic.get("protocol"),
        "data": semantic.get("data"),
        "model": semantic.get("model"),
        "evaluation": semantic.get("evaluation"),
        "planner_loss": semantic.get("planner_loss"),
        "training": {
            key: training.get(key)
            for key in (
                "sampling",
                "batch_size",
                "gradient_accumulation_steps",
                "num_workers",
                "bf16",
                "gradient_checkpointing",
                "optimizer",
                "weight_decay",
                "adam_beta1",
                "adam_beta2",
                "adam_epsilon",
                "scheduler",
                "warmup_updates",
                "max_grad_norm",
            )
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=("A", "B", "C"), required=True)
    parser.add_argument("--parent-checkpoint")
    parser.add_argument("--resume")
    parser.add_argument("--threshold-policy")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GeoPlan-MLLM training requires CUDA")
    if args.parent_checkpoint and args.resume:
        raise ValueError("--parent-checkpoint and --resume are mutually exclusive")
    if args.stage in {"B", "C"} and not (args.parent_checkpoint or args.resume):
        raise ValueError(f"Stage {args.stage} requires a grounded parent/resume")
    if args.stage == "A" and args.parent_checkpoint:
        raise ValueError("Stage A starts from the official backbone, not an executor parent")

    config = load_config(args.config)
    if str(config["training"].get("stage", "")).upper() != args.stage:
        raise ValueError("CLI stage and registered config stage differ")
    if bool(config["experiment"].get("test_accessed", True)):
        raise ValueError("Registered config must state test_accessed=false")
    seed_everything(
        int(config["experiment"]["seed"]),
        bool(config["experiment"].get("deterministic", False)),
    )
    model = build_model(config, load_4bit=args.load_4bit)
    parent_payload = None
    resume_payload = None
    if args.parent_checkpoint:
        expected = "A" if args.stage == "B" else "B"
        parent_payload = load_grounded_checkpoint(
            args.parent_checkpoint,
            model,
            expected_stage=expected,
            strict=True,
            allow_v3_parent=True,
        )
        parent_config = parent_payload.get("config")
        if not isinstance(parent_config, dict) or _cross_stage_contract(
            parent_config
        ) != _cross_stage_contract(config):
            raise RuntimeError("Parent checkpoint cross-stage contract differs")
    elif args.resume:
        resume_payload = load_grounded_checkpoint(
            args.resume,
            model,
            expected_stage=args.stage,
            strict=True,
        )
        if resume_payload.get("config") != semantic_config_payload(config):
            raise RuntimeError("Resume checkpoint config differs from current config")
    model.configure_trainable_stage(args.stage)
    summary = trainable_parameter_summary(model)
    if summary["trainable"] < 1:
        raise RuntimeError("No trainable parameters after stage scoping")
    print(
        f"[GeoPlan] stage={args.stage} lineage={model.lineage_kind} "
        f"trainable={summary['trainable']:,} total={summary['total']:,}"
    )
    stage_config = config[f"stage_{args.stage.lower()}"]
    maximum = int(
        stage_config["max_samples"]
        if args.max_samples is None
        else args.max_samples
    )
    if maximum < 1:
        raise ValueError("--max-samples must be positive")
    output_dir = Path(
        args.output_dir or config["experiment"]["output_dir"]
    ).resolve()
    threshold_policy = None
    if args.stage == "C":
        policy_path = args.threshold_policy or stage_config.get("threshold_policy")
        if not policy_path:
            raise ValueError("Stage C requires --threshold-policy")
        threshold_policy = load_threshold_policy(policy_path)
        if resume_payload is not None:
            if resume_payload.get("threshold_policy") != threshold_policy_payload(
                threshold_policy
            ):
                raise RuntimeError(
                    "Stage C resume threshold policy differs from its lineage"
                )
    train_loader = build_loader(
        config,
        model,
        config["data"]["train_split"],
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
    )
    trainer = GroundedStageTrainer(
        model=model,
        loader=train_loader,
        config=config,
        stage=args.stage,
        output_dir=output_dir,
        max_samples=maximum,
        threshold_policy=threshold_policy,
        parent_checkpoint=args.parent_checkpoint,
        resume_checkpoint=args.resume,
        resume_payload=resume_payload,
    )
    checkpoint = trainer.run()
    print(f"[GeoPlan] completed checkpoint={checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
