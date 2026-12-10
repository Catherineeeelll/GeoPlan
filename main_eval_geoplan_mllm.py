#!/usr/bin/env python
"""Report generation, planner export, and locked final-test evaluation."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from geoplan_mllm.config import load_config
from geoplan_mllm.evaluation.chexbert import compute_chexbert_metrics
from geoplan_mllm.evaluation.metrics import compute_nlg_metrics, compute_plan_metrics
from geoplan_mllm.grounded_calibration import load_threshold_policy, planner_audit
from geoplan_mllm.grounded_checkpoint import (
    load_grounded_checkpoint,
    threshold_policy_payload,
)
from geoplan_mllm.grounded_core import formal_execution_payload
from geoplan_mllm.geometry_diagnostics import (
    finalize_geometry_sums,
    hierarchy_geometry_sums,
    planner_anchor_geometry_sums,
)
from geoplan_mllm.plan_schema import PATHOLOGY_INDICES
from geoplan_mllm.runtime import (
    build_loader,
    build_model,
    build_dataset,
    locked_evaluation_indices,
    move_batch,
    seed_everything,
)
from geoplan_mllm.protocol import (
    development_artifact_provenance,
    final_test_artifact_provenance,
    validate_manifest_record_identities,
)


def _diversity(reports: list[str]) -> dict[str, float]:
    normalized = [" ".join(report.lower().split()) for report in reports]
    counts = Counter(normalized)
    words = [len(report.split()) for report in normalized]
    return {
        "unique_report_ratio": len(counts) / max(len(normalized), 1),
        "top_template_ratio": max(counts.values(), default=0) / max(len(normalized), 1),
        "mean_report_words": float(np.mean(words)) if words else 0.0,
        "early_eos_rate": sum(length < 12 for length in words) / max(len(words), 1),
    }


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--mode",
        choices=("stage-a-parent", "stage-b-planner", "stage-c-candidate"),
        required=True,
    )
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--threshold-policy")
    parser.add_argument(
        "--candidate-lock",
        help="Required for the one-shot final test path.",
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument(
        "--calibration-subset-size",
        type=int,
        help="Fixed seeded natural-train subset; Stage-B train export only.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--save-attention-maps",
        action="store_true",
        help="Save head-averaged weak grounding maps for audit, never as labels.",
    )
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError("--max-samples must be positive")
    final_test = args.split == "test"
    if final_test:
        if args.mode != "stage-c-candidate":
            raise ValueError("Final test is available only for the frozen Stage C candidate")
        if not args.threshold_policy or not args.candidate_lock:
            raise ValueError("Final test requires --threshold-policy and --candidate-lock")
        if args.max_samples is not None or args.calibration_subset_size is not None:
            raise ValueError("Final test forbids partial evaluation and calibration subsets")
        if args.save_attention_maps:
            raise ValueError("Final test forbids analysis-only attention export")
    elif args.candidate_lock:
        raise ValueError("--candidate-lock is valid only with --split test")
    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation requires CUDA")
    config = load_config(args.config)
    seed_everything(
        int(config["experiment"]["seed"]),
        bool(config["experiment"].get("deterministic", False)),
    )
    model = build_model(config, load_4bit=args.load_4bit)
    expected = {
        "stage-a-parent": "A",
        "stage-b-planner": "B",
        "stage-c-candidate": "C",
    }[args.mode]
    checkpoint = load_grounded_checkpoint(
        args.checkpoint, model, expected_stage=expected, strict=True
    )
    model.eval()
    generation = args.mode != "stage-b-planner"
    split_name = {
        "train": config["data"]["train_split"],
        "val": config["data"]["validation_split"],
        "test": config["data"]["test_split"],
    }[args.split]
    if args.calibration_subset_size is not None:
        if args.split != "train" or args.mode != "stage-b-planner":
            raise ValueError(
                "--calibration-subset-size is only valid for Stage-B train export"
            )
        source_count = len(build_dataset(config, model, split_name))
        subset_size = int(args.calibration_subset_size)
        if subset_size < 1 or subset_size > source_count:
            raise ValueError("Invalid calibration subset size")
        rng = np.random.default_rng(int(config["experiment"]["seed"]) + 170)
        manifest_indices = rng.choice(
            source_count, size=subset_size, replace=False
        ).astype(int).tolist()
    else:
        manifest_indices = None if args.split == "train" else locked_evaluation_indices(
            config, args.split
        )
    loader = build_loader(
        config,
        model,
        split_name,
        batch_size=int(config["evaluation"]["batch_size"]),
        shuffle=False,
        generation=generation,
        indices=manifest_indices,
        allow_test=final_test,
    )
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    policy = (
        load_threshold_policy(args.threshold_policy)
        if args.threshold_policy
        else None
    )
    if args.mode == "stage-c-candidate":
        if policy is None:
            raise ValueError("Stage C evaluation requires --threshold-policy")
        if checkpoint.get("threshold_policy") != threshold_policy_payload(policy):
            raise RuntimeError(
                "Stage C evaluation threshold policy differs from checkpoint lineage"
            )
    provenance = (
        final_test_artifact_provenance(
            config,
            checkpoint=args.checkpoint,
            checkpoint_payload=checkpoint,
            threshold_policy=args.threshold_policy,
            candidate_lock=args.candidate_lock,
        )
        if final_test
        else development_artifact_provenance(
            config,
            checkpoint=args.checkpoint,
            checkpoint_payload=checkpoint,
            split=args.split,
            threshold_policy=args.threshold_policy,
        )
    )
    references: list[str] = []
    predictions: list[str] = []
    records = []
    planner_arrays: dict[str, list[np.ndarray]] = {
        "positive_probability": [],
        "visual_plan_agreement": [],
        "cross_level_support": [],
        "global_state_ids": [],
        "group_state_ids": [],
        "condition_state_ids": [],
        "state_probabilities": [],
        "targets": [],
        "clinical_labels": [],
        "no_finding_target": [],
        "no_finding_positive": [],
        "no_finding_hierarchy_consistency": [],
        "no_finding_conflict_probability": [],
        "no_finding_hierarchy_conflict": [],
        "active_mask": [],
        "attention_entropy": [],
        "condition_attention_mean": [],
        "group_attention_mean": [],
        "null_attention_uniform_max_abs": [],
        "real_vs_null_evidence_l2": [],
    }
    count = 0
    manifest_position = 0
    plan_positive_count = 0
    unsupported_positive_count = 0
    plan_no_finding_authorization_conflict_count = 0
    patient_geometry_sums = {
        "radial_pass": 0.0,
        "radial_total": 0.0,
        "parent_pass": 0.0,
        "parent_total": 0.0,
        "normalized_margin_sum": 0.0,
        "normalized_margin_total": 0.0,
    }
    for raw in loader:
        batch = move_batch(raw)
        if args.mode == "stage-b-planner":
            if args.save_attention_maps:
                _, patch_tokens = model._patches(batch["images"])
                core = model.grounded_core(patch_tokens)
                null_core = model.grounded_core(torch.zeros_like(patch_tokens))
                null_attention = null_core.plan["condition_attention"][:, :13]
                uniform = 1.0 / float(null_attention.size(-1))
                planner_arrays["null_attention_uniform_max_abs"].append(
                    (null_attention.float() - uniform)
                    .abs()
                    .flatten(1)
                    .max(dim=1)
                    .values.cpu()
                    .numpy()
                )
                planner_arrays["real_vs_null_evidence_l2"].append(
                    (
                        core.plan["condition_continuous_evidence"][:, :13].float()
                        - null_core.plan["condition_continuous_evidence"][:, :13].float()
                    )
                    .flatten(1)
                    .norm(dim=1)
                    .cpu()
                    .numpy()
                )
            else:
                core = model.predict_plan(batch["images"])
            planner_arrays["positive_probability"].append(
                core.plan["positive_probability"][:, :13].cpu().numpy()
            )
            geometry = hierarchy_geometry_sums(
                core.plan["global_plan_points"],
                core.plan["group_plan_points"],
                core.plan["condition_plan_points"],
                core.grounding.condition_to_group,
                curvature=float(model.grounded_core.planner.curvature),
                radial_margin=float(model.grounded_core.planner.radial_margin),
                parent_margin=float(model.grounded_core.planner.parent_margin),
            )
            for key, value in geometry.items():
                patient_geometry_sums[key] += value
            planner_arrays["visual_plan_agreement"].append(
                core.plan["visual_plan_agreement"][:, :13].cpu().numpy()
            )
            planner_arrays["cross_level_support"].append(
                core.plan["cross_level_support"][:, :13].cpu().numpy()
            )
            planner_arrays["global_state_ids"].append(
                core.plan["global_state_ids"].cpu().numpy()
            )
            planner_arrays["group_state_ids"].append(
                core.plan["group_state_ids"].cpu().numpy()
            )
            planner_arrays["condition_state_ids"].append(
                core.plan["condition_state_ids"].cpu().numpy()
            )
            planner_arrays["state_probabilities"].append(
                core.plan["state_probabilities"].cpu().numpy()
            )
            planner_arrays["targets"].append(
                (batch["clinical_labels"][:, :13] == 1).cpu().numpy()
            )
            planner_arrays["clinical_labels"].append(
                batch["clinical_labels"].cpu().numpy()
            )
            planner_arrays["no_finding_target"].append(
                (batch["clinical_labels"][:, 13] == 1).cpu().numpy()
            )
            planner_arrays["no_finding_positive"].append(
                (core.plan["positive_probability"][:, 13] >= 0.5)
                .cpu()
                .numpy()
            )
            planner_arrays["no_finding_hierarchy_consistency"].append(
                core.plan["no_finding_hierarchy_consistency"].cpu().numpy()
            )
            planner_arrays["no_finding_conflict_probability"].append(
                core.plan["no_finding_conflict_probability"].cpu().numpy()
            )
            planner_arrays["no_finding_hierarchy_conflict"].append(
                core.plan["no_finding_hierarchy_conflict"].cpu().numpy()
            )
            planner_arrays["attention_entropy"].append(
                core.plan["attention_entropy"][:, :13].cpu().numpy()
            )
            if args.save_attention_maps:
                planner_arrays["condition_attention_mean"].append(
                    core.plan["condition_attention"][:, :13]
                    .float()
                    .mean(dim=2)
                    .cpu()
                    .numpy()
                    .astype(np.float16)
                )
                planner_arrays["group_attention_mean"].append(
                    core.plan["group_attention"]
                    .float()
                    .mean(dim=2)
                    .cpu()
                    .numpy()
                    .astype(np.float16)
                )
            if policy is not None:
                planner_arrays["active_mask"].append(
                    formal_execution_payload(core, policy)[
                        "active_condition_mask"
                    ].cpu().numpy()
                )
            for study_id, report_id, image_id in zip(
                raw["study_ids"],
                raw["report_ids"],
                raw["image_ids"],
            ):
                records.append(
                    {
                        "study_id": study_id,
                        "report_id": report_id,
                        "image_id": image_id,
                        "manifest_index": (
                            manifest_indices[manifest_position]
                            if manifest_indices is not None
                            else None
                        ),
                    }
                )
                manifest_position += 1
        else:
            generation_config = config["evaluation"]
            if args.mode == "stage-a-parent":
                result = model.generate_language_parent(
                    images=batch["images"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    max_new_tokens=int(generation_config["max_new_tokens"]),
                    min_new_tokens=int(generation_config["min_new_tokens"]),
                    num_beams=int(generation_config["num_beams"]),
                    length_penalty=float(generation_config["length_penalty"]),
                    repetition_penalty=float(
                        generation_config["repetition_penalty"]
                    ),
                )
            else:
                if policy is None:
                    raise ValueError("Stage C evaluation requires --threshold-policy")
                result = model.generate(
                    images=batch["images"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    threshold_policy=policy,
                    max_new_tokens=int(generation_config["max_new_tokens"]),
                    min_new_tokens=int(generation_config["min_new_tokens"]),
                    num_beams=int(generation_config["num_beams"]),
                    length_penalty=float(generation_config["length_penalty"]),
                    repetition_penalty=float(
                        generation_config["repetition_penalty"]
                    ),
                )
                active = result["active_condition_mask"].cpu()
                targets = raw["clinical_labels"][:, :13] == 1
                plan_positive_count += int(active.sum())
                unsupported_positive_count += int((active & ~targets).sum())
                plan_no_finding_authorization_conflict_count += int(
                    result["plan_no_finding_authorization_conflict"].sum().cpu()
                )
            audit_plans = result.get("audit_plan", [None] * len(result["reports"]))
            for study_id, report_id, image_id, reference, prediction, audit_plan in zip(
                raw["study_ids"],
                raw["report_ids"],
                raw["image_ids"],
                raw["reports"],
                result["reports"],
                audit_plans,
            ):
                references.append(reference)
                predictions.append(prediction)
                records.append(
                    {
                        "study_id": study_id,
                        "report_id": report_id,
                        "image_id": image_id,
                        "manifest_index": (
                            manifest_indices[manifest_position]
                            if manifest_indices is not None
                            else None
                        ),
                        "reference": reference,
                        "prediction": prediction,
                        "formal_inference": True,
                        "reference_plan_used": False,
                        "audit_plan": audit_plan,
                    }
                )
                manifest_position += 1
        count += int(batch["images"].size(0))
        if args.max_samples and count >= args.max_samples:
            break
    if manifest_indices is not None and args.max_samples is None and args.split in {
        "val",
        "test",
    }:
        validate_manifest_record_identities(
            config,
            split=args.split,
            records=records,
        )
    if args.mode == "stage-b-planner":
        arrays = {
            key: np.concatenate(value, axis=0) if value else np.empty((0,))
            for key, value in planner_arrays.items()
        }
        np.savez_compressed(output_path.with_suffix(".npz"), **arrays)
        attention = arrays["condition_attention_mean"]
        if attention.size:
            condition_l1 = float(
                np.abs(attention[:, 1:].astype(np.float32) - attention[:, :-1]).mean()
            )
            patch_std = float(attention.astype(np.float32).std(axis=-1).mean())
        else:
            condition_l1 = float("nan")
            patch_std = float("nan")
        null_uniform_max = (
            float(arrays["null_attention_uniform_max_abs"].max())
            if arrays["null_attention_uniform_max_abs"].size
            else float("nan")
        )
        null_evidence_l2 = (
            float(arrays["real_vs_null_evidence_l2"].mean())
            if arrays["real_vs_null_evidence_l2"].size
            else float("nan")
        )
        payload = {
            "schema": "geoplan_stage_b_export_v1",
            "analysis_only": True,
            "formal_model_result": False,
            "test_accessed": False,
            "provenance": provenance,
            "checkpoint": os.path.relpath(
                Path(args.checkpoint).resolve(), output_path.parent
            ),
            "checkpoint_stage": checkpoint["stage"],
            "num_examples": int(arrays["targets"].shape[0]),
            "locked_manifest_indices": (
                manifest_indices[: int(arrays["targets"].shape[0])]
                if manifest_indices is not None
                else None
            ),
            "calibration_subset_indices": (
                manifest_indices
                if args.split == "train" and args.calibration_subset_size
                else None
            ),
            "patch_grounding": {
                "uses_public_patch_tokens": True,
                "shared_mean_pooled_vector": False,
                "attention_is_weak_evidence_not_localization_label": True,
                "attention_maps_saved": bool(attention.size),
                "condition_attention_adjacent_l1": condition_l1,
                "condition_attention_patch_std": patch_std,
                "null_attention_uniform_max_abs": null_uniform_max,
                "real_vs_null_evidence_l2": null_evidence_l2,
                "mean_normalized_attention_entropy": float(
                    arrays["attention_entropy"].mean()
                ),
                "attention_non_degenerate": bool(
                    attention.size and condition_l1 > 1e-5 and patch_std > 1e-6
                ),
                "null_response_verified": bool(
                    attention.size
                    and null_uniform_max < 1e-5
                    and null_evidence_l2 > 1e-5
                ),
            },
            "geometry_audit": {
                "anchor": finalize_geometry_sums(
                    planner_anchor_geometry_sums(model.grounded_core.planner)
                ),
                "patient": finalize_geometry_sums(patient_geometry_sums),
                "mapping_uses_normalized_parent_relation": True,
                "no_finding_excluded": True,
            },
            "plan_metrics": compute_plan_metrics(
                torch.from_numpy(arrays["global_state_ids"]),
                torch.from_numpy(arrays["group_state_ids"]),
                torch.from_numpy(arrays["condition_state_ids"]),
                torch.from_numpy(arrays["clinical_labels"].astype(np.int64)),
                torch.from_numpy(arrays["state_probabilities"]),
            ),
        }
        if arrays["active_mask"].size:
            payload["planner_audit"] = planner_audit(
                arrays["active_mask"], arrays["targets"]
            )
            hierarchy_conflict = arrays["no_finding_positive"].astype(bool) & arrays[
                "no_finding_hierarchy_conflict"
            ].astype(bool)
            # Match the planner's pathology-only audit; report NF-C retains
            # its separate paper-defined executable-observation scope.
            authorization_conflict = arrays["no_finding_positive"].astype(bool) & arrays[
                "active_mask"
            ].astype(bool)[:, PATHOLOGY_INDICES].any(axis=1)
            payload["planner_audit"].update(
                {
                    "no_finding_positive_count": int(
                        arrays["no_finding_positive"].sum()
                    ),
                    "plan_no_finding_hierarchy_conflict_count": int(
                        hierarchy_conflict.sum()
                    ),
                    "plan_no_finding_hierarchy_conflict_rate": float(
                        hierarchy_conflict.sum() / max(hierarchy_conflict.shape[0], 1)
                    ),
                    "plan_no_finding_authorization_conflict_count": int(
                        authorization_conflict.sum()
                    ),
                    "plan_no_finding_authorization_conflict_rate": float(
                        authorization_conflict.sum()
                        / max(authorization_conflict.shape[0], 1)
                    ),
                    "mean_no_finding_hierarchy_consistency": float(
                        arrays["no_finding_hierarchy_consistency"].mean()
                    ),
                    "mean_no_finding_conflict_probability": float(
                        arrays["no_finding_conflict_probability"].mean()
                    ),
                }
            )
    else:
        with output_path.with_suffix(".jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        payload = {
            "schema": "geoplan_report_metrics_v1",
            "formal_inference": True,
            "test_accessed": final_test,
            "selection_used_test": False,
            "provenance": provenance,
            "checkpoint": os.path.relpath(
                Path(args.checkpoint).resolve(), output_path.parent
            ),
            "mode": args.mode,
            "split": args.split,
            "num_examples": len(predictions),
            "locked_manifest_indices": (
                manifest_indices[: len(predictions)]
                if manifest_indices is not None
                else None
            ),
            **compute_nlg_metrics(
                references,
                predictions,
                protocol=config["evaluation"]["nlg_protocol"],
            ),
            **compute_chexbert_metrics(
                references,
                predictions,
                checkpoint_path=config["evaluation"]["chexbert_checkpoint"],
                bert_path=config["evaluation"]["bert_path"],
                device="cuda",
                batch_size=int(config["evaluation"]["chexbert_batch_size"]),
                states_output_path=output_path.with_suffix(".chexbert_states.npz"),
            ),
            **_diversity(predictions),
        }
        if args.mode == "stage-c-candidate":
            payload.update(
                {
                    "plan_positive_count": plan_positive_count,
                    "unsupported_positive_count": unsupported_positive_count,
                    "unsupported_positive_rate": (
                        unsupported_positive_count / max(plan_positive_count, 1)
                    ),
                    "plan_no_finding_authorization_conflict_count": (
                        plan_no_finding_authorization_conflict_count
                    ),
                    "plan_no_finding_authorization_conflict_rate": (
                        plan_no_finding_authorization_conflict_count
                        / max(len(predictions), 1)
                    ),
                }
            )
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
