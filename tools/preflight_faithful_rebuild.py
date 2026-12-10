#!/usr/bin/env python
"""Fail-closed validation for the paper-faithful GeoPlan rebuild."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geoplan_mllm.config import load_config
from geoplan_mllm.integrity import verify_official_llava_rad
from geoplan_mllm.report_normalization import normalize_report


STAGE_CONFIGS = {
    "A": ROOT / "configs" / "stage_a_report_adaptation.yaml",
    "B": ROOT / "configs" / "stage_b_lorentz_planner.yaml",
    "C": ROOT / "configs" / "stage_c_condition_execution.yaml",
}


def annotation_split_audit(path: Path, normalization: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Annotation JSON must be a split mapping")
    audit: dict[str, Any] = {}
    study_sets: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        rows = payload.get(split)
        if not isinstance(rows, list):
            raise ValueError(f"Annotation JSON has no list split={split!r}")
        study_ids: list[str] = []
        missing_study_ids = 0
        empty_reports = 0
        image_count_mismatches = 0
        invalid_label_rows = 0
        split_field_mismatches = 0
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Annotation split={split!r} contains a non-object row")
            study_id = row.get("study_id")
            if study_id is None or not str(study_id).strip():
                missing_study_ids += 1
            else:
                study_ids.append(str(study_id))
            raw_images = row.get("image_path", row.get("image", row.get("images")))
            if isinstance(raw_images, str):
                image_paths = [raw_images] if raw_images.strip() else []
            elif isinstance(raw_images, list):
                image_paths = [str(value) for value in raw_images if str(value).strip()]
            else:
                image_paths = []
            if len(image_paths) != 1:
                image_count_mismatches += 1
            labels = row.get("labels")
            if not isinstance(labels, list) or len(labels) not in {14, 18}:
                invalid_label_rows += 1
            else:
                try:
                    valid_labels = all(int(value) in {0, 1, 2, 3} for value in labels[:14])
                except (TypeError, ValueError):
                    valid_labels = False
                if not valid_labels:
                    invalid_label_rows += 1
            if row.get("split") not in (None, split):
                split_field_mismatches += 1
            if not normalize_report(str(row.get("report", "")), normalization).strip():
                empty_reports += 1
        study_sets[split] = set(study_ids)
        audit[split] = {
            "rows": len(rows),
            "unique_study_ids": len(set(study_ids)),
            "duplicate_study_rows": len(study_ids) - len(set(study_ids)),
            "missing_study_ids": missing_study_ids,
            "empty_reports_after_normalization": empty_reports,
            "rows_without_exactly_one_image": image_count_mismatches,
            "invalid_label_rows": invalid_label_rows,
            "split_field_mismatches": split_field_mismatches,
        }
    overlap = (
        (study_sets["train"] & study_sets["val"])
        | (study_sets["train"] & study_sets["test"])
        | (study_sets["val"] & study_sets["test"])
    )
    audit["cross_split_study_overlap_count"] = len(overlap)
    return audit


def validate(check_assets: bool) -> dict[str, Any]:
    configs = {stage: load_config(path) for stage, path in STAGE_CONFIGS.items()}
    failures: list[str] = []
    for stage, config in configs.items():
        if str(config.get("training", {}).get("stage", "")).upper() != stage:
            failures.append(f"Stage {stage} config declares a different stage")
        if int(config.get("experiment", {}).get("seed", -1)) != 42:
            failures.append(f"Stage {stage} must use registered seed 42")
        if bool(config.get("experiment", {}).get("test_accessed", True)):
            failures.append(f"Stage {stage} must declare test_accessed=false")
        if config.get("training", {}).get("sampling") != "natural":
            failures.append(f"Stage {stage} must retain natural sampling")
        for key in (
            "batch_size",
            "gradient_accumulation_steps",
            "checkpoint_interval_samples",
        ):
            if int(config.get("training", {}).get(key, 0)) < 1:
                failures.append(f"Stage {stage} training.{key} must be positive")
        if float(config.get("training", {}).get("max_grad_norm", 0.0)) <= 0.0:
            failures.append(f"Stage {stage} training.max_grad_norm must be positive")
        if not bool(config.get("protocol", {}).get("locked", False)):
            failures.append(f"Stage {stage} must retain the locked protocol")
        expected_passes = {"A": 3, "B": 8, "C": 3}[stage]
        stage_config = config.get(f"stage_{stage.lower()}", {})
        if int(stage_config.get("passes", -1)) != expected_passes:
            failures.append(
                f"Stage {stage} must register {expected_passes} complete passes"
            )
        usable_train = int(
            config.get("protocol", {})
            .get("expected_usable_samples", {})
            .get("train", -1)
        )
        if int(stage_config.get("max_samples", -1)) != (
            usable_train * expected_passes
        ):
            failures.append(
                f"Stage {stage} max_samples must equal usable train samples "
                f"times {expected_passes} passes"
            )

    stage_c = configs["C"]["stage_c"]
    if configs["A"]["stage_a"].get("language_objective") != (
        "full_report_language_modeling_v1"
    ):
        failures.append("Stage A must use full-report language modeling")
    if stage_c.get("language_objective") != (
        "full_report_predicted_authorization_v1"
    ):
        failures.append("Stage C must use full-report language modeling")
    if stage_c.get("credit_mode") != "all_predicted_authorization_v1":
        failures.append("Stage C must use predicted, not reference/oracle, authorization")
    if float(stage_c.get("parent_preservation_weight", -1.0)) != 0.0:
        failures.append("Unreported Stage-C parent KL must remain disabled")
    if bool(configs["C"]["data"].get("include_clinical_context", True)):
        failures.append("Formal inference must remain image-only")

    expected_rows = configs["A"]["protocol"].get(
        "expected_annotation_rows", {}
    )
    expected_usable = configs["A"]["protocol"].get(
        "expected_usable_samples", {}
    )
    required_splits = {"train", "val", "test"}
    for name, values in (
        ("expected_annotation_rows", expected_rows),
        ("expected_usable_samples", expected_usable),
    ):
        if not isinstance(values, dict) or set(values) != required_splits:
            failures.append(
                f"protocol.{name} must define train/val/test; the code and "
                "paper_locked_base.yaml are from different release versions"
            )
            continue
        try:
            if any(int(values[split]) <= 0 for split in required_splits):
                raise ValueError
        except (TypeError, ValueError):
            failures.append(f"protocol.{name} values must be positive integers")
    observed = None
    annotation_audit = None
    if check_assets:
        data = configs["A"]["data"]
        annotation = Path(data["annotation"])
        image_root = Path(data["image_root"])
        manifest_path = Path(
            configs["A"]["protocol"]["manifests"]["val"]
        )
        if not manifest_path.is_absolute():
            manifest_path = Path(configs["A"]["project_root"]) / manifest_path
        required_paths = {
            "annotation": annotation,
            "image_root": image_root,
            "llava_rad_source": Path(configs["A"]["model"]["source_root"]),
            "llava_rad": Path(configs["A"]["model"]["backend_path"]),
            "vicuna": Path(configs["A"]["model"]["backend_base_path"]),
            "biomedbert": Path(configs["A"]["model"]["biomedbert_path"]),
            "chexbert": Path(configs["A"]["evaluation"]["chexbert_checkpoint"]),
            "bert": Path(configs["A"]["evaluation"]["bert_path"]),
            "locked_val_manifest": manifest_path,
        }
        for role, path in required_paths.items():
            if not path.exists():
                failures.append(f"Missing runtime asset {role}: {path}")
        llava_source = required_paths["llava_rad_source"]
        if llava_source.is_dir():
            third_party_audit = verify_official_llava_rad(llava_source)
            if not third_party_audit["untouched"]:
                failures.append(
                    "LLaVA-Rad source differs from the registered upstream snapshot: "
                    f"{third_party_audit['failures']}"
                )
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if str(manifest.get("split", "")).lower() != "val":
                    raise ValueError("manifest split must be val")
                if manifest.get("sample_unit") != configs["A"]["protocol"].get(
                    "sample_unit"
                ):
                    raise ValueError("manifest sample_unit differs from protocol")
                indices = manifest.get("indices")
                if not isinstance(indices, list):
                    raise ValueError("manifest has no indices list")
                expected_val_value = expected_usable.get("val")
                if expected_val_value is None:
                    raise ValueError(
                        "protocol.expected_usable_samples.val is missing; "
                        "upload the matching configs/paper_locked_base.yaml"
                    )
                expected_val = int(expected_val_value)
                if len(indices) != expected_val:
                    raise ValueError(
                        f"manifest has {len(indices)} indices; expected {expected_val}"
                    )
                normalized = [int(index) for index in indices]
                if len(normalized) != len(set(normalized)):
                    raise ValueError("manifest contains duplicate indices")
                if any(index < 0 or index >= expected_val for index in normalized):
                    raise ValueError("manifest index is outside the validation split")
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
                failures.append(f"Invalid locked validation manifest: {error}")
        if annotation.is_file():
            try:
                annotation_audit = annotation_split_audit(
                    annotation,
                    str(data.get("report_normalization", "whitespace_v1")),
                )
                observed = {
                    split: int(annotation_audit[split]["rows"])
                    for split in ("train", "val", "test")
                }
            except (OSError, ValueError, json.JSONDecodeError) as error:
                failures.append(f"Cannot audit annotation split counts: {error}")
            else:
                registered_rows = (
                    {key: int(value) for key, value in expected_rows.items()}
                    if set(expected_rows) == required_splits
                    else None
                )
                if registered_rows is not None and observed != registered_rows:
                    failures.append(
                        "Annotation row counts do not match the registered "
                        f"entry-level split: observed={observed}, "
                        f"expected={expected_rows}"
                    )
                for split in ("train", "val", "test"):
                    values = annotation_audit[split]
                    if values["missing_study_ids"]:
                        failures.append(
                            f"Annotation split={split} has "
                            f"{values['missing_study_ids']} rows without study_id"
                        )
                    usable = int(values["rows"]) - int(
                        values["empty_reports_after_normalization"]
                    )
                    registered_usable = expected_usable.get(split)
                    if (
                        registered_usable is not None
                        and usable != int(registered_usable)
                    ):
                        failures.append(
                            f"Annotation split={split} has {usable} usable samples; "
                            f"expected {int(expected_usable[split])} after dropping "
                            "empty normalized reports"
                        )
                    if values["rows_without_exactly_one_image"]:
                        failures.append(
                            f"Annotation split={split} has "
                            f"{values['rows_without_exactly_one_image']} rows without "
                            "exactly one current-study image"
                        )
                    if values["invalid_label_rows"]:
                        failures.append(
                            f"Annotation split={split} has "
                            f"{values['invalid_label_rows']} invalid label rows"
                        )
                    if values["split_field_mismatches"]:
                        failures.append(
                            f"Annotation split={split} has "
                            f"{values['split_field_mismatches']} contradictory split fields"
                        )
                if annotation_audit["cross_split_study_overlap_count"]:
                    failures.append(
                        "Study identifiers overlap across train/validation/test: "
                        f"count={annotation_audit['cross_split_study_overlap_count']}"
                    )

    return {
        "schema": "geoplan_faithful_preflight_v1",
        "passed": not failures,
        "test_accessed": False,
        "seed": 42,
        "stage_configs_consistent": True,
        "expected_annotation_rows": expected_rows,
        "expected_usable_samples": expected_usable,
        "observed_annotation_rows": observed,
        "annotation_audit": annotation_audit,
        "assets_checked": check_assets,
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-assets",
        action="store_true",
        help="Also require server datasets/models and verify split row counts.",
    )
    args = parser.parse_args()
    result = validate(args.check_assets)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
