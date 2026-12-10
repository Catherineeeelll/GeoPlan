"""Strict YAML configuration loading with path resolution."""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _load_yaml_with_base(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    active = set() if seen is None else set(seen)
    if resolved in active:
        raise ValueError(f"Cyclic config inheritance involving: {resolved}")
    active.add(resolved)
    with resolved.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration must be a mapping: {resolved}")
    base_name = loaded.pop("extends", None)
    if base_name is None:
        return loaded
    base_path = Path(str(base_name))
    if not base_path.is_absolute():
        base_path = resolved.parent / base_path
    base = _load_yaml_with_base(base_path, active)
    return _deep_merge(base, loaded)


def _resolve_relative_path(value: str, key: str, project_root: Path) -> Path:
    del key
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return project_root / path


def _resolve_paths(config: dict[str, Any], project_root: Path) -> None:
    path_keys = {
        "output_dir",
        "data_root",
        "annotation",
        "image_root",
        "backend_path",
        "backend_base_path",
        "biomedbert_path",
        "source_root",
        "chexbert_checkpoint",
        "bert_path",
    }
    for section in config.values():
        if not isinstance(section, dict):
            continue
        for key, value in list(section.items()):
            if key not in path_keys or not isinstance(value, str):
                continue
            section[key] = str(_resolve_relative_path(value, key, project_root))
    annotations = config.get("data", {}).get("annotations")
    if isinstance(annotations, dict):
        for split, value in list(annotations.items()):
            if isinstance(value, str):
                annotations[split] = str(
                    _resolve_relative_path(value, "annotation", project_root)
                )


def _validate_registered_config(config: dict[str, Any]) -> None:
    """Reject silent optimization drift in the released configuration."""

    training = config.get("training")
    if not isinstance(training, dict):
        raise ValueError("Configuration requires a training mapping")
    if str(training.get("optimizer", "")).lower() != "adamw":
        raise ValueError("The registered optimizer is AdamW")
    if str(training.get("scheduler", "")).lower() != "cosine":
        raise ValueError("The registered scheduler is cosine")
    if int(training.get("warmup_updates", -1)) < 0:
        raise ValueError("training.warmup_updates must be nonnegative")
    for key in ("batch_size", "gradient_accumulation_steps"):
        if int(training.get(key, 0)) < 1:
            raise ValueError(f"training.{key} must be positive")

    expected_weights = {
        "global_state_weight",
        "group_state_weight",
        "observation_state_weight",
        "consistency_weight",
        "hierarchy_weight",
        "parent_relation_weight",
        "visual_plan_weight",
    }
    weights = config.get("planner_loss")
    if not isinstance(weights, dict) or set(weights) != expected_weights:
        raise ValueError(
            "planner_loss must explicitly define the seven registered weights"
        )
    if any(float(value) < 0.0 for value in weights.values()):
        raise ValueError("planner_loss weights must be nonnegative")

    model = config.get("model")
    if not isinstance(model, dict):
        raise ValueError("Configuration requires a model mapping")
    for key in ("radial_margin", "parent_margin", "executor_max_composed_norm"):
        if float(model.get(key, 0.0)) <= 0.0:
            raise ValueError(f"model.{key} must be positive")

    protocol = config.get("protocol", {})
    usable_train = int(protocol.get("expected_usable_samples", {}).get("train", 0))
    formal_schedule = bool(training.get("formal_schedule", True))
    if bool(protocol.get("locked", False)) and usable_train < 1:
        raise ValueError("Locked protocol requires expected usable train samples")
    for stage_name in ("stage_a", "stage_b", "stage_c"):
        stage = config.get(stage_name)
        if not isinstance(stage, dict):
            raise ValueError(f"Configuration requires {stage_name}")
        if float(stage.get("learning_rate", 0.0)) <= 0.0:
            raise ValueError(f"{stage_name}.learning_rate must be positive")
        passes = int(stage.get("passes", 0))
        if passes < 1:
            raise ValueError(f"{stage_name}.passes must be positive")
        if formal_schedule and bool(protocol.get("locked", False)) and int(stage.get("max_samples", 0)) != (
            usable_train * passes
        ):
            raise ValueError(
                f"{stage_name}.max_samples must equal usable_train * passes"
            )


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    loaded = _load_yaml_with_base(path)
    config = deepcopy(loaded)
    project_root = path.parent.parent
    config["project_root"] = str(project_root)
    _resolve_paths(config, project_root)
    environment_overrides = {
        "GEOPLAN_DATA_ROOT": "data_root",
        "GEOPLAN_ANN_PATH": "annotation",
        "GEOPLAN_IMAGE_ROOT": "image_root",
    }
    for environment_name, key in environment_overrides.items():
        if os.environ.get(environment_name):
            config["data"][key] = str(Path(os.environ[environment_name]).expanduser().resolve())
            if key == "annotation":
                config["data"].pop("annotations", None)
    if os.environ.get("GEOPLAN_DATA_ROOT"):
        data_root = Path(config["data"]["data_root"])
        if (
            not os.environ.get("GEOPLAN_ANN_PATH")
            and "annotations" not in config["data"]
        ):
            config["data"]["annotation"] = str(
                (data_root / "mimic_cxr" / "mimic_annotation_promptmrg.json").resolve()
            )
        if not os.environ.get("GEOPLAN_IMAGE_ROOT"):
            config["data"]["image_root"] = str((data_root / "mimic_cxr" / "images").resolve())
    model_overrides = {
        "GEOPLAN_LLAVA_RAD_PATH": "backend_path",
        "GEOPLAN_VICUNA_PATH": "backend_base_path",
        "GEOPLAN_LLAVA_SOURCE_ROOT": "source_root",
        "GEOPLAN_BIOMEDBERT_PATH": "biomedbert_path",
    }
    for environment_name, key in model_overrides.items():
        if os.environ.get(environment_name):
            config["model"][key] = str(
                Path(os.environ[environment_name]).expanduser().resolve()
            )
    evaluation_overrides = {
        "GEOPLAN_CHEXBERT_PATH": "chexbert_checkpoint",
        "GEOPLAN_BERT_PATH": "bert_path",
    }
    for environment_name, key in evaluation_overrides.items():
        if os.environ.get(environment_name):
            config["evaluation"][key] = str(
                Path(os.environ[environment_name]).expanduser().resolve()
            )
    _validate_registered_config(config)
    return config
