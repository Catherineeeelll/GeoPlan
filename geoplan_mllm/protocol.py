"""Locked experiment/evaluation protocol and portable provenance contracts."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any


LOCKED_PROTOCOL_VERSION = "geoplan_locked_protocol_v1"
LOCKED_CONTRACT_SCHEMA = "geoplan_locked_evaluation_contract_v2"
METRIC_IMPLEMENTATION = "promptmrg_chexbert_nlg_golden_v1"
LOCKED_DECODING_KEYS = (
    "num_beams",
    "max_new_tokens",
    "min_new_tokens",
    "length_penalty",
    "repetition_penalty",
)

# These values identify deployment locations, not experiment semantics.  They
# are intentionally removed so the same experiment can move between machines.
RUNTIME_PATH_KEYS = frozenset(
    {
        "annotation",
        "annotations",
        "backend_base_path",
        "backend_path",
        "bert_path",
        "biomedbert_path",
        "chexbert_checkpoint",
        "data_root",
        "image_root",
        "output_dir",
        "source_root",
    }
)


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def semantic_config_payload(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the path-independent experiment contract used for compatibility.

    Absolute paths are resolved at runtime and legitimately differ across
    machines.  Hashing them made a checkpoint created with GEOPLAN_DATA_ROOT
    impossible to evaluate without repeating the exact environment variable.
    This projection retains every training/model/protocol value while removing
    location-only bindings. Artifact identities are recorded separately.
    """

    def project(value: Any, key: str | None = None) -> Any:
        if isinstance(value, Mapping):
            return {
                str(child_key): project(child_value, str(child_key))
                for child_key, child_value in sorted(
                    value.items(), key=lambda item: str(item[0])
                )
                if str(child_key) != "project_root"
                and str(child_key) not in RUNTIME_PATH_KEYS
            }
        if isinstance(value, (list, tuple)):
            return [project(item) for item in value]
        return value

    return project(dict(config))


def git_commit(project_root: str | Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(Path(project_root)), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable:not_a_git_repository"
    return result.stdout.strip() or "unavailable:empty_git_revision"


def source_revision_metadata(project_root: str | Path) -> dict[str, str]:
    """Record the Git revision when the release is run from a clone."""
    commit = git_commit(project_root)
    return {
        "git_commit": commit,
        "source_revision": commit,
    }


def validate_source_provenance(
    provenance: Mapping[str, Any], *, description: str = "Result"
) -> str:
    """Validate that a result carries a nonempty portable source revision."""
    revision = str(provenance.get("source_revision", ""))
    if not revision:
        raise ValueError(f"{description} lacks source revision metadata")
    if provenance.get("git_commit") not in (None, "", revision):
        raise ValueError(f"{description} source revision is inconsistent")
    return revision


def _manifest_path(config: Mapping[str, Any], split: str) -> Path:
    protocol = config.get("protocol", {})
    if not isinstance(protocol, Mapping):
        raise ValueError("Locked evaluation requires a protocol mapping")
    manifests = protocol.get("manifests", {})
    if not isinstance(manifests, Mapping) or split not in manifests:
        raise ValueError(f"Locked evaluation has no manifest for split={split!r}")
    path = Path(str(manifests[split]))
    if not path.is_absolute():
        path = Path(str(config["project_root"])) / path
    if not path.is_file():
        raise FileNotFoundError(f"Locked manifest is missing: {path}")
    return path.resolve()


def _resolved_path(config: Mapping[str, Any], value: Any) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = Path(str(config["project_root"])) / path
    return path.resolve()


def _split_name(config: Mapping[str, Any], split: str) -> str:
    data = config.get("data", {})
    if not isinstance(data, Mapping):
        raise ValueError("Locked evaluation requires a data mapping")
    key = "validation_split" if split == "val" else "test_split"
    return str(data.get(key, split))


def _annotation_path(config: Mapping[str, Any], split: str) -> Path:
    data = config.get("data", {})
    if not isinstance(data, Mapping):
        raise ValueError("Locked evaluation requires a data mapping")
    annotations = data.get("annotations")
    split_name = _split_name(config, split)
    if isinstance(annotations, Mapping):
        value = annotations.get(split_name, annotations.get(split))
        if value in (None, ""):
            raise ValueError(
                f"Locked evaluation has no annotation source for split={split!r}"
            )
    else:
        value = data.get("annotation")
    if value in (None, ""):
        raise ValueError("Locked evaluation requires data.annotation")
    path = _resolved_path(config, value)
    if not path.is_file():
        raise FileNotFoundError(f"Locked annotation source is missing: {path}")
    return path


def _directory_tree_identity(path: Path) -> dict[str, Any]:
    if not path.is_dir():
        return {"path": str(path), "exists": False, "kind": "directory"}
    return {
        "name": path.name,
        "exists": True,
        "kind": "directory",
        "files": sum(1 for item in path.rglob("*") if item.is_file()),
    }


def _asset_identity(config: Mapping[str, Any], value: Any) -> dict[str, Any]:
    if value in (None, ""):
        return {"configured": False}
    path = _resolved_path(config, value)
    if path.is_file():
        return {
            "configured": True,
            "name": path.name,
            "exists": True,
            "kind": "file",
        }
    if not path.exists():
        return {
            "configured": True,
            "name": path.name,
            "exists": False,
            "kind": "missing",
        }
    identity = _directory_tree_identity(path)
    identity["configured"] = True
    return identity


def _image_source_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    data = config.get("data", {})
    if not isinstance(data, Mapping) or data.get("image_root") in (None, ""):
        raise ValueError("Locked evaluation requires data.image_root")
    root = _resolved_path(config, data["image_root"])
    if not root.is_dir():
        return {"path": str(root), "exists": False, "kind": "directory"}
    return {
        "name": root.name,
        "exists": True,
        "kind": "directory",
        "top_level_entries": sum(1 for _ in root.iterdir()),
    }


def locked_decoding_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    evaluation = config.get("evaluation", {})
    if not isinstance(evaluation, Mapping):
        raise ValueError("Locked evaluation requires an evaluation mapping")
    missing = [key for key in LOCKED_DECODING_KEYS if key not in evaluation]
    if missing:
        raise ValueError(f"Locked evaluation decoding is incomplete: missing={missing}")
    return {
        "do_sample": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "num_beams": int(evaluation["num_beams"]),
        "max_new_tokens": int(evaluation["max_new_tokens"]),
        "min_new_tokens": int(evaluation["min_new_tokens"]),
        "length_penalty": float(evaluation["length_penalty"]),
        "repetition_penalty": float(evaluation["repetition_penalty"]),
    }


def validate_locked_decoding(
    config: Mapping[str, Any], generation: Mapping[str, Any]
) -> dict[str, Any]:
    expected = locked_decoding_contract(config)
    actual = {
        "do_sample": bool(generation.get("do_sample", False)),
        "temperature": float(generation.get("temperature", 0.0)),
        "top_p": float(generation.get("top_p", 1.0)),
        **{
            key: (
                int(generation[key])
                if key in {"num_beams", "max_new_tokens", "min_new_tokens"}
                else float(generation[key])
            )
            for key in LOCKED_DECODING_KEYS
        },
    }
    drift = [key for key in expected if actual.get(key) != expected[key]]
    if drift:
        details = ", ".join(
            f"{key}: expected={expected[key]!r} actual={actual.get(key)!r}"
            for key in drift
        )
        raise ValueError(f"Locked generation forbids decoding drift: {details}")
    return expected


def _annotation_rows_from_path(
    path: Path, split_name: str
) -> list[Mapping[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get(split_name) if isinstance(payload, Mapping) else payload
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise ValueError(
            f"Locked annotation split {split_name!r} must be a list: {path}"
        )
    return rows


def _first_value(sample: Mapping[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = sample.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def _first_image_locator(sample: Mapping[str, Any]) -> str | None:
    value = sample.get("image_path", sample.get("image", sample.get("images")))
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return None if value in (None, "") else str(value).replace("\\", "/")


def _stable_image_token(value: Any) -> str | None:
    if value in (None, ""):
        return None
    normalized = str(value).replace("\\", "/")
    if "!" in normalized:
        normalized = normalized.rsplit("!", 1)[-1]
    name = normalized.rstrip("/").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0] if "." in name else name


def manifest_sample_identities(
    config: Mapping[str, Any], split: str, manifest: Mapping[str, Any]
) -> list[dict[str, Any]]:
    indices = manifest.get("indices")
    if not isinstance(indices, list):
        raise ValueError("Locked manifest must contain an indices list")
    annotation_path = _annotation_path(config, split)
    stat = annotation_path.stat()
    return [
        dict(identity)
        for identity in _manifest_sample_identities_cached(
            str(annotation_path),
            _split_name(config, split),
            tuple(int(index) for index in indices),
            int(stat.st_size),
            int(stat.st_mtime_ns),
        )
    ]


@lru_cache(maxsize=16)
def _manifest_sample_identities_cached(
    annotation_path: str,
    split_name: str,
    indices: tuple[int, ...],
    annotation_size: int,
    annotation_mtime_ns: int,
) -> tuple[dict[str, Any], ...]:
    del annotation_size, annotation_mtime_ns
    rows = _annotation_rows_from_path(Path(annotation_path), split_name)
    identities = []
    for position, index in enumerate(indices):
        if index < 0 or index >= len(rows):
            raise ValueError(
                f"Locked manifest index out of range at position={position}: {index}"
            )
        sample = rows[index]
        image_locator = _first_image_locator(sample)
        identities.append(
            {
                "manifest_position": position,
                "manifest_index": index,
                "study_id": _first_value(
                    sample, ("study_id", "report_id", "id", "dicom_id")
                ),
                "report_id": _first_value(sample, ("report_id",)),
                "image_id": _first_value(sample, ("image_id", "dicom_id", "id"))
                or _stable_image_token(image_locator),
                "image_locator": image_locator,
            }
        )
    return tuple(identities)


def validate_manifest_record_identities(
    config: Mapping[str, Any],
    *,
    split: str,
    records: Sequence[Mapping[str, Any]],
) -> None:
    manifest_path = _manifest_path(config, split)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest_sample_identities(config, split, manifest)
    if len(records) != len(expected):
        raise ValueError(
            "Prediction record count disagrees with locked manifest: "
            f"manifest={len(expected)} actual={len(records)}"
        )
    failures = []
    for position, (record, identity) in enumerate(zip(records, expected)):
        actual_index = record.get("manifest_index")
        if actual_index is None or int(actual_index) != identity["manifest_index"]:
            failures.append(
                f"position={position} manifest_index expected="
                f"{identity['manifest_index']!r} actual={actual_index!r}"
            )
            continue
        expected_study = identity.get("study_id")
        actual_study = record.get("study_id")
        if expected_study is not None and str(actual_study) != str(expected_study):
            failures.append(
                f"position={position} study_id expected={expected_study!r} "
                f"actual={actual_study!r}"
            )
        expected_report = identity.get("report_id")
        if expected_report is not None and str(record.get("report_id")) != str(
            expected_report
        ):
            failures.append(
                f"position={position} report_id expected={expected_report!r} "
                f"actual={record.get('report_id')!r}"
            )
        expected_image = _stable_image_token(identity.get("image_id"))
        actual_image = _stable_image_token(record.get("image_id"))
        if expected_image is not None and actual_image != expected_image:
            failures.append(
                f"position={position} image_id expected={expected_image!r} "
                f"actual={actual_image!r}"
            )
        if len(failures) >= 8:
            break
    if failures:
        raise ValueError(
            "Prediction sample identity disagrees with locked manifest: "
            + "; ".join(failures)
        )


def locked_evaluation_contract(
    config: Mapping[str, Any], split: str
) -> dict[str, Any]:
    protocol = config.get("protocol", {})
    evaluation = config.get("evaluation", {})
    data = config.get("data", {})
    if not isinstance(protocol, Mapping) or not bool(protocol.get("locked", False)):
        raise ValueError("Configuration is not a locked protocol")
    manifest_path = _manifest_path(config, split)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("indices"), list):
        raise ValueError(f"Invalid locked manifest: {manifest_path}")
    annotation_path = _annotation_path(config, split)
    sample_identities = manifest_sample_identities(config, split, manifest)
    payload = {
        "contract_schema": LOCKED_CONTRACT_SCHEMA,
        "version": str(protocol.get("version", LOCKED_PROTOCOL_VERSION)),
        "protocol_id": str(evaluation.get("protocol_id", "")),
        "nlg_protocol": str(evaluation.get("nlg_protocol", "")),
        "report_normalization": str(data.get("report_normalization", "")),
        "label_mapping": str(data.get("label_mapping", "")),
        "metric_implementation": str(
            protocol.get("metric_implementation", METRIC_IMPLEMENTATION)
        ),
        "sample_unit": str(protocol.get("sample_unit", "")),
        "split": str(split),
        "manifest_name": manifest_path.name,
        "manifest_selected_samples": len(manifest["indices"]),
        "annotation_source": {
            "name": annotation_path.name,
            "selected_sample_identities": len(sample_identities),
        },
        "image_source": _image_source_identity(config),
        "evaluator_assets": {
            "chexbert": _asset_identity(
                config, evaluation.get("chexbert_checkpoint")
            ),
            "bert": _asset_identity(config, evaluation.get("bert_path")),
        },
        "decoding": locked_decoding_contract(config),
    }
    return payload


def run_provenance(
    config: Mapping[str, Any],
    *,
    split: str,
    checkpoint: str | Path | None,
    result_role: str,
    inference_only_variant: bool,
    analysis_only: bool,
    training_lineage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    project_root = Path(str(config["project_root"]))
    contract = locked_evaluation_contract(config, split)
    source_revision = source_revision_metadata(project_root)
    return {
        "config": semantic_config_payload(config),
        "evaluation_contract": contract,
        "checkpoint_source": (
            {"name": Path(checkpoint).name}
            if checkpoint is not None
            else None
        ),
        **source_revision,
        "experiment_seed": config.get("experiment", {}).get("seed"),
        "selection_rule": config.get("evaluation", {}).get("selection_rule"),
        "baseline_contract": dict(config.get("baseline_contract", {})),
        "result_role": str(result_role),
        "inference_only_variant": bool(inference_only_variant),
        "analysis_only": bool(analysis_only),
        "training_lineage": dict(training_lineage or {}),
    }


def development_artifact_provenance(
    config: Mapping[str, Any],
    *,
    checkpoint: str | Path,
    checkpoint_payload: Mapping[str, Any],
    split: str,
    threshold_policy: str | Path | None = None,
) -> dict[str, Any]:
    """Bind a train/locked-val artifact without ever resolving test assets."""

    if str(split).lower() == "test":
        raise ValueError("Development provenance may not bind the test split")
    current_config = semantic_config_payload(config)
    if checkpoint_payload.get("config") != current_config:
        raise RuntimeError("Checkpoint/evaluation method config differs")
    manifest = None
    if str(split).lower() == "val":
        manifest_path = _manifest_path(config, "val")
        manifest = {
            "name": manifest_path.name,
        }
    return {
        "schema": "geoplan_development_artifact_provenance_v1",
        "lineage_kind": checkpoint_payload.get("lineage_kind"),
        "split": str(split),
        "test_accessed": False,
        "config": current_config,
        **source_revision_metadata(config["project_root"]),
        "checkpoint": {
            "name": Path(checkpoint).name,
            "stage": checkpoint_payload.get("stage"),
            "samples_seen": checkpoint_payload.get("samples_seen"),
        },
        "manifest": manifest,
        "protocol_id": config.get("evaluation", {}).get("protocol_id"),
        "nlg_protocol": config.get("evaluation", {}).get("nlg_protocol"),
        "threshold_policy": (
            {
                "name": Path(threshold_policy).name,
            }
            if threshold_policy
            else None
        ),
    }


def final_test_artifact_provenance(
    config: Mapping[str, Any],
    *,
    checkpoint: str | Path,
    checkpoint_payload: Mapping[str, Any],
    threshold_policy: str | Path,
    candidate_lock: str | Path,
) -> dict[str, Any]:
    """Authorize one final test evaluation from a frozen validation candidate."""

    lock_path = Path(candidate_lock).resolve()
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(lock, Mapping):
        raise ValueError("Candidate lock must be a JSON object")
    if lock.get("schema") != "geoplan_locked_validation_candidate_v1":
        raise ValueError("Candidate lock has an unsupported schema")
    if lock.get("selected_on_split") != "val" or bool(lock.get("test_accessed", True)):
        raise ValueError("Candidate must have been selected without test access")
    if not bool(lock.get("all_metric_gate_pass", False)):
        raise ValueError("Candidate did not pass the registered final validation gate")
    if lock.get("lineage_kind") != "independent_grounded_planner":
        raise ValueError("Candidate lock has the wrong model lineage")

    def locked_path(key: str) -> Path:
        value = Path(str(lock.get(key, "")))
        if not value.is_absolute():
            value = lock_path.parent / value
        return value.resolve()

    for path_key in ("metrics_path", "gate_result_path"):
        artifact = locked_path(path_key)
        if not artifact.is_file():
            raise RuntimeError(f"Frozen candidate artifact is missing: {path_key}")
    path_expectations = {
        "checkpoint_path": Path(checkpoint).resolve(),
        "threshold_policy_path": Path(threshold_policy).resolve(),
    }
    mismatches = [
        key
        for key, expected in path_expectations.items()
        if locked_path(key) != expected
    ]
    if mismatches:
        raise RuntimeError("Frozen candidate paths differ: " + ", ".join(mismatches))
    current_config = semantic_config_payload(config)
    if checkpoint_payload.get("config") != current_config:
        raise RuntimeError("Checkpoint/test method config differs")

    manifest_path = _manifest_path(config, "test")
    return {
        "schema": "geoplan_final_test_artifact_provenance_v1",
        "lineage_kind": checkpoint_payload.get("lineage_kind"),
        "split": "test",
        "test_accessed": True,
        "selection_used_test": False,
        "config": current_config,
        **source_revision_metadata(config["project_root"]),
        "checkpoint": {
            "name": Path(checkpoint).name,
            "stage": checkpoint_payload.get("stage"),
            "samples_seen": checkpoint_payload.get("samples_seen"),
        },
        "threshold_policy": {
            "name": Path(threshold_policy).name,
        },
        "candidate_lock": {
            "name": lock_path.name,
        },
        "manifest": {
            "name": manifest_path.name,
        },
        "protocol_id": config.get("evaluation", {}).get("protocol_id"),
        "nlg_protocol": config.get("evaluation", {}).get("nlg_protocol"),
    }


def validate_locked_generation_metadata(
    config: Mapping[str, Any],
    *,
    split: str,
    metadata: Mapping[str, Any],
    prediction_path: str | Path,
    record_count: int,
    records: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    expected = locked_evaluation_contract(config, split)
    provenance = metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Locked evaluation requires generation provenance metadata")
    actual = provenance.get("evaluation_contract")
    if not isinstance(actual, Mapping):
        raise ValueError("Generation metadata has no evaluation contract")
    if dict(actual) != expected:
        raise ValueError("Evaluation protocol differs from the locked contract")
    if int(metadata.get("records", -1)) != int(record_count):
        raise ValueError(
            "Prediction record count disagrees with generation metadata: "
            f"metadata={metadata.get('records')} actual={record_count}"
        )
    if int(record_count) != int(expected["manifest_selected_samples"]):
        raise ValueError(
            "Prediction record count disagrees with locked manifest: "
            f"manifest={expected['manifest_selected_samples']} actual={record_count}"
        )
    if records is None:
        raise ValueError(
            "Locked evaluation requires prediction records for sample identity checks"
        )
    validate_manifest_record_identities(config, split=split, records=records)
    metadata_generation = metadata.get("generation")
    if not isinstance(metadata_generation, Mapping):
        raise ValueError("Locked generation metadata has no decoding values")
    validate_locked_decoding(config, metadata_generation)
    required = ("config", "source_revision", "result_role")
    missing = [key for key in required if not provenance.get(key)]
    if missing:
        raise ValueError(f"Generation provenance is incomplete: missing={missing}")
    del prediction_path
    return dict(provenance)


def assert_merge_compatible(
    existing: Mapping[str, Any], current_provenance: Mapping[str, Any]
) -> None:
    old = existing.get("provenance")
    if not isinstance(old, Mapping):
        raise ValueError("Refusing to merge metrics without existing provenance")
    keys = ("config", "source_revision")
    failures = [key for key in keys if old.get(key) != current_provenance.get(key)]
    old_contract = old.get("evaluation_contract", {})
    new_contract = current_provenance.get("evaluation_contract", {})
    if not isinstance(old_contract, Mapping) or not isinstance(new_contract, Mapping):
        failures.append("evaluation_contract")
    elif dict(old_contract) != dict(new_contract):
        failures.append("evaluation_contract")
    if failures:
        raise ValueError(
            "Refusing to merge metrics from incompatible protocol/source: "
            + ", ".join(failures)
        )


def validate_validation_selection_lock(
    config: Mapping[str, Any],
    *,
    lock_path: str | Path,
    checkpoint: str | Path,
) -> dict[str, Any]:
    """Authorize final-test generation only from a validation-selected checkpoint."""

    path = Path(lock_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Validation selection lock must be a JSON object")
    expected_val = locked_evaluation_contract(config, "val")
    failures = []
    if payload.get("selected_on_split") != "val":
        failures.append("selected_on_split")
    if payload.get("validation_contract") != expected_val:
        failures.append("validation_contract")
    if payload.get("selection_rule") != config.get("evaluation", {}).get(
        "selection_rule"
    ):
        failures.append("selection_rule")
    if payload.get("baseline_id") != config.get("baseline", {}).get("id"):
        failures.append("baseline_id")
    locked_checkpoint = payload.get("checkpoint_path")
    locked_checkpoint_path = Path(str(locked_checkpoint))
    if not locked_checkpoint_path.is_absolute():
        locked_checkpoint_path = path.parent / locked_checkpoint_path
    if not locked_checkpoint or locked_checkpoint_path.resolve() != Path(checkpoint).resolve():
        failures.append("checkpoint_path")
    if not bool(payload.get("all_metric_gate_pass", False)):
        failures.append("all_metric_gate_pass")
    if failures:
        raise ValueError(
            "Invalid validation selection lock for final test: " + ", ".join(failures)
        )
    return payload
