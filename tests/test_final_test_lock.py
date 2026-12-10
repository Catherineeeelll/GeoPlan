from __future__ import annotations

import json
from pathlib import Path

import pytest

from geoplan_mllm.protocol import (
    final_test_artifact_provenance,
    semantic_config_payload,
)


def _fixture(tmp_path: Path) -> tuple[dict, Path, Path, Path, dict]:
    project_root = Path(__file__).resolve().parents[1]
    checkpoint = tmp_path / "candidate.pt"
    policy = tmp_path / "policy.json"
    manifest = tmp_path / "test_manifest.json"
    metrics = tmp_path / "validation_metrics.json"
    gate = tmp_path / "validation_gate.json"
    checkpoint.write_bytes(b"frozen checkpoint")
    policy.write_text("{}\n", encoding="utf-8")
    metrics.write_text('{"split": "val"}\n', encoding="utf-8")
    gate.write_text('{"gate": "C-final", "passed": true}\n', encoding="utf-8")
    manifest.write_text(
        json.dumps({"split": "test", "sample_unit": "study", "indices": [0]})
        + "\n",
        encoding="utf-8",
    )
    config = {
        "project_root": str(project_root),
        "experiment": {"seed": 42},
        "protocol": {"locked": True, "manifests": {"test": str(manifest)}},
        "evaluation": {"protocol_id": "test", "nlg_protocol": "test"},
    }
    checkpoint_payload = {
        "lineage_kind": "independent_grounded_planner",
        "stage": "C",
        "samples_seen": 1,
        "config": semantic_config_payload(config),
    }
    lock = tmp_path / "candidate_lock.json"
    lock.write_text(
        json.dumps(
            {
                "schema": "geoplan_locked_validation_candidate_v1",
                "lineage_kind": "independent_grounded_planner",
                "selected_on_split": "val",
                "test_accessed": False,
                "all_metric_gate_pass": True,
                "checkpoint_path": checkpoint.name,
                "threshold_policy_path": policy.name,
                "metrics_path": metrics.name,
                "gate_result_path": gate.name,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return config, checkpoint, policy, lock, checkpoint_payload


def test_final_test_accepts_validation_locked_candidate(tmp_path: Path) -> None:
    config, checkpoint, policy, lock, checkpoint_payload = _fixture(tmp_path)
    provenance = final_test_artifact_provenance(
        config,
        checkpoint=checkpoint,
        checkpoint_payload=checkpoint_payload,
        threshold_policy=policy,
        candidate_lock=lock,
    )
    assert provenance["split"] == "test"
    assert provenance["test_accessed"] is True
    assert provenance["selection_used_test"] is False


def test_final_test_rejects_different_policy_path(tmp_path: Path) -> None:
    config, checkpoint, policy, lock, checkpoint_payload = _fixture(tmp_path)
    other_policy = tmp_path / "other_policy.json"
    other_policy.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Frozen candidate paths differ"):
        final_test_artifact_provenance(
            config,
            checkpoint=checkpoint,
            checkpoint_payload=checkpoint_payload,
            threshold_policy=other_policy,
            candidate_lock=lock,
        )


def test_final_test_rejects_missing_validation_artifact(tmp_path: Path) -> None:
    config, checkpoint, policy, lock, checkpoint_payload = _fixture(tmp_path)
    lock_payload = json.loads(lock.read_text(encoding="utf-8"))
    (lock.parent / lock_payload["metrics_path"]).unlink()
    with pytest.raises(RuntimeError, match="artifact is missing"):
        final_test_artifact_provenance(
            config,
            checkpoint=checkpoint,
            checkpoint_payload=checkpoint_payload,
            threshold_policy=policy,
            candidate_lock=lock,
        )
