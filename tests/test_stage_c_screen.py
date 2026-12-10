from __future__ import annotations

import json
import os
import sys

import pytest

from tools.select_stage_c_screen import _checkpoint, main


@pytest.mark.parametrize("absolute", [False, True])
def test_checkpoint_path_uses_metrics_directory(tmp_path, monkeypatch, absolute):
    metrics_path = tmp_path / "metrics" / "val128.json"
    checkpoint = tmp_path / "full" / "checkpoint_final.pt"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    path = str(checkpoint) if absolute else os.path.relpath(checkpoint, metrics_path.parent)
    metrics = {
        "_path": str(metrics_path),
        "checkpoint": path,
        "provenance": {"checkpoint": {"path": str(tmp_path / "old.pt")}},
    }
    assert _checkpoint(metrics) == str(checkpoint.resolve())


def test_legacy_checkpoint_path_still_works(tmp_path):
    checkpoint = tmp_path / "legacy.pt"
    assert _checkpoint({
        "_path": str(tmp_path / "val128.json"),
        "provenance": {"checkpoint": {"path": str(checkpoint)}},
    }) == str(checkpoint)


def test_checkpoint_name_alone_is_rejected():
    with pytest.raises(ValueError, match="Metrics lack checkpoint provenance"):
        _checkpoint({
            "_path": "val128.json",
            "provenance": {"checkpoint": {"name": "checkpoint_final.pt"}},
        })


def test_screen_selects_correct_same_named_checkpoint(tmp_path, monkeypatch):
    baseline = {
        "test_accessed": False,
        "num_examples": 128,
        "ce_f1": 0.5,
        "BLEU_1": 0.5,
        "BLEU_4": 0.5,
        "METEOR": 0.5,
        "ROUGE_L": 0.5,
        "unique_report_ratio": 0.5,
        "top_template_ratio": 0.1,
        "early_eos_rate": 0.0,
        "mean_report_words": 60.0,
        "unsupported_positive_rate": 0.1,
        "report_nf_c": 0.0,
    }
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    output = tmp_path / "selection.json"
    argv = ["select_stage_c_screen", "--baseline", str(baseline_path), "--output", str(output)]
    for directory, samples_seen in [("full", 256), ("pilot", 128)]:
        checkpoint = tmp_path / directory / "checkpoint_final.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"test checkpoint; never loaded")
        metrics_path = tmp_path / f"{directory}_val128.json"
        metrics = {
            **baseline,
            "checkpoint": os.path.relpath(checkpoint, metrics_path.parent),
            "provenance": {"checkpoint": {
                "name": checkpoint.name, "stage": "C", "samples_seen": samples_seen,
            }},
        }
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        argv.extend(["--candidate", str(metrics_path)])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 0
    selected = json.loads(output.read_text(encoding="utf-8"))
    assert selected["selected_checkpoint"] == str(tmp_path / "pilot" / "checkpoint_final.pt")
    assert selected["selection_tier"] == "strict"
    assert len({row["checkpoint"] for row in selected["rows"]}) == 2
