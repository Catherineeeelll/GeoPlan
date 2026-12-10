from __future__ import annotations

import csv
import json

import pytest

from tools.select_case_study_candidates import (
    AlignedCase,
    PlanRecord,
    PredictionRecord,
    STATE_NEGATIVE,
    STATE_POSITIVE,
    StudyRecord,
    align_prediction_pair,
    align_sources,
    evaluate_case_a,
    evaluate_case_b,
    extract_asserted_ground_truth_findings,
    no_finding_conflict,
    select_ground_truth_first_cases,
    stable_rank,
    write_outputs,
)


def states(*positive: int, no_finding: int = STATE_NEGATIVE) -> list[int]:
    result = [STATE_NEGATIVE] * 14
    for index in positive:
        result[index] = STATE_POSITIVE
    result[13] = no_finding
    return result


def study(study_id: str, index: int = 0) -> StudyRecord:
    return StudyRecord(
        row_index=index,
        source_indices=[index],
        split="test",
        study_id=study_id,
        subject_id=f"p{study_id}",
        dicom_ids=[f"d{study_id}"],
        image_paths=[f"/images/d{study_id}.jpg"],
        report_full=f"Ground truth {study_id}.",
        findings="",
        annotation_states=None,
    )


def prediction(
    study_id: str,
    report: str,
    clinical_states: list[int],
    *,
    index: int = 0,
) -> PredictionRecord:
    return PredictionRecord(
        source_index=index,
        source_path="/synthetic.jsonl",
        study_id=study_id,
        subject_id=f"p{study_id}",
        dicom_ids=[f"d{study_id}"],
        manifest_index=index,
        report=report,
        reference=f"Ground truth {study_id}.",
        split="test",
        raw={},
        states=clinical_states,
    )


def aligned_case(
    study_id: str,
    gt: list[int],
    backbone: list[int],
    geoplan: list[int],
    *,
    backbone_report: str,
    geoplan_report: str = "GeoPlan report.",
    plan: PlanRecord | None = None,
) -> AlignedCase:
    return AlignedCase(
        study=study(study_id),
        backbone=prediction(study_id, backbone_report, backbone),
        geoplan=prediction(study_id, geoplan_report, geoplan),
        plan=plan,
        gt_states=gt,
        backbone_states=backbone,
        geoplan_states=geoplan,
        gt_state_source="synthetic",
        backbone_state_source="synthetic",
        geoplan_state_source="synthetic",
    )


def test_key_alignment_uses_study_id_not_row_position() -> None:
    studies = [study("100", 10), study("200", 20)]
    backbone = [
        prediction("200", "Backbone 200.", states(), index=20),
        prediction("100", "Backbone 100.", states(), index=10),
    ]
    geoplan = [
        prediction("100", "GeoPlan 100.", states(), index=10),
        prediction("200", "GeoPlan 200.", states(), index=20),
    ]
    aligned, audit = align_sources(studies, backbone, geoplan, split="test")
    assert audit["join_key"] == "study_id"
    assert [row[0].study_id for row in aligned] == ["100", "200"]
    assert aligned[0][1].report == "Backbone 100."
    assert aligned[0][2].report == "GeoPlan 100."


def test_case_a_filtering_requires_clean_recovery() -> None:
    case = aligned_case(
        "100",
        states(4),
        states(no_finding=STATE_POSITIVE),
        states(4),
        backbone_report="No acute cardiopulmonary abnormality.",
    )
    candidate, failures = evaluate_case_a(case)
    assert not failures
    assert candidate is not None
    assert candidate["geoplan_recoveries"] == ["EDEMA"]
    assert candidate["unsupported_geoplan_findings"] == []
    assert candidate["requires_manual_review"] is True

    hallucinating = aligned_case(
        "101",
        states(4),
        states(no_finding=STATE_POSITIVE),
        states(4, 11),
        backbone_report="No acute disease.",
    )
    candidate, failures = evaluate_case_a(hallucinating)
    assert candidate is None
    assert "GeoPlan adds unsupported positive observations" in failures

    inactive_plan = PlanRecord(
        selected_observations=[],
        available_fields={"selected_observations", "selected_groups"},
    )
    plan_mismatch = aligned_case(
        "102",
        states(4),
        states(no_finding=STATE_POSITIVE),
        states(4),
        backbone_report="No acute disease.",
        plan=inactive_plan,
    )
    candidate, failures = evaluate_case_a(plan_mismatch)
    assert candidate is None
    assert "recovered observations are not all selected by the plan" in failures

    conflicting_text = aligned_case(
        "103",
        states(4),
        states(no_finding=STATE_POSITIVE),
        states(4),
        backbone_report="No acute disease.",
        geoplan_report="No active cardiopulmonary disease.",
    )
    candidate, failures = evaluate_case_a(conflicting_text)
    assert candidate is None
    assert "GeoPlan retains a conflicting No Finding state" in failures


def test_case_b_filtering_requires_multigroup_net_gain() -> None:
    plan = PlanRecord(
        selected_groups=["CARDIOMEDIASTINAL", "PULMONARY", "PLEURAL"],
        selected_observations=["LUNG_OPACITY", "PLEURAL_EFFUSION"],
        observation_states={
            "LUNG_OPACITY": "POSITIVE",
            "PLEURAL_EFFUSION": "POSITIVE",
            "NO_FINDING": "NEGATIVE",
        },
        available_fields={
            "selected_groups",
            "selected_observations",
            "observation_states",
        },
    )
    case = aligned_case(
        "200",
        states(1, 2, 9),
        states(1),
        states(1, 2, 9),
        backbone_report="Cardiomegaly.",
        plan=plan,
    )
    candidate, failures = evaluate_case_b(case)
    assert not failures
    assert candidate is not None
    assert candidate["gt_active_groups"] == [
        "CARDIOMEDIASTINAL",
        "PULMONARY",
        "PLEURAL",
    ]
    assert candidate["observations_recovered_by_geoplan_only"] == [
        "LUNG_OPACITY",
        "PLEURAL_EFFUSION",
    ]
    assert candidate["plan_target_alignment"] is True


def test_no_finding_conflict_is_state_based() -> None:
    assert no_finding_conflict(states(no_finding=STATE_POSITIVE), {4})
    assert not no_finding_conflict(states(no_finding=STATE_NEGATIVE), {4})
    assert not no_finding_conflict(states(no_finding=STATE_POSITIVE), set())


def test_stable_ranking_uses_study_id_for_score_ties() -> None:
    candidates = [
        {"selection_score": 10.0, "study_id": "20"},
        {"selection_score": 11.0, "study_id": "30"},
        {"selection_score": 10.0, "study_id": "10"},
    ]
    assert [row["study_id"] for row in stable_rank(candidates)] == [
        "30",
        "10",
        "20",
    ]


def test_output_serialization(tmp_path) -> None:
    case_a, _ = evaluate_case_a(
        aligned_case(
            "300",
            states(4),
            states(no_finding=STATE_POSITIVE),
            states(4),
            backbone_report="No acute cardiopulmonary process.",
        )
    )
    assert case_a is not None
    write_outputs(
        tmp_path,
        [case_a],
        [],
        {"schema": "test", "requires_manual_review": True},
        {"repository_schema": {}},
    )
    expected = {
        "case_a_candidates.csv",
        "case_b_candidates.csv",
        "selected_cases.json",
        "selected_cases_readable.txt",
        "selection_audit.json",
        "schema_report.json",
    }
    assert expected == {path.name for path in tmp_path.iterdir()}
    selected = json.loads((tmp_path / "selected_cases.json").read_text("utf-8"))
    assert selected[0]["study_id"] == "300"
    assert selected[0]["requires_manual_review"] is True
    with (tmp_path / "case_a_candidates.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["study_id"] == "300"


def test_ground_truth_phrase_assertions_handle_negation_and_uncertainty() -> None:
    excluded = extract_asserted_ground_truth_findings(
        "No pleural effusion or pneumothorax. Without edema, focal "
        "consolidation, or effusion. Pneumonia cannot be excluded. "
        "Mild edema has resolved. A small pneumothorax is not excluded. "
        "Consolidation cannot be ruled out. Pneumothorax versus skin fold. "
        "History of pneumonia."
    )
    assert excluded == {}

    asserted = extract_asserted_ground_truth_findings(
        "No interval change in the small pleural effusion. "
        "Improved but persistent pulmonary edema. A nodular opacity is present."
    )
    assert set(asserted) == {"PLEURAL_EFFUSION", "EDEMA", "LUNG_LESION"}


def test_ground_truth_first_selection_returns_focused_then_multi() -> None:
    def paired(
        study_id: str,
        reference: str,
        reference_states: list[int],
        backbone_states: list[int],
        geoplan_states: list[int],
        *,
        backbone_report: str,
        geoplan_report: str,
        plan_states: list[int],
        index: int,
    ) -> tuple[PredictionRecord, PredictionRecord]:
        backbone = prediction(
            study_id, backbone_report, backbone_states, index=index
        )
        geoplan = prediction(
            study_id, geoplan_report, geoplan_states, index=index
        )
        for record in (backbone, geoplan):
            record.reference = reference
            record.reference_states = reference_states
            record.raw["image_id"] = f"/images/{study_id}.jpg"
        geoplan.raw["observation_states"] = plan_states
        geoplan.raw["clinical_plan_text"] = "Synthetic positive plan."
        return backbone, geoplan

    focused = paired(
        "focused",
        "There is moderate cardiomegaly. No pleural effusion or pneumothorax.",
        states(1),
        states(),
        states(1),
        backbone_report="The cardiomediastinal silhouette is within normal limits.",
        geoplan_report="The cardiac silhouette is moderately enlarged.",
        plan_states=states(1),
        index=1,
    )
    multi = paired(
        "multi",
        "There is cardiomegaly with pulmonary edema and bilateral pleural "
        "effusions. No pneumothorax.",
        states(1, 4, 9),
        states(1),
        states(1, 4, 9),
        backbone_report="There is cardiomegaly without acute focal pneumonia.",
        geoplan_report=(
            "There is cardiomegaly with pulmonary edema and bilateral "
            "pleural effusions."
        ),
        plan_states=states(1, 4, 9),
        index=2,
    )
    support_only = paired(
        "support-only",
        "A right PICC terminates in the SVC. No pleural effusion.",
        states(12),
        states(),
        states(12),
        backbone_report="No acute cardiopulmonary abnormality.",
        geoplan_report="A right PICC terminates in the SVC.",
        plan_states=states(12),
        index=3,
    )
    selected, audit = select_ground_truth_first_cases(
        [focused, multi, support_only]
    )
    assert [row["study_id"] for row in selected] == ["focused", "multi"]
    assert [row["case_type"] for row in selected] == [
        "A_focused_ground_truth_phrase",
        "B_multi_finding_ground_truth_phrase",
    ]
    assert selected[0]["geoplan_recoveries"] == ["CARDIOMEGALY"]
    assert selected[1]["geoplan_recoveries"] == ["EDEMA", "PLEURAL_EFFUSION"]
    assert audit["selected_count"] == 2
    assert "support-only" not in {row["study_id"] for row in selected}


def test_paired_alignment_rejects_reference_mismatch() -> None:
    backbone = prediction("same", "Backbone.", states(), index=1)
    geoplan = prediction("same", "GeoPlan.", states(), index=1)
    backbone.reference = "There is cardiomegaly."
    geoplan.reference = "The lungs are clear."
    with pytest.raises(RuntimeError, match="reference mismatch"):
        align_prediction_pair([backbone], [geoplan])
