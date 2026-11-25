"""Evaluate technical audit fixtures offline; no generation or provider calls."""

import json
import sys
from copy import deepcopy
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage, messages_to_dict
from pydantic import ValidationError

from trainly import training_evaluation as evaluation


@pytest.fixture
def inputs():
    source = {"source_id": "technical", "edition": "", "pdf_sha256": "a" * 64}
    citation = {**source, "chunk_id": "chunk-a", "source_pages": [3]}
    request = {
        "topic": "Technical inspection",
        "target_audience": "Technicians",
        "duration_minutes": 10,
        "selected_sources": [source],
    }
    case = {
        "case_id": "technical-case",
        "review_status": "human_reviewed",
        "request": request,
        "required_concepts": [
            {
                "objective_id": "technical-1",
                "learning_objective": "Explain preparation.",
                "review_status": "human_reviewed",
            },
            {
                "objective_id": "technical-2",
                "learning_objective": "Explain inspection.",
                "review_status": "human_reviewed",
            },
        ],
    }
    audit = {
        "request": deepcopy(request),
        "evidence": [{**citation, "text": "Check the fixture."}],
        "final_plan": {
            "title": "Technical draft",
            "overview": "For human review",
            "learning_objectives": ["Explain inspection"],
            "evidence_gaps": [],
            "modules": [
                {
                    "title": "Inspection",
                    "estimated_duration_minutes": 10,
                    "slides": [
                        {
                            "title": "Check",
                            "key_teaching_points": ["Review the fixture.", "Inspect the fixture."],
                            "citations": [deepcopy(citation)],
                        }
                    ],
                }
            ],
        },
    }
    return case, audit


def human_review(case, audit, decisions):
    return evaluation.HumanReview(
        case_id=case["case_id"],
        audit_sha256=evaluation.audit_fingerprint(audit),
        reviewer="Human test reviewer",
        decisions=decisions,
    )


def decision(audit, objective, state):
    return {
        "objective_id": objective,
        "decision": state,
        "point_ids": ["0:0:0"] if state in {"covered", "partially_covered"} else [],
        "citations": [audit["final_plan"]["modules"][0]["slides"][0]["citations"][0]]
        if state in {"covered", "partially_covered"}
        else [],
        "justification": "Human judgment recorded for this technical fixture.",
    }


def execution_trace(audit, queries, *, complete=True, artifacts=True):
    messages = []
    for index, query in enumerate(queries):
        call_id = f"call-{index}"
        messages.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_training_evidence",
                        "id": call_id,
                        "args": {"query": query, "top_k": 5},
                        "type": "tool_call",
                    }
                ],
            )
        )
        messages.append(
            ToolMessage(
                content="Retrieved evidence",
                artifact=deepcopy(audit["evidence"]) if artifacts else None,
                tool_call_id=call_id,
                name="retrieve_training_evidence",
            )
        )
    return evaluation.ExecutionTrace(
        audit_sha256=evaluation.audit_fingerprint(audit),
        complete=complete,
        messages=messages_to_dict(messages),
        started_tool_call_ids=[f"call-{index}" for index in range(len(queries))],
    )


def test_valid_citations_and_missing_reviews_are_distinct(inputs):
    case, audit = inputs
    original = deepcopy(audit)
    report = evaluation.evaluate_audit(case, audit)
    citations = report["citation_integrity"]
    assert citations["total_applicable_teaching_points"] == 2
    assert citations["valid_citation_count"] == citations["unique_citation_records"] == 1
    assert citations["citation_level_integrity_rate"] == 1.0
    assert "points_with_valid_evidence_linked_citations" not in citations
    assert citations["invalid_citations"] == citations["missing_citations"] == []
    assert report["human_completeness"]["status"] == "pending_review"
    assert report["human_completeness"]["fully_covered_percentage"] is None
    tool = report["retrieval_tool_metrics"]
    assert tool["status"] == "unassessable"
    assert tool["retrieval_calls"] is tool["within_six_call_limit"] is None
    assert tool["unique_retrieved_evidence_chunks"] is None
    assert tool["audit_unique_evidence_chunks"] == 1
    assert audit == original
    assert "semantic_grounding_and_factual_conditions" in {
        c["criterion"] for c in report["unassessable_criteria"]
    }


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("source_id", "other", "unselected_source_version"),
        ("edition", "other", "unselected_source_version"),
        ("pdf_sha256", "b" * 64, "unselected_source_version"),
        ("chunk_id", "absent", "chunk_not_in_run_evidence"),
        ("source_pages", [9], "metadata_differs_from_run_evidence"),
        ("source_pages", [0], "invalid_source_metadata"),
        ("pdf_sha256", "invalid", "invalid_source_metadata"),
    ],
)
def test_bad_citations_are_reported_individually(inputs, field, value, reason):
    case, audit = inputs
    citation = audit["final_plan"]["modules"][0]["slides"][0]["citations"][0]
    citation[field] = value
    result = evaluation.evaluate_audit(case, audit)["citation_integrity"]
    assert result["citation_level_integrity_rate"] == 0
    assert len(result["invalid_citations"]) == 1
    assert result["invalid_citations"][0]["reason"] == reason


def test_missing_duplicate_and_mixed_invalid_citations(inputs):
    case, audit = inputs
    slide = audit["final_plan"]["modules"][0]["slides"][0]
    citation = slide["citations"][0]
    slide["citations"].append(deepcopy(citation))
    result = evaluation.evaluate_audit(case, audit)["citation_integrity"]
    assert result["valid_citation_count"] == 1
    assert result["citation_level_integrity_rate"] == 1
    assert result["total_citation_occurrences"] == 2
    assert len(result["duplicate_citations"]) == 1
    slide["citations"].append({**citation, "source_pages": [9]})
    result = evaluation.evaluate_audit(case, audit)["citation_integrity"]
    assert result["citation_level_integrity_rate"] == 0.5
    assert result["valid_citation_count"] == result["invalid_citation_count"] == 1
    assert result["unique_citation_records"] == 2
    assert len(result["invalid_citations"]) == 1
    slide["citations"] = []
    result = evaluation.evaluate_audit(case, audit)["citation_integrity"]
    assert result["missing_citations"] == ["0:0"]
    assert result["teaching_points_on_slides_without_citations"] == ["0:0:0", "0:0:1"]
    assert result["citation_level_integrity_rate"] is None
    assert result["unique_citation_records"] == 0


def test_duplicate_audit_evidence_is_counted_once(inputs):
    case, audit = inputs
    audit["evidence"].append(deepcopy(audit["evidence"][0]))
    report = evaluation.evaluate_audit(case, audit)
    assert report["retrieval_tool_metrics"]["audit_unique_evidence_chunks"] == 1
    assert report["citation_integrity"]["valid_citation_count"] == 1


def test_empty_human_review_stays_pending(inputs):
    case, audit = inputs
    review = human_review(case, audit, [])
    result = evaluation.evaluate_audit(case, audit, review)["human_completeness"]
    assert result["status"] == "pending_review"
    assert result["fully_covered_percentage"] is None


def test_omitted_optional_citation_metadata_is_supported(inputs):
    case, audit = inputs
    del audit["final_plan"]["modules"][0]["slides"][0]["citations"][0]["source_pages"]
    assert (
        evaluation.evaluate_audit(case, audit)["citation_integrity"][
            "citation_level_integrity_rate"
        ]
        == 1
    )


def test_alternative_retrieved_evidence_and_explanations_are_accepted(inputs):
    case, audit = inputs
    alternative = {
        **audit["evidence"][0],
        "chunk_id": "alternative-chunk",
        "text": "Other evidence.",
    }
    audit["evidence"].append(alternative)
    slide = audit["final_plan"]["modules"][0]["slides"][0]
    slide["citations"] = [{k: v for k, v in alternative.items() if k != "text"}]
    slide["key_teaching_points"] = ["An alternative explanation."]
    case["verified_evidence"] = [{"chunk_id": "chunk-a"}]
    result = evaluation.evaluate_audit(case, audit)
    assert result["citation_integrity"]["citation_level_integrity_rate"] == 1
    assert result["human_completeness"]["status"] == "pending_review"


def test_omitted_metadata_does_not_hide_explicitly_incorrect_metadata(inputs):
    case, audit = inputs
    citations = audit["final_plan"]["modules"][0]["slides"][0]["citations"]
    del citations[0]["source_pages"]
    citations.append({**citations[0], "source_pages": []})
    result = evaluation.evaluate_audit(case, audit)["citation_integrity"]
    assert result["valid_citation_count"] == result["invalid_citation_count"] == 1
    assert result["duplicate_citation_count"] == 0
    assert result["citation_level_integrity_rate"] == 0.5


@pytest.mark.parametrize(
    "states,covered,partial,missing",
    [
        (["covered", "covered"], 100, 0, 0),
        (["covered", "partially_covered"], 50, 1, 0),
        (["partially_covered", "missing"], 0, 1, 1),
    ],
)
def test_completeness_aggregates_only_completed_human_decisions(
    inputs, states, covered, partial, missing
):
    case, audit = inputs
    review = human_review(
        case, audit, [decision(audit, f"technical-{i}", state) for i, state in enumerate(states, 1)]
    )
    result = evaluation.evaluate_audit(case, audit, review)["human_completeness"]
    assert result["status"] == "completed"
    assert result["fully_covered_percentage"] == covered
    assert result["counts"]["partially_covered"] == partial
    assert result["counts"]["missing"] == missing


def test_partial_review_and_explicit_unassessable_decision(inputs):
    case, audit = inputs
    review = human_review(case, audit, [decision(audit, "technical-1", "covered")])
    result = evaluation.evaluate_audit(case, audit, review)["human_completeness"]
    assert result["status"] == "pending_review"
    assert result["pending_objective_ids"] == ["technical-2"]
    assert result["fully_covered_percentage"] is None
    review.decisions.append(
        evaluation.ObjectiveReview.model_validate(decision(audit, "technical-2", "unassessable"))
    )
    result = evaluation.evaluate_audit(case, audit, review)["human_completeness"]
    assert result["status"] == "unassessable"
    assert result["counts"]["covered"] == result["counts"]["unassessable"] == 1
    assert result["fully_covered_percentage"] is None


@pytest.mark.parametrize(
    "problem",
    ["unknown", "duplicate", "point", "citation", "missing_refs", "wrong_case", "wrong_audit"],
)
def test_human_reviews_validate_provenance_and_references(inputs, problem):
    case, audit = inputs
    item = decision(audit, "technical-1", "covered")
    if problem == "unknown":
        item["objective_id"] = "unknown"
    if problem == "point":
        item["point_ids"] = ["9:9:9"]
    if problem == "citation":
        item["citations"][0] = {**item["citations"][0], "chunk_id": "absent"}
    if problem == "missing_refs":
        item["citations"] = []
    review = human_review(case, audit, [item, item] if problem == "duplicate" else [item])
    if problem == "wrong_case":
        review.case_id = "another"
    if problem == "wrong_audit":
        review.audit_sha256 = "b" * 64
    with pytest.raises(ValueError):
        evaluation.evaluate_audit(case, audit, review)


def test_reviews_require_explicit_justification_and_valid_decision(inputs):
    _, audit = inputs
    for update in ({"justification": " "}, {"decision": "approved"}):
        with pytest.raises(ValidationError):
            evaluation.ObjectiveReview.model_validate(
                {**decision(audit, "technical-1", "covered"), **update}
            )


def test_trace_counts_duplicates_and_repeated_evidence(inputs):
    case, audit = inputs
    trace = execution_trace(audit, ["Inspect fixture", " Inspect   fixture ", "Review preparation"])
    result = evaluation.evaluate_audit(case, audit, trace=trace)["retrieval_tool_metrics"]
    assert result["status"] == "observed"
    assert result["retrieval_calls"] == 3
    assert result["within_six_call_limit"] is True
    assert result["duplicate_query_count"] == 1
    assert result["unique_retrieved_evidence_chunks"] == 1
    assert result["repeated_result_occurrences"] == 2


def test_continuations_count_as_calls_and_do_not_inflate_repeated_search_queries(inputs):
    case, audit = inputs
    trace = execution_trace(audit, ["Find ordered section", "unused", "unused"])
    anchor = {**audit["request"]["selected_sources"][0], "chunk_id": "technical-anchor"}
    for index in [2, 4]:
        trace.messages[index]["data"]["tool_calls"][0]["args"] = {
            "continue_from": anchor,
            "top_k": 5,
        }
    result = evaluation.evaluate_audit(case, audit, trace=trace)["retrieval_tool_metrics"]
    assert result["retrieval_calls"] == 3
    assert result["search_call_requests"] == 1
    assert result["continuation_call_requests"] == 2
    assert result["duplicate_query_count"] == 0
    assert result["duplicate_continuation_count"] == 1
    assert result["repeated_result_occurrences"] == 2
    assert result["within_six_call_limit"] is True


def test_continuation_trace_rejects_wrong_source_version(inputs):
    case, audit = inputs
    trace = execution_trace(audit, ["unused"])
    trace.messages[0]["data"]["tool_calls"][0]["args"] = {
        "continue_from": {
            **audit["request"]["selected_sources"][0],
            "edition": "wrong",
            "chunk_id": "technical-anchor",
        }
    }
    with pytest.raises(ValueError, match="unselected source version"):
        evaluation.evaluate_audit(case, audit, trace=trace)


def test_trace_call_limit_violation_and_partial_capture(inputs):
    case, audit = inputs
    trace = execution_trace(audit, [f"query {i}" for i in range(7)])
    result = evaluation.evaluate_audit(case, audit, trace=trace)["retrieval_tool_metrics"]
    assert result["retrieval_calls"] == 7
    assert result["within_six_call_limit"] is False
    trace.complete = False
    result = evaluation.evaluate_audit(case, audit, trace=trace)["retrieval_tool_metrics"]
    assert result["observed_retrieval_calls"] == 7
    assert result["retrieval_calls"] is result["within_six_call_limit"] is None
    assert result["status"] == "unassessable"


def test_missing_trace_artifacts_leave_result_metrics_unknown(inputs):
    case, audit = inputs
    trace = execution_trace(audit, ["Inspect fixture"], artifacts=False)
    result = evaluation.evaluate_audit(case, audit, trace=trace)["retrieval_tool_metrics"]
    assert result["retrieval_calls"] == 1
    assert result["status"] == "partially_observed"
    assert (
        result["unique_retrieved_evidence_chunks"] is result["repeated_result_occurrences"] is None
    )


def test_legacy_trace_requests_do_not_establish_actual_execution_count(inputs):
    case, audit = inputs
    trace = execution_trace(audit, ["Inspect fixture"])
    trace.started_tool_call_ids = None
    result = evaluation.evaluate_audit(case, audit, trace=trace)["retrieval_tool_metrics"]
    assert result["status"] == "partially_observed"
    assert result["retrieval_call_requests"] == 1
    assert result["retrieval_calls"] is result["within_six_call_limit"] is None
    assert result["unique_retrieved_evidence_chunks"] == 1


def test_failed_response_is_an_execution_but_unanswered_call_remains_unknown(inputs):
    case, audit = inputs
    trace = execution_trace(audit, ["Inspect fixture", "Another query"])
    response = trace.messages[-1]["data"]
    response.update(status="error", artifact=None, content="Unavailable")
    result = evaluation.evaluate_audit(case, audit, trace=trace)["retrieval_tool_metrics"]
    assert result["status"] == "observed"
    assert result["retrieval_calls"] == 2
    assert result["failed_tool_call_ids"] == ["call-1"]
    assert result["unanswered_tool_call_ids"] == []
    assert result["unique_retrieved_evidence_chunks"] == 1
    trace.messages.pop()
    result = evaluation.evaluate_audit(case, audit, trace=trace)["retrieval_tool_metrics"]
    assert result["status"] == "partially_observed"
    assert result["unanswered_tool_call_ids"] == ["call-1"]
    assert result["unique_retrieved_evidence_chunks"] is None


@pytest.mark.parametrize(
    "problem", ["unknown_start", "duplicate_start", "unknown_error", "no_start"]
)
def test_execution_metadata_must_match_tool_requests(inputs, problem):
    case, audit = inputs
    trace = execution_trace(audit, ["Inspect fixture"])
    if problem == "unknown_start":
        trace.started_tool_call_ids.append("unknown")
    if problem == "duplicate_start":
        trace.started_tool_call_ids.append("call-0")
    if problem == "unknown_error":
        trace.tool_errors = [{"tool_call_id": "unknown", "error_type": "RuntimeError"}]
    if problem == "no_start":
        trace.started_tool_call_ids = []
    with pytest.raises(ValueError):
        evaluation.evaluate_audit(case, audit, trace=trace)


@pytest.mark.parametrize(
    "problem", ["audit", "evidence", "text", "duplicate_call", "orphan_response"]
)
def test_bad_trace_provenance_or_sequence_is_rejected(inputs, problem):
    case, audit = inputs
    trace = execution_trace(audit, ["Inspect fixture"])
    if problem == "audit":
        trace.audit_sha256 = "b" * 64
    if problem == "evidence":
        trace.messages[1]["data"]["artifact"] = []
    if problem == "text":
        trace.messages[1]["data"]["artifact"][0]["text"] = "Different trace content"
    if problem == "duplicate_call":
        trace.messages.append(deepcopy(trace.messages[0]))
    if problem == "orphan_response":
        trace.messages.reverse()
    with pytest.raises(ValueError):
        evaluation.evaluate_audit(case, audit, trace=trace)


def test_empty_complete_trace_and_nonretrieval_messages(inputs):
    case, audit = inputs
    audit["evidence"] = []
    audit["final_plan"]["modules"][0]["slides"][0]["citations"] = []
    trace = evaluation.ExecutionTrace(
        audit_sha256=evaluation.audit_fingerprint(audit),
        complete=True,
        messages=messages_to_dict([AIMessage(content="No retrieval")]),
        started_tool_call_ids=[],
    )
    result = evaluation.evaluate_audit(case, audit, trace=trace)["retrieval_tool_metrics"]
    assert result["retrieval_calls"] == result["unique_retrieved_evidence_chunks"] == 0
    assert result["within_six_call_limit"] is True


@pytest.mark.parametrize(
    "problem",
    [
        "empty_audit",
        "empty_case",
        "unapproved_case",
        "request",
        "plan",
        "evidence",
        "conflict",
        "objectives",
    ],
)
def test_empty_or_malformed_inputs_are_rejected(inputs, problem):
    case, audit = inputs
    if problem == "empty_audit":
        audit = {}
    if problem == "empty_case":
        case = {}
    if problem == "unapproved_case":
        case["review_status"] = "pending_human_review"
    if problem == "request":
        audit["request"]["duration_minutes"] = 5
    if problem == "plan":
        audit["final_plan"]["modules"] = []
    if problem == "evidence":
        audit["evidence"] = None
    if problem == "conflict":
        audit["evidence"].append({**audit["evidence"][0], "text": "Different text"})
    if problem == "objectives":
        case["required_concepts"] = [{}]
    with pytest.raises(ValueError):
        evaluation.evaluate_audit(case, audit)


def test_cli_report_and_pending_template_round_trip(inputs, tmp_path, monkeypatch):
    case, audit = inputs
    dataset, audit_file = tmp_path / "cases.json", tmp_path / "audit.json"
    output, template = tmp_path / "report.json", tmp_path / "review-template.json"
    dataset.write_text(json.dumps({"cases": [case]}))
    audit_file.write_text(json.dumps(audit))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "training-eval",
            "--cases",
            str(dataset),
            "--case-id",
            case["case_id"],
            "--audit",
            str(audit_file),
            "--output",
            str(output),
            "--review-template",
            str(template),
        ],
    )
    with patch("httpx.Client.send", side_effect=AssertionError("No network allowed")):
        evaluation.main()
    report = json.loads(output.read_text())
    blank = json.loads(template.read_text())
    assert report["case_id"] == case["case_id"]
    assert report["human_completeness"]["status"] == "pending_review"
    assert blank["audit_sha256"] == evaluation.audit_fingerprint(audit)
    assert all(item["decision"] is None for item in blank["decisions"])
    with pytest.raises(ValidationError):
        evaluation.HumanReview.model_validate(blank)
    blank["reviewer"] = "Human test reviewer"
    blank["decisions"] = [
        decision(audit, "technical-1", "covered"),
        decision(audit, "technical-2", "partially_covered"),
    ]
    completed = evaluation.HumanReview.model_validate(blank)
    result = evaluation.evaluate_audit(case, audit, completed)
    assert result["human_completeness"]["fully_covered_percentage"] == 50
    assert json.loads(audit_file.read_text()) == audit


def test_cli_protects_input_artifacts(inputs, tmp_path, monkeypatch):
    case, audit = inputs
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "training-eval",
            "--case-id",
            case["case_id"],
            "--audit",
            str(path),
            "--output",
            str(path),
        ],
    )
    with pytest.raises(SystemExit):
        evaluation.main()
    assert json.loads(path.read_text()) == audit
