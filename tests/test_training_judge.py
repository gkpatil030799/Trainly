"""Offline judge contracts and calibration; mocked labels do not prove judge accuracy."""

import json
from copy import deepcopy
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from trainly import training_judge as judge
from trainly.training_evaluation import audit_fingerprint


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr("httpx.Client.send", MagicMock(side_effect=AssertionError("No network")))


@pytest.fixture
def example():
    source = {"source_id": "technical", "edition": "", "pdf_sha256": "a" * 64}
    citation = {**source, "chunk_id": "alternative-retrieved-chunk", "source_pages": [2]}
    request = {
        "topic": "Inspection",
        "target_audience": "Beginners",
        "duration_minutes": 10,
        "selected_sources": [source],
    }
    case = {
        "case_id": "technical-case",
        "review_status": "human_reviewed",
        "request": request,
        "required_concepts": [
            {
                "objective_id": "prepare",
                "learning_objective": "Explain when to prepare.",
                "review_status": "human_reviewed",
                "evidence_chunk_ids": ["approved-essential"],
            },
            {
                "objective_id": "inspect",
                "learning_objective": "Explain inspecting the fixture.",
                "review_status": "human_reviewed",
                "evidence_chunk_ids": ["approved-essential"],
            },
        ],
        "expected_factual_conditions": [
            {
                "expectation": "Preparation is usually needed for this fixture, not every fixture.",
                "review_status": "human_reviewed",
                "evidence_chunk_ids": ["approved-essential"],
            },
        ],
        "limitations": ["The illustration is not a universal technical procedure."],
        "evidence": [
            {
                "citation": {**citation, "chunk_id": "approved-essential"},
                "excerpts": ["Do not substitute dataset excerpts for run evidence."],
            }
        ],
    }
    audit = {
        "request": deepcopy(request),
        "evidence": [{**citation, "text": "Usually prepare this fixture. Inspect it for cracks."}],
        "final_plan": {
            "title": "Technical draft",
            "overview": "For human review",
            "learning_objectives": ["Explain preparation"],
            "evidence_gaps": [],
            "modules": [
                {
                    "title": "Preparation",
                    "estimated_duration_minutes": 10,
                    "slides": [
                        {
                            "title": "Prepare",
                            "key_teaching_points": ["This fixture usually needs preparation."],
                            "citations": [deepcopy(citation)],
                        }
                    ],
                }
            ],
        },
        "initial_review": {"private_verifier_decision": "DO NOT USE THIS VERDICT"},
        "final_review": {"private_verifier_decision": "DO NOT USE THIS VERDICT"},
        "revision_feedback": "DO NOT USE THIS FEEDBACK",
    }
    return case, audit


def judgments(case, audit, *, grounding="supported", completeness="covered"):
    citation = (
        {k: v for k, v in audit["evidence"][0].items() if k != "text"}
        if audit["evidence"]
        else None
    )
    return judge.SemanticJudgments.model_validate(
        {
            "grounding": [
                {
                    "point_id": "0:0:0",
                    "decision": grounding,
                    "explanation": "Assessment of the whole point, including its qualifications.",
                    "citations": [citation] if citation else [],
                }
            ],
            "completeness": [
                {
                    "objective_id": "prepare",
                    "decision": completeness,
                    "point_ids": ["0:0:0"]
                    if completeness in {"covered", "partially_covered"}
                    else [],
                    "citations": [citation]
                    if citation and completeness in {"covered", "partially_covered"}
                    else [],
                    "justification": "Assessment of meaningful explanation, not matching wording.",
                },
                {
                    "objective_id": "inspect",
                    "decision": "missing" if citation else "unassessable",
                    "point_ids": [],
                    "citations": [],
                    "justification": "Inspection is not explained.",
                },
            ],
        }
    )


def model_response(labels):
    model = MagicMock(
        spec=ChatOpenAI,
        model_name="configured-judge",
        reasoning_effort="low",
        temperature=None,
    )
    model.with_structured_output.return_value.invoke.return_value = {
        "parsed": labels,
        "parsing_error": None,
        "raw": AIMessage(
            content="",
            response_metadata={"model_name": "provider-judge"},
            usage_metadata={"input_tokens": 200, "output_tokens": 100, "total_tokens": 300},
        ),
    }
    return model


@pytest.mark.parametrize(
    "point,label,coverage",
    [
        ("This fixture usually needs preparation.", "supported", "covered"),
        ("For this fixture, preparation is normally needed.", "supported", "covered"),
        ("Every fixture always requires a certificate.", "unsupported", "missing"),
        (
            "All fixtures need preparation and every crack needs a certificate.",
            "partially_supported",
            "partially_covered",
        ),
        (
            "This fixture has an undocumented pressure limit.",
            "insufficient_evidence",
            "unassessable",
        ),
    ],
)
def test_point_decisions_and_report_metadata(example, tmp_path, point, label, coverage):
    case, audit = example
    audit["final_plan"]["modules"][0]["slides"][0]["key_teaching_points"] = [point]
    original = deepcopy((case, audit))
    labels = judgments(case, audit, grounding=label, completeness=coverage)
    model = model_response(labels)
    path = tmp_path / "run-001" / "semantic.json"
    report = judge.judge_training(case, audit, model, output_path=path)
    assert json.loads(path.read_text()) == report
    assert report["judgments"]["grounding"] == [labels.grounding[0].model_dump()]
    assert report["judgments"]["completeness"][0]["decision"] == coverage
    assert report["judgments"]["completeness"][1]["decision"] == "missing"
    assert report["source_versions"] == audit["request"]["selected_sources"]
    assert report["audit_sha256"] == audit_fingerprint(audit)
    assert report["judge_model"] == "configured-judge"
    assert report["provider_model"] == "provider-judge"
    assert report["evaluation_version"] == judge.EVALUATION_VERSION
    assert report["token_usage"]["total_tokens"] == 300
    assert report["review_status"] == "pending_human_review"
    assert "overall_score" not in report and "citation_integrity" not in report
    assert (case, audit) == original
    model.with_structured_output.assert_called_once_with(
        judge.SemanticJudgments,
        method="json_schema",
        strict=True,
        include_raw=True,
    )
    model.with_structured_output.return_value.invoke.assert_called_once()


def test_only_teaching_points_and_run_evidence_are_judged(example, tmp_path):
    case, audit = example
    slide = audit["final_plan"]["modules"][0]["slides"][0]
    slide["citations"][0]["pdf_sha256"] = "b" * 64
    audit["final_plan"]["title"] = "Presentation wording requires no separate classification"
    model = model_response(judgments(case, audit))
    report = judge.judge_training(case, audit, model, output_path=tmp_path / "semantic.json")
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    assert messages[0] == ("system", judge.JUDGE_PROMPT)
    payload = json.loads(messages[1][1])
    assert payload["teaching_points"] == {"0:0:0": slide["key_teaching_points"][0]}
    assert payload["slide_citations"]["0:0"][0]["pdf_sha256"] == "b" * 64
    assert payload["run_evidence"][0]["chunk_id"] == "alternative-retrieved-chunk"
    assert payload["expected_factual_conditions"] == [
        case["expected_factual_conditions"][0]["expectation"]
    ]
    assert "DO NOT USE" not in messages[1][1]
    assert "approved-essential" not in messages[1][1]
    assert "Presentation wording" not in messages[1][1]
    assert report["judgments"]["grounding"][0]["decision"] == "supported"


@pytest.mark.parametrize("grounding", ["insufficient_evidence", "not_applicable"])
def test_no_evidence_allows_uncertainty_and_nonfactual_points(example, tmp_path, grounding):
    case, audit = example
    audit["evidence"] = []
    if grounding == "not_applicable":
        audit["final_plan"]["modules"][0]["slides"][0]["key_teaching_points"] = [
            "Discuss your questions."
        ]
    labels = judgments(case, audit, grounding=grounding, completeness="unassessable")
    model = model_response(labels)
    model.with_structured_output.return_value.invoke.return_value["raw"] = AIMessage(content="")
    report = judge.judge_training(case, audit, model, output_path=tmp_path / "semantic.json")
    assert report["token_usage"] is None
    assert report["judgments"]["grounding"][0]["decision"] == grounding
    assert all(o["decision"] == "unassessable" for o in report["judgments"]["completeness"])
    labels.grounding[0].decision = "unsupported"
    with pytest.raises(ValueError, match="without run evidence"):
        judge.validate_judgments(labels, judge.judge_inputs(case, audit))


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_id", "other"),
        ("edition", "other"),
        ("pdf_sha256", "b" * 64),
        ("source_pages", [99]),
        ("chunk_id", "approved-essential"),
    ],
)
def test_references_must_match_actual_retrieved_source_version(example, tmp_path, field, value):
    case, audit = example
    labels = judgments(case, audit)
    citation = labels.grounding[0].citations[0]
    labels.grounding[0].citations[0] = citation.model_copy(update={field: value})
    path = tmp_path / "invalid.json"
    with pytest.raises(ValueError, match="invalid or unretrieved"):
        judge.judge_training(case, audit, model_response(labels), output_path=path)
    assert not path.exists()


@pytest.mark.parametrize(
    "problem", ["missing_objective", "duplicate_objective", "missing_point", "unknown_point"]
)
def test_one_decision_per_point_and_objective_with_valid_point_references(
    example, tmp_path, problem
):
    case, audit = example
    labels = judgments(case, audit)
    if problem == "missing_objective":
        labels.completeness.pop()
    if problem == "duplicate_objective":
        labels.completeness.append(labels.completeness[0])
    if problem == "missing_point":
        labels.grounding = []
    if problem == "unknown_point":
        labels.completeness[0].point_ids = ["9:9:9"]
    with pytest.raises(ValueError):
        judge.judge_training(
            case, audit, model_response(labels), output_path=tmp_path / "invalid.json"
        )


@pytest.mark.parametrize("problem", ["none", "dict", "parse_error"])
def test_malformed_llm_responses_are_rejected(example, tmp_path, problem):
    case, audit = example
    labels = judgments(case, audit)
    model = model_response(labels)
    response = model.with_structured_output.return_value.invoke.return_value
    if problem == "none":
        response["parsed"] = None
    if problem == "dict":
        response["parsed"] = labels.model_dump()
    if problem == "parse_error":
        response["parsing_error"] = ValueError("Invalid JSON")
    with pytest.raises(ValueError, match="validated semantic"):
        judge.judge_training(case, audit, model, output_path=tmp_path / "invalid.json")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("malformed", [False, True])
def test_real_structured_parser_without_paid_calls(example, tmp_path, monkeypatch, malformed):
    case, audit = example
    labels = judgments(case, audit).model_dump()
    if malformed:
        labels["grounding"][0]["decision"] = "automatically_approved"

    def generate(self, messages, **kwargs):
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        additional_kwargs={"parsed": labels},
                        usage_metadata={
                            "input_tokens": 25,
                            "output_tokens": 15,
                            "total_tokens": 40,
                        },
                    )
                )
            ]
        )

    monkeypatch.setattr(ChatOpenAI, "_generate", generate)
    model = ChatOpenAI(model="gpt-5.2", api_key="technical-test-key-not-real")
    path = tmp_path / "semantic.json"
    if malformed:
        with pytest.raises(ValueError, match="validated semantic"):
            judge.judge_training(case, audit, model, output_path=path)
        assert not path.exists()
    else:
        report = judge.judge_training(case, audit, model, output_path=path)
        assert report["judgments"] == labels
        assert report["token_usage"]["total_tokens"] == 40


def test_invalid_input_and_existing_reports_prevent_calls(example, tmp_path):
    case, audit = example
    model = model_response(judgments(case, audit))
    path = tmp_path / "semantic.json"
    path.write_text("Preserve existing report")
    with pytest.raises(FileExistsError):
        judge.judge_training(case, audit, model, output_path=path)
    assert path.read_text() == "Preserve existing report"
    case["expected_factual_conditions"][0]["review_status"] = "pending_human_review"
    with pytest.raises(ValueError, match="human-approved"):
        judge.judge_training(case, audit, model, output_path=tmp_path / "other.json")
    model.with_structured_output.assert_not_called()


def test_small_human_sample_reports_disagreements_without_approval(example, tmp_path):
    case, audit = example
    report = judge.judge_training(
        case, audit, model_response(judgments(case, audit)), output_path=tmp_path / "semantic.json"
    )
    blank = judge.calibration_template(report)
    assert blank["reviewer"] is blank["grounding"][0]["decision"] is None
    with pytest.raises(ValidationError):
        judge.HumanJudgeReview.model_validate(blank)
    human = judge.HumanJudgeReview(
        case_id=report["case_id"],
        audit_sha256=report["audit_sha256"],
        reviewer="Human reviewer",
        grounding=[
            {
                **report["judgments"]["grounding"][0],
                "decision": "partially_supported",
                "explanation": "Human found a material qualification missing.",
            }
        ],
        completeness=[report["judgments"]["completeness"][0]],
    )
    comparison = judge.compare_human_review(case, audit, report, human)
    assert len(comparison["comparisons"]) == 2
    assert len(comparison["disagreements"]) == 1
    assert comparison["disagreements"][0]["reference_id"] == "0:0:0"
    assert comparison["review_status"] == "pending_human_review"
    human.grounding[0].decision = "supported"
    comparison = judge.compare_human_review(case, audit, report, human)
    assert comparison["disagreements"] == []
    assert comparison["review_status"] == "pending_human_review"


@pytest.mark.parametrize("problem", ["case", "audit", "source"])
def test_human_calibration_requires_matching_case_audit_and_sources(example, tmp_path, problem):
    case, audit = example
    report = judge.judge_training(
        case, audit, model_response(judgments(case, audit)), output_path=tmp_path / "semantic.json"
    )
    human = judge.HumanJudgeReview(
        case_id=case["case_id"],
        audit_sha256=report["audit_sha256"],
        reviewer="Human reviewer",
        grounding=[report["judgments"]["grounding"][0]],
        completeness=[],
    )
    if problem == "case":
        human.case_id = "other"
    if problem == "audit":
        audit["evidence"][0]["text"] = "Changed evidence"
    if problem == "source":
        report["source_versions"] = []
    with pytest.raises(ValueError, match="another case, audit, or source"):
        judge.compare_human_review(case, audit, report, human)
