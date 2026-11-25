"""Grounding regressions use technical evidence, not synthetic regulatory content."""

import json
from unittest.mock import MagicMock

import pytest
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from trainly import training_agent
from trainly.training_design import SourceCitation, TrainingPlan, TrainingRequest
from trainly.training_revision import collect_revision_feedback
from trainly.training_validation import (
    GroundingReview,
    PointReview,
    collect_evidence,
    prepare_review,
    remove_unsupported_points,
    review_teaching_points,
)


@pytest.fixture
def training_request():
    return TrainingRequest(
        topic="Technical preparation",
        target_audience="Technicians",
        duration_minutes=10,
        selected_sources=[dict(source_id="technical", edition="a", pdf_sha256="a" * 64)],
    )


@pytest.fixture
def chunk(training_request):
    return {
        **training_request.selected_sources[0].model_dump(),
        "chunk_id": "technical:1",
        "text": "Use one or more methods: a tray or a rack. Protect exposed parts from dust.",
        "title": "Technical fixture",
        "source_pages": [2],
        "section_headings": ["Preparation"],
        "url": "https://example.com/technical.pdf",
        "source_item_refs": ["#/texts/1"],
        "context_uncertain": True,
    }


def message(chunks):
    return ToolMessage(
        content=json.dumps(chunks),
        artifact=chunks,
        tool_call_id="call-1",
        name="retrieve_training_evidence",
    )


@pytest.fixture
def plan(chunk):
    return TrainingPlan.model_validate(
        {
            "title": "Technical draft",
            "overview": "For review",
            "learning_objectives": ["Prepare"],
            "modules": [
                {
                    "title": "Preparation",
                    "estimated_duration_minutes": 10,
                    "slides": [
                        {
                            "title": "Methods",
                            "key_teaching_points": [
                                "Use a tray or a rack; protect exposed parts from dust.",
                                "Always use a tray; racks are forbidden.",
                            ],
                            "citations": [
                                {
                                    key: chunk[key]
                                    for key in ("source_id", "edition", "pdf_sha256", "chunk_id")
                                }
                            ],
                        }
                    ],
                }
            ],
        }
    )


def test_evidence_is_request_local_and_ignores_error_or_other_tools(training_request, chunk):
    error = message([chunk]).model_copy(update={"status": "error"})
    other = message([chunk]).model_copy(update={"name": "other_tool"})
    first = collect_evidence([message([chunk]), error, other], training_request)
    assert len(first) == 1
    assert collect_evidence([], training_request) == {}
    assert len(first) == 1


@pytest.mark.parametrize("url", ["", " \t"])
def test_uploaded_evidence_with_blank_url_can_be_reviewed(training_request, chunk, plan, url):
    uploaded_source = training_request.selected_sources[0].model_copy(update={"edition": ""})
    request = training_request.model_copy(update={"selected_sources": [uploaded_source]})
    uploaded_chunk = {**chunk, "edition": "", "url": url}
    slide = plan.modules[0].slides[0]
    slide.citations = [
        SourceCitation(**uploaded_source.model_dump(), chunk_id=chunk["chunk_id"], url=url)
    ]

    evidence = collect_evidence([message([uploaded_chunk])], request)
    prepare_review(plan, evidence)

    assert list(evidence.values()) == [uploaded_chunk]
    assert slide.citations[0].url is None
    assert slide.citations[0].source_pages == [2]


def test_repeat_search_scores_can_change_but_source_content_cannot(training_request, chunk):
    assert (
        len(
            collect_evidence(
                [message([{**chunk, "similarity": 0.8}]), message([{**chunk, "similarity": 0.7}])],
                training_request,
            )
        )
        == 1
    )
    with pytest.raises(ValueError, match="Conflicting evidence"):
        collect_evidence(
            [message([chunk]), message([{**chunk, "text": "Changed"}])], training_request
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_id", "other"),
        ("edition", "b"),
        ("pdf_sha256", "b" * 64),
    ],
)
def test_unselected_source_versions_are_rejected(training_request, chunk, field, value):
    with pytest.raises(ValueError, match="unselected"):
        collect_evidence([message([{**chunk, field: value}])], training_request)


def test_citations_are_rebuilt_from_actual_metadata(training_request, chunk, plan):
    evidence = collect_evidence([message([chunk])], training_request)
    original = plan.modules[0].slides[0].citations[0]
    plan.modules[0].slides[0].citations = [original.model_copy(update={"source_pages": [999]})]
    slides = prepare_review(plan, evidence)
    citation = plan.modules[0].slides[0].citations[0]
    assert citation.source_pages == [2]
    assert citation.url == chunk["url"]
    assert citation.source_item_refs == chunk["source_item_refs"]
    assert citation.context_uncertain is True
    assert slides[0]["evidence"] == [chunk]
    assert citation.batch_file is None


@pytest.mark.parametrize(
    "change",
    [
        {"chunk_id": "never-retrieved"},
        {"source_id": "other"},
        {"edition": "b"},
        {"pdf_sha256": "b" * 64},
    ],
)
def test_exact_citation_identity_is_required(training_request, chunk, plan, change):
    citation = plan.modules[0].slides[0].citations[0]
    plan.modules[0].slides[0].citations = [
        SourceCitation.model_validate(
            {
                **citation.model_dump(),
                **change,
            }
        )
    ]
    prepare_review(plan, collect_evidence([message([chunk])], training_request))
    assert plan.modules[0].slides[0].citations == []
    assert "Unretrieved citation" in plan.evidence_gaps[0]


def test_one_structured_call_checks_conditions_and_removes_unsupported_claims(
    training_request, chunk, plan
):
    slides = prepare_review(plan, collect_evidence([message([chunk])], training_request))
    review = GroundingReview(
        points=[
            PointReview(
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                point_id="0:0:0",
                supported=True,
                reason="Both options and protection preserved",
            ),
            PointReview(
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                point_id="0:0:1",
                supported=False,
                reason="Turns an optional method into a rule",
            ),
        ]
    )
    model = MagicMock()
    model.with_structured_output.return_value.invoke.return_value = review
    result = review_teaching_points(slides, model)
    model.with_structured_output.assert_called_once_with(
        GroundingReview, method="json_schema", strict=True
    )
    model.with_structured_output.return_value.invoke.assert_called_once()
    sent = model.with_structured_output.return_value.invoke.call_args.args[0]
    assert json.loads(sent[1][1])[0]["evidence"] == [chunk]
    assert "exceptions" in sent[0][1]
    filtered = remove_unsupported_points(plan, result)
    assert len(filtered.modules[0].slides[0].key_teaching_points) == 1
    assert "Always use a tray" in filtered.evidence_gaps[0]


def test_case_one_grain_shorthand_keeps_its_source_backed_context_and_outline(
    monkeypatch,
    training_request,
    chunk,
    plan,
    tmp_path,
):
    # Actual Case 1 wording and retrieved chunk 26's grain declaration.
    chunk["text"] = (
        "2 Declare the grain\nWrite an unambiguous one-sentence contract: each "
        "FactSalesLine row represents one product line on one completed sales order. "
        "An order containing multiple product lines contributes multiple rows. "
        "All dimensions and facts must be consistent with this declaration."
    )
    slide = plan.modules[0].slides[0]
    slide.title = "Grain as the boundary for facts vs dimensions"
    slide.key_teaching_points = [
        "Each FactSalesLine row represents one product line on one completed sales order; "
        "an order with multiple product lines contributes multiple rows.",
        "All dimensions and facts in the model must be consistent with the declared "
        "one-row-per-order-line grain.",
    ]
    plan.learning_objectives = ["Explain how the declared grain constrains facts and dimensions."]
    plan.evidence_gaps = []
    original = plan.model_copy(deep=True)
    evidence = collect_evidence([message([chunk])], training_request)
    review = GroundingReview(
        points=[
            PointReview(
                point_id=f"0:0:{i}",
                source_conditions=[chunk["text"]],
                missing_conditions=[],
                evidence_sufficient=True,
                supported=True,
                reason="The preceding declaration makes the shorthand's scope clear."
                if i
                else "Supported declaration.",
                context_point_ids=["0:0:0"] if i else [],
            )
            for i in range(2)
        ]
    )
    model = MagicMock(spec=ChatOpenAI, model_name="technical-mock", reasoning_effort=None)
    model.with_structured_output.return_value.invoke.return_value = review
    monkeypatch.setattr(
        training_agent, "generate_training_draft", MagicMock(return_value=(plan, evidence))
    )
    result = training_agent.design_training(
        training_request,
        MagicMock(),
        model,
        audit_path=tmp_path / "case-one.json",
    )
    assert result.modules[0].title == original.modules[0].title
    assert result.modules[0].estimated_duration_minutes == 10
    assert result.modules[0].slides[0].title == original.modules[0].slides[0].title
    assert (
        result.modules[0].slides[0].key_teaching_points
        == original.modules[0].slides[0].key_teaching_points
    )
    assert result.learning_objectives == original.learning_objectives
    assert result.evidence_gaps == []
    model.with_structured_output.return_value.invoke.assert_called_once()
    payload = json.loads(model.with_structured_output.return_value.invoke.call_args.args[0][1][1])
    assert [p["text"] for p in payload[0]["points"]] == slide.key_teaching_points
    assert payload[0]["evidence"] == [chunk]
    audit = json.loads((tmp_path / "case-one.json").read_text())
    assert audit["revision_attempts"] == 0
    assert audit["final_review"]["points"][1]["context_point_ids"] == ["0:0:0"]


@pytest.mark.parametrize(
    "change",
    [
        {"supported": False},
        {"evidence_sufficient": False},
        {"missing_conditions": ["Missing scope"]},
    ],
)
def test_failed_qualifier_cannot_leave_dependent_shorthand_behind(
    training_request, chunk, plan, change
):
    plan.modules[0].slides[0].key_teaching_points = [
        "Required qualifying context.",
        "Dependent shorthand.",
        "Further dependent shorthand.",
        "Independent supported instruction.",
    ]
    slides = prepare_review(plan, collect_evidence([message([chunk])], training_request))
    decisions = [
        PointReview(
            point_id=f"0:0:{i}",
            source_conditions=[chunk["text"]],
            missing_conditions=[],
            evidence_sufficient=True,
            supported=True,
            reason="Source-supported in context.",
            context_point_ids=[f"0:0:{i - 1}"] if i in {1, 2} else [],
        )
        for i in range(4)
    ]
    decisions[0] = decisions[0].model_copy(update=change)
    review = GroundingReview(points=decisions)
    assert set(collect_revision_feedback(slides, review)) == {"0:0:0", "0:0:1", "0:0:2"}
    retained = remove_unsupported_points(plan, review)
    assert retained.modules[0].slides[0].key_teaching_points == [
        "Independent supported instruction."
    ]
    assert any("Required teaching context did not pass" in gap for gap in retained.evidence_gaps)


@pytest.mark.parametrize("reference", ["unknown", "0:0:0", "0:1:0"])
def test_context_references_must_be_other_points_on_the_same_slide(
    training_request,
    chunk,
    plan,
    reference,
):
    plan.modules[0].slides.append(plan.modules[0].slides[0].model_copy(deep=True))
    slides = prepare_review(plan, collect_evidence([message([chunk])], training_request))
    review = GroundingReview(
        points=[
            PointReview(
                point_id=f"0:{si}:{pi}",
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                supported=True,
                reason="Supported.",
                context_point_ids=[reference] if (si, pi) == (0, 0) else [],
            )
            for si in range(2)
            for pi in range(2)
        ]
    )
    model = MagicMock()
    model.with_structured_output.return_value.invoke.return_value = review
    with pytest.raises(ValueError, match="same slide"):
        review_teaching_points(slides, model)


def test_missing_evidence_skips_llm_and_cannot_produce_fabricated_plan(plan):
    slides = prepare_review(plan, {})
    model = MagicMock()
    review = review_teaching_points(slides, model)
    model.with_structured_output.assert_not_called()
    with pytest.raises(ValueError, match="No supported training plan"):
        remove_unsupported_points(plan, review)


@pytest.mark.parametrize("ids", [[], ["0:0:0"], ["0:0:0", "0:0:0"], ["0:0:0", "unknown"]])
def test_incomplete_duplicate_or_unknown_verification_is_rejected(
    training_request, chunk, plan, ids
):
    slides = prepare_review(plan, collect_evidence([message([chunk])], training_request))
    model = MagicMock()
    model.with_structured_output.return_value.invoke.return_value = GroundingReview(
        points=[
            PointReview(
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                point_id=key,
                supported=True,
                reason="Technical",
            )
            for key in ids
        ]
    )
    with pytest.raises(ValueError, match="decisions do not match"):
        review_teaching_points(slides, model)


def test_official_middleware_allows_six_calls_and_blocks_seventh():
    middleware = ToolCallLimitMiddleware(
        tool_name="retrieve_training_evidence", run_limit=6, exit_behavior="error"
    )
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_training_evidence",
                        "args": {"query": "technical"},
                        "id": "call",
                    }
                ],
            )
        ],
        "run_tool_call_count": {},
        "thread_tool_call_count": {},
    }
    for count in range(6):
        update = middleware.after_model(state, MagicMock())
        state.update(update)
        assert state["run_tool_call_count"]["retrieve_training_evidence"] == count + 1
    with pytest.raises(ToolCallLimitExceededError):
        middleware.after_model(state, MagicMock())
    fresh = {**state, "run_tool_call_count": {}}
    assert middleware.after_model(fresh, MagicMock())["run_tool_call_count"] == {
        "retrieve_training_evidence": 1
    }


def test_limit_violation_returns_explicit_error_without_verifier(monkeypatch, training_request):
    agent = MagicMock()
    agent.invoke.side_effect = ToolCallLimitExceededError(
        thread_count=7,
        run_count=7,
        thread_limit=None,
        run_limit=6,
        tool_name="retrieve_training_evidence",
    )
    monkeypatch.setattr(training_agent, "create_training_agent", MagicMock(return_value=agent))
    model = MagicMock()
    with pytest.raises(ValueError, match="exceeded six retrieval calls"):
        training_agent.design_training(training_request, MagicMock(), model)
    model.with_structured_output.assert_not_called()


def test_full_workflow_keeps_evidence_scoped_to_current_request(
    monkeypatch, training_request, chunk, plan, tmp_path
):
    agent = MagicMock()
    agent.invoke.side_effect = [
        {"structured_response": plan, "messages": [message([chunk])]},
        {"structured_response": plan, "messages": []},
    ]
    monkeypatch.setattr(training_agent, "create_training_agent", MagicMock(return_value=agent))
    model = MagicMock()
    model.with_structured_output.return_value.invoke.return_value = GroundingReview(
        points=[
            PointReview(
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                point_id="0:0:0",
                supported=True,
                reason="Evidence supports both options",
            ),
            PointReview(
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                point_id="0:0:1",
                supported=False,
                reason="Misrepresents optional method",
            ),
        ]
    )
    model.model_name = "technical-mock"
    model.reasoning_effort = None
    revision = MagicMock(return_value=plan.model_copy(deep=True))
    monkeypatch.setattr(training_agent, "propose_training_revision", revision)
    audit_path = tmp_path / "audit.json"
    result = training_agent.design_training(
        training_request, MagicMock(), model, audit_path=audit_path
    )
    assert result.modules[0].slides[0].citations[0].source_item_refs == ["#/texts/1"]
    assert len(result.modules[0].slides[0].key_teaching_points) == 1
    assert len(plan.modules[0].slides[0].key_teaching_points) == 2
    with pytest.raises(ValueError, match="No supported training plan"):
        training_agent.design_training(training_request, MagicMock(), model, audit_path=audit_path)
    assert model.with_structured_output.return_value.invoke.call_count == 2
    revision.assert_called_once()
    assert json.loads(audit_path.read_text())["evidence"] == []


def test_verifier_refusal_is_not_accepted(training_request, chunk, plan):
    slides = prepare_review(plan, collect_evidence([message([chunk])], training_request))
    model = MagicMock()
    model.with_structured_output.return_value.invoke.return_value = None
    with pytest.raises(ValueError, match="validated GroundingReview"):
        review_teaching_points(slides, model)


def test_source_metadata_is_not_invented_when_unavailable(training_request, chunk, plan):
    minimal = {
        field: chunk[field] for field in ("source_id", "edition", "pdf_sha256", "chunk_id", "text")
    }
    prepare_review(plan, collect_evidence([message([minimal])], training_request))
    citation = plan.modules[0].slides[0].citations[0]
    assert citation.url is None
    assert citation.source_pages is None
    assert citation.section_headings == []
    assert citation.source_item_refs == []


def test_missing_tool_artifact_fails_explicitly(training_request):
    with pytest.raises(ValueError, match="evidence artifact"):
        collect_evidence([message([]).model_copy(update={"artifact": None})], training_request)


def test_empty_outlines_are_removed_without_rewriting_supported_points(
    training_request, chunk, plan
):
    prepare_review(plan, collect_evidence([message([chunk])], training_request))
    module = plan.modules[0]
    module.slides.append(module.slides[0].model_copy(deep=True))
    review = GroundingReview(
        points=[
            PointReview(
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                point_id="0:0:0",
                supported=True,
                reason="Supported",
            ),
            PointReview(
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                point_id="0:0:1",
                supported=False,
                reason="Unsupported qualification",
            ),
            PointReview(
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                point_id="0:1:0",
                supported=False,
                reason="Not supported",
            ),
            PointReview(
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                point_id="0:1:1",
                supported=False,
                reason="Not supported",
            ),
        ]
    )
    original_point = module.slides[0].key_teaching_points[0]
    result = remove_unsupported_points(plan, review)
    assert len(result.modules[0].slides) == 1
    assert result.modules[0].slides[0].key_teaching_points == [original_point]
    assert len(result.evidence_gaps) == 3


@pytest.mark.parametrize(
    "evidence_sufficient,missing_conditions",
    [(False, []), (True, ["The approval excludes a specified equipment category."])],
)
def test_reported_evidence_gaps_override_a_positive_model_verdict(
    training_request, chunk, plan, evidence_sufficient, missing_conditions
):
    prepare_review(plan, collect_evidence([message([chunk])], training_request))
    review = GroundingReview(
        points=[
            PointReview(
                point_id="0:0:0",
                source_conditions=["Protect exposed parts from dust."],
                missing_conditions=[],
                evidence_sufficient=True,
                supported=True,
                reason="Preserved",
            ),
            PointReview(
                point_id="0:0:1",
                source_conditions=["Use one or more methods: a tray or a rack."],
                missing_conditions=missing_conditions,
                evidence_sufficient=evidence_sufficient,
                supported=True,
                reason="Required context is unavailable or missing from the point",
            ),
        ]
    )
    result = remove_unsupported_points(plan, review)
    assert len(result.modules[0].slides[0].key_teaching_points) == 1
    assert "Required context is unavailable" in result.evidence_gaps[0]
    if not evidence_sufficient:
        assert "Insufficient supporting evidence" in result.evidence_gaps[0]
    for condition in missing_conditions:
        assert condition in result.evidence_gaps[0]


def test_supporting_excerpts_reach_verifier_without_truncation(training_request, chunk, plan):
    text = "Use a tray. " * 300 + "Except for sealed equipment; see external procedure X."
    evidence = collect_evidence([message([{**chunk, "text": text}])], training_request)
    slides = prepare_review(plan, evidence)
    model = MagicMock()
    model.with_structured_output.return_value.invoke.return_value = GroundingReview(
        points=[
            PointReview(
                point_id=f"0:0:{index}",
                source_conditions=["Except for sealed equipment"],
                missing_conditions=["External procedure X is not supplied"],
                evidence_sufficient=False,
                supported=False,
                reason="Incomplete evidence",
            )
            for index in range(2)
        ]
    )
    review_teaching_points(slides, model)
    sent = model.with_structured_output.return_value.invoke.call_args.args[0]
    assert json.loads(sent[1][1])[0]["evidence"][0]["text"] == text


def test_older_verdicts_without_completeness_checks_are_invalid():
    with pytest.raises(ValidationError):
        PointReview.model_validate(
            {"point_id": "0:0:0", "supported": True, "reason": "Broadly true"}
        )


def test_verification_preserves_ordered_same_slide_context_and_source_safeguards(
    training_request,
    chunk,
    plan,
):
    slides = prepare_review(plan, collect_evidence([message([chunk])], training_request))
    model = MagicMock()
    model.with_structured_output.return_value.invoke.return_value = GroundingReview(
        points=[
            PointReview(
                point_id=f"0:0:{index}",
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                supported=True,
                reason="Technical fixture",
            )
            for index in range(2)
        ]
    )
    review_teaching_points(slides, model)
    sent = model.with_structured_output.return_value.invoke.call_args.args[0]
    entries = json.loads(sent[1][1])
    assert len(entries) == 1
    assert entries[0]["evidence"] == [chunk]
    assert entries[0]["points"] == [
        {"point_id": f"0:0:{i}", "text": text}
        for i, text in enumerate(plan.modules[0].slides[0].key_teaching_points)
    ]
    assert "NEVER independent source evidence" in sent[0][1]
    assert "explicit universal claim" in sent[0][1]
    assert "Do not borrow context from other slides" in sent[0][1]
