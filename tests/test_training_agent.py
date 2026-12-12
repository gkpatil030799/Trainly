"""Test core agent wiring with technical fixtures and mocked model execution."""

import json
from unittest.mock import MagicMock

import pytest
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, messages_from_dict
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI

from trainly import training_agent, training_tools
from trainly.training_design import (
    SlideOutline,
    SourceVersion,
    TrainingModule,
    TrainingPlan,
    TrainingRequest,
)
from trainly.training_evaluation import (
    ExecutionTrace,
    audit_fingerprint,
    index_evidence,
    retrieval_efficiency,
)
from trainly.training_validation import GroundingReview, source_citation


@pytest.fixture
def training_request():
    return TrainingRequest(
        topic="Technical fixture preparation",
        target_audience="Technical staff",
        duration_minutes=10,
        selected_sources=[
            SourceVersion(source_id="technical", edition="revision-a", pdf_sha256="a" * 64)
        ],
    )


@pytest.fixture
def plan():
    return TrainingPlan(
        title="Technical preparation draft",
        overview="Draft for human review.",
        learning_objectives=["Identify the preparation steps."],
        modules=[
            TrainingModule(
                title="Preparation",
                estimated_duration_minutes=10,
                slides=[
                    SlideOutline(
                        title="Preparation outline",
                        key_teaching_points=["Review the supplied procedure."],
                    )
                ],
            )
        ],
        evidence_gaps=["No technical inspection procedure was supplied."],
    )


def test_agent_uses_official_factory_existing_tool_and_training_plan_schema(
    monkeypatch, training_request
):
    build = MagicMock()
    monkeypatch.setattr(training_agent, "create_agent", build)
    chunk = {
        **training_request.selected_sources[0].model_dump(),
        "chunk_id": "technical:1",
        "text": "Technical evidence.",
        "source_pages": [2],
    }
    retrieve = MagicMock(return_value=[chunk])
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    store, model = (
        MagicMock(),
        MagicMock(spec=ChatOpenAI, model_name="technical-mock", reasoning_effort=None),
    )
    assert (
        training_agent.create_training_agent(training_request, store, model) is build.return_value
    )
    build.assert_called_once()
    arguments = build.call_args.kwargs
    assert arguments["model"] is model
    assert arguments["system_prompt"] == training_agent.SYSTEM_PROMPT
    assert isinstance(arguments["response_format"], ToolStrategy)
    assert arguments["response_format"].schema is TrainingPlan
    limits = arguments["middleware"]
    assert len(limits) == 1
    assert isinstance(limits[0], ToolCallLimitMiddleware)
    assert limits[0].tool_name == "retrieve_training_evidence"
    assert limits[0].run_limit == 6
    assert limits[0].exit_behavior == "error"
    assert len(arguments["tools"]) == 1
    search = arguments["tools"][0]
    assert search.invoke({"query": "Preparation evidence?"}) == [chunk]
    retrieve.assert_called_once_with(
        "Preparation evidence?",
        store,
        top_k=12,
        source_versions=[training_request.selected_sources[0].model_dump()],
    )


def test_design_invokes_agent_once_with_request_and_returns_validated_plan(
    monkeypatch, training_request, plan
):
    agent = MagicMock()
    agent.invoke.return_value = {"structured_response": plan}
    create = MagicMock(return_value=agent)
    monkeypatch.setattr(training_agent, "create_training_agent", create)
    store, model = (
        MagicMock(),
        MagicMock(spec=ChatOpenAI, model_name="technical-mock", reasoning_effort=None),
    )
    finish = MagicMock(return_value=plan)
    monkeypatch.setattr(training_agent, "remove_unsupported_points", finish)
    monkeypatch.setattr(
        training_agent, "review_teaching_points", MagicMock(return_value=GroundingReview(points=[]))
    )
    monkeypatch.setattr(training_agent, "save_training_audit", MagicMock())
    result = training_agent.design_training(training_request, store, model)
    assert result is not plan
    assert result.learning_objectives == plan.learning_objectives
    assert finish.call_args.args[0] is not plan
    create.assert_called_once_with(training_request, store, model)
    agent.invoke.assert_called_once()
    message = agent.invoke.call_args.args[0]["messages"][0]
    assert message["role"] == "user"
    assert json.loads(message["content"]) == training_request.model_dump(exclude_none=True)


@pytest.mark.parametrize(
    "response", [{}, {"structured_response": None}, {"structured_response": {}}]
)
def test_missing_or_unvalidated_output_is_not_accepted(monkeypatch, training_request, response):
    agent = MagicMock()
    agent.invoke.return_value = response
    monkeypatch.setattr(training_agent, "create_training_agent", MagicMock(return_value=agent))
    with pytest.raises(ValueError, match="validated TrainingPlan"):
        training_agent.design_training(training_request, MagicMock(), MagicMock())


def test_framework_or_provider_errors_propagate(monkeypatch, training_request):
    agent = MagicMock()
    agent.invoke.side_effect = RuntimeError("Provider unavailable")
    monkeypatch.setattr(training_agent, "create_training_agent", MagicMock(return_value=agent))
    with pytest.raises(RuntimeError, match="Provider unavailable"):
        training_agent.design_training(training_request, MagicMock(), MagicMock())


def test_real_langchain_factory_compiles_existing_schemas_without_api_calls(training_request, plan):
    model = ChatOpenAI(
        model="gpt-5-mini-2025-08-07", api_key="technical-test-key-not-real", reasoning_effort="low"
    )
    agent = training_agent.create_training_agent(training_request, MagicMock(), model)
    assert agent.get_input_schema().model_validate(
        {"messages": [HumanMessage(content="Technical")]}
    )
    assert agent.get_output_schema().model_validate({"messages": [], "structured_response": plan})


@pytest.mark.parametrize("calls_per_turn,executed", [(1, 6), (2, 6), (7, 0)])
@pytest.mark.parametrize("mode", ["search", "continuation"])
def test_real_agent_execution_enforces_limit_and_resets_per_request(
    monkeypatch, training_request, calls_per_turn, executed, mode
):
    turns = []

    def generate(self, messages, **kwargs):
        turns.append(messages)
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "retrieve_training_evidence",
                                "args": {"query": "Technical evidence?"}
                                if mode == "search"
                                else {
                                    "continue_from": {
                                        **training_request.selected_sources[0].model_dump(),
                                        "chunk_id": "technical-anchor",
                                    }
                                },
                                "id": f"call-{len(turns)}-{index}",
                            }
                            for index in range(calls_per_turn)
                        ],
                    )
                )
            ]
        )

    monkeypatch.setattr(ChatOpenAI, "_generate", generate)
    retrieve = MagicMock(return_value=[])
    monkeypatch.setattr(
        training_tools,
        "retrieve_chunks" if mode == "search" else "retrieve_following_chunks",
        retrieve,
    )
    model = ChatOpenAI(model="gpt-5-mini-2025-08-07", api_key="technical-test-key-not-real")
    agent = training_agent.create_training_agent(training_request, MagicMock(), model)
    for run in range(2):
        with pytest.raises(ToolCallLimitExceededError):
            agent.invoke({"messages": [{"role": "user", "content": "Technical request"}]})
        assert retrieve.call_count == executed * (run + 1)
    assert len(turns) == (6 // calls_per_turn + 1) * 2


@pytest.fixture
def traced_agent(monkeypatch, training_request, plan):
    """Run the real agent/tool callbacks with only the external services replaced."""
    chunk = {
        **training_request.selected_sources[0].model_dump(),
        "chunk_id": "technical:1",
        "text": "Review the supplied procedure.",
        "source_pages": [2],
    }
    plan.modules[0].slides[0].citations = [source_citation(chunk)]

    def generate(self, messages, **kwargs):
        turn = sum(isinstance(m, AIMessage) for m in messages)
        call = (
            {
                "name": "retrieve_training_evidence",
                "args": {"query": "Technical evidence?"},
                "id": f"call-{turn}",
            }
            if turn < 2
            else {"name": "TrainingPlan", "args": plan.model_dump(), "id": "plan"}
        )
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))]
        )

    monkeypatch.setattr(ChatOpenAI, "_generate", generate)
    retrieve = MagicMock(return_value=[chunk])
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    review = GroundingReview.model_validate(
        {
            "points": [
                {
                    "point_id": "0:0:0",
                    "source_conditions": [chunk["text"]],
                    "missing_conditions": [],
                    "evidence_sufficient": True,
                    "supported": True,
                    "reason": "Fixture matches evidence.",
                }
            ]
        }
    )
    monkeypatch.setattr(training_agent, "review_teaching_points", MagicMock(return_value=review))
    model = ChatOpenAI(model="gpt-5-mini-2025-08-07", api_key="technical-test-key-not-real")
    return model, retrieve


def test_real_execution_optional_trace_and_disabled_output_match(
    monkeypatch,
    training_request,
    traced_agent,
    tmp_path,
):
    model, retrieve = traced_agent
    monkeypatch.setattr("httpx.Client.send", MagicMock(side_effect=AssertionError("No network")))
    normal_path = tmp_path / "normal.json"
    normal = training_agent.design_training(
        training_request, MagicMock(), model, audit_path=normal_path
    )
    assert list(tmp_path.iterdir()) == [normal_path]
    for run in range(2):
        audit_path, trace_path = tmp_path / f"audit-{run}.json", tmp_path / f"trace-{run}.json"
        captured = training_agent.design_training(
            training_request,
            MagicMock(),
            model,
            audit_path=audit_path,
            trace_path=trace_path,
        )
        assert captured == normal
        audit = json.loads(audit_path.read_text())
        trace = ExecutionTrace.model_validate_json(trace_path.read_text())
        assert trace.audit_sha256 == audit_fingerprint(audit)
        assert trace.complete is True
        assert trace.started_tool_call_ids == ["call-0", "call-1"]
        messages = messages_from_dict(trace.messages)
        responses = [
            m
            for m in messages
            if isinstance(m, ToolMessage) and m.name == "retrieve_training_evidence"
        ]
        assert [m.tool_call_id for m in responses] == ["call-0", "call-1"]
        assert all(m.artifact == audit["evidence"] for m in responses)
        metrics = retrieval_efficiency(
            trace,
            audit_fingerprint(audit),
            training_request,
            index_evidence(audit["evidence"], training_request),
        )
        assert metrics["retrieval_calls"] == metrics["retrieval_call_requests"] == 2
        assert metrics["duplicate_query_count"] == metrics["repeated_result_occurrences"] == 1
        assert metrics["status"] == "observed"
    assert retrieve.call_count == 6


@pytest.mark.parametrize("successful_calls", [0, 1])
def test_failed_real_tool_execution_retains_partial_trace(
    training_request,
    traced_agent,
    tmp_path,
    successful_calls,
):
    model, retrieve = traced_agent
    retrieve.side_effect = [retrieve.return_value] * successful_calls + [
        RuntimeError("Fixture retrieval unavailable")
    ]
    audit_path, trace_path = tmp_path / "failed-audit.json", tmp_path / "failed-trace.json"
    with pytest.raises(RuntimeError, match="Fixture retrieval unavailable"):
        training_agent.design_training(
            training_request, MagicMock(), model, audit_path=audit_path, trace_path=trace_path
        )
    audit = json.loads(audit_path.read_text())
    trace = ExecutionTrace.model_validate_json(trace_path.read_text())
    assert trace.complete is False
    assert trace.audit_sha256 == audit_fingerprint(audit)
    assert trace.started_tool_call_ids == [f"call-{i}" for i in range(successful_calls + 1)]
    failed_id = f"call-{successful_calls}"
    assert trace.tool_errors == [{"tool_call_id": failed_id, "error_type": "RuntimeError"}]
    assert audit["run_status"] == "failed"
    assert "final_plan" not in audit
    responses = [m for m in messages_from_dict(trace.messages) if isinstance(m, ToolMessage)]
    assert len(responses) == successful_calls
    assert audit["evidence"] == (retrieve.return_value if successful_calls else [])
    result = retrieval_efficiency(
        trace,
        audit_fingerprint(audit),
        training_request,
        index_evidence(audit["evidence"], training_request),
    )
    assert result["status"] == "unassessable"
    assert result["observed_retrieval_calls"] == successful_calls + 1
    assert result["failed_tool_call_ids"] == [failed_id]
    assert result["unanswered_tool_call_ids"] == []


def test_unexecuted_real_tool_requests_are_not_counted_as_executions(
    monkeypatch,
    training_request,
    tmp_path,
):
    def generate(self, messages, **kwargs):
        calls = [
            {
                "name": "retrieve_training_evidence",
                "args": {"query": "Technical?"},
                "id": f"call-{i}",
            }
            for i in range(7)
        ]
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="", tool_calls=calls))]
        )

    monkeypatch.setattr(ChatOpenAI, "_generate", generate)
    retrieve = MagicMock()
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    model = ChatOpenAI(model="gpt-5-mini-2025-08-07", api_key="technical-test-key-not-real")
    audit_path, trace_path = tmp_path / "audit.json", tmp_path / "trace.json"
    with pytest.raises(ValueError, match="exceeded six retrieval calls"):
        training_agent.design_training(
            training_request, MagicMock(), model, audit_path=audit_path, trace_path=trace_path
        )
    retrieve.assert_not_called()
    audit = json.loads(audit_path.read_text())
    trace = ExecutionTrace.model_validate_json(trace_path.read_text())
    result = retrieval_efficiency(trace, audit_fingerprint(audit), training_request, {})
    assert trace.complete is False
    assert result["retrieval_call_requests"] == 7
    assert result["observed_retrieval_calls"] == 0
    assert len(result["unanswered_tool_call_ids"]) == len(result["unstarted_tool_call_ids"]) == 7
    assert result["retrieval_calls"] is result["within_six_call_limit"] is None


@pytest.mark.parametrize("collision", ["same_path", "existing_audit", "existing_trace"])
def test_trace_capture_preserves_existing_artifacts(training_request, tmp_path, collision):
    audit_path, trace_path = tmp_path / "audit.json", tmp_path / "trace.json"
    if collision == "same_path":
        trace_path = audit_path
    existing = audit_path if collision == "existing_audit" else trace_path
    if collision != "same_path":
        existing.write_text("Preserve this artifact")
    with pytest.raises(ValueError, match="distinct, unused"):
        training_agent.design_training(
            training_request, MagicMock(), MagicMock(), audit_path=audit_path, trace_path=trace_path
        )
    if collision != "same_path":
        assert existing.read_text() == "Preserve this artifact"


def test_removed_content_flags_coverage_and_timing_without_discarding_outline(
    training_request, plan
):
    original = plan.model_copy(deep=True)
    original.modules[0].slides[0].key_teaching_points.append("Unsupported fixture instruction.")
    result = training_agent.finalize_training_plan(original, plan, training_request)
    assert result.learning_objectives == original.learning_objectives
    assert result.modules[0].estimated_duration_minutes is None
    assert result.modules[0].title == original.modules[0].title
    assert result.modules[0].slides[0].title == original.modules[0].slides[0].title
    assert result.overview.startswith("Incomplete draft:")
    assert any("re-estimation" in gap for gap in result.evidence_gaps)
    assert any("learning objectives" in gap and "review" in gap for gap in result.evidence_gaps)
    assert original.modules[0].estimated_duration_minutes == 10
    assert plan.modules[0].estimated_duration_minutes == 10
    assert result.modules[0].slides[0].citations == plan.modules[0].slides[0].citations


def test_unchanged_content_preserves_estimates_and_original_objectives(training_request, plan):
    plan.evidence_gaps = []
    result = training_agent.finalize_training_plan(plan, plan, training_request)
    assert result.modules[0].estimated_duration_minutes == 10
    assert result.modules[0].title == plan.modules[0].title
    assert result.modules[0].slides[0].title == plan.modules[0].slides[0].title
    assert result.learning_objectives == plan.learning_objectives
    assert result.overview.startswith("Draft for human review:")
    assert result.evidence_gaps == []


@pytest.mark.parametrize("duration", [None, 8, 12])
def test_missing_or_mismatched_timing_is_flagged_without_padding(training_request, plan, duration):
    plan.evidence_gaps = []
    plan.modules[0].estimated_duration_minutes = duration
    result = training_agent.finalize_training_plan(plan, plan, training_request)
    assert result.modules[0].estimated_duration_minutes == duration
    assert result.overview.startswith("Incomplete draft:")
    assert any("duration" in gap or "minutes" in gap for gap in result.evidence_gaps)


def test_research_instructions_require_targeted_followup_and_slide_specific_evidence():
    prompt = training_agent.SYSTEM_PROMPT
    assert "targeted follow-up searches" in prompt
    assert "Inspect the first results" in prompt
    assert "Evidence\ncited on a different slide is not available" in prompt
    assert "never" in prompt.lower()
    assert "SIX retrieval calls" in prompt
    assert "Keep jointly required steps together" in prompt
    assert "do not spend" in prompt
    assert "unresolved reference numbers is not self-contained" in prompt
    assert "continue_from" in prompt
    assert "not proof that every item was retrieved" in prompt


def test_changed_wording_preserves_estimate_but_requires_timing_review(training_request, plan):
    revised = plan.model_copy(deep=True)
    revised.modules[0].slides[0].key_teaching_points[0] = (
        "Review the procedure including its conditions."
    )
    result = training_agent.finalize_training_plan(plan, revised, training_request)
    assert result.modules[0].estimated_duration_minutes == 10
    assert result.overview.startswith("Incomplete draft:")
    assert result.learning_objectives == plan.learning_objectives
    assert any("review its retained duration estimate" in gap for gap in result.evidence_gaps)


def test_whitespace_edits_do_not_change_timing_or_outline(training_request, plan):
    plan.evidence_gaps = []
    revised = plan.model_copy(deep=True)
    revised.modules[0].slides[0].key_teaching_points[0] = "Review  the supplied\nprocedure."
    result = training_agent.finalize_training_plan(plan, revised, training_request)
    assert result.modules[0].estimated_duration_minutes == 10
    assert result.learning_objectives == plan.learning_objectives
    assert result.evidence_gaps == []


def test_removing_content_keeps_unaffected_module_estimates(training_request, plan):
    plan.evidence_gaps = []
    plan.modules[0].estimated_duration_minutes = 6
    other = plan.modules[0].model_copy(deep=True)
    other.title = "Inspection"
    other.estimated_duration_minutes = 4
    other.slides[0].key_teaching_points = ["Inspect the fixture."]
    plan.modules.append(other)
    plan.modules[0].slides[0].key_teaching_points.append("Unsupported instruction.")
    verified = plan.model_copy(deep=True)
    verified.modules[0].slides[0].key_teaching_points.pop()
    result = training_agent.finalize_training_plan(plan, verified, training_request)
    assert [m.estimated_duration_minutes for m in result.modules] == [None, 4]
    assert [m.title for m in result.modules] == [m.title for m in plan.modules]


@pytest.mark.parametrize(
    "instructions", [None, "Focus on practical examples.\nKeep the training beginner-friendly."]
)
def test_training_design_receives_optional_instructions_as_request_data(
    training_request, plan, monkeypatch, instructions
):
    request = TrainingRequest.model_validate(
        {**training_request.model_dump(), "additional_instructions": instructions}
    )
    agent = MagicMock()
    agent.invoke.return_value = {"structured_response": plan, "messages": []}
    monkeypatch.setattr(training_agent, "create_training_agent", MagicMock(return_value=agent))
    training_agent.generate_training_draft(request, MagicMock(), MagicMock())
    agent.invoke.assert_called_once()
    payload = json.loads(agent.invoke.call_args.args[0]["messages"][0]["content"])
    assert payload == request.model_dump(exclude_none=True)
    if instructions:
        assert payload["additional_instructions"] == instructions
        assert instructions not in training_agent.SYSTEM_PROMPT
    assert "cannot override source" in training_agent.SYSTEM_PROMPT
    assert "Practical examples require retrieved support" in training_agent.SYSTEM_PROMPT
