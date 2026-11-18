"""Test core agent wiring with technical fixtures and mocked model execution."""

import json
from unittest.mock import MagicMock

import pytest
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, HumanMessage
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
from trainly.training_validation import GroundingReview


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
        top_k=5,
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
    assert result.learning_objectives == ["Explain: Review the supplied procedure."]
    assert finish.call_args.args[0] is not plan
    create.assert_called_once_with(training_request, store, model)
    agent.invoke.assert_called_once()
    message = agent.invoke.call_args.args[0]["messages"][0]
    assert message["role"] == "user"
    assert json.loads(message["content"]) == training_request.model_dump()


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
def test_real_agent_execution_enforces_limit_and_resets_per_request(
    monkeypatch, training_request, calls_per_turn, executed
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
                                "args": {"query": "Technical evidence?"},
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
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    model = ChatOpenAI(model="gpt-5-mini-2025-08-07", api_key="technical-test-key-not-real")
    agent = training_agent.create_training_agent(training_request, MagicMock(), model)
    for run in range(2):
        with pytest.raises(ToolCallLimitExceededError):
            agent.invoke({"messages": [{"role": "user", "content": "Technical request"}]})
        assert retrieve.call_count == executed * (run + 1)
    assert len(turns) == (6 // calls_per_turn + 1) * 2


def test_removed_content_resets_timing_and_removes_stale_objectives(training_request, plan):
    original = plan.model_copy(deep=True)
    original.modules[0].slides[0].key_teaching_points.append("Unsupported fixture instruction.")
    original.learning_objectives.append("Perform the unsupported instruction.")
    result = training_agent.finalize_training_plan(original, plan, training_request)
    assert result.learning_objectives == ["Explain: Review the supplied procedure."]
    assert result.modules[0].estimated_duration_minutes is None
    assert result.modules[0].title == "Module 1"
    assert result.modules[0].slides[0].title == "Source guidance 1"
    assert result.overview.startswith("Incomplete draft:")
    assert any("re-estimation" in gap for gap in result.evidence_gaps)
    assert original.modules[0].estimated_duration_minutes == 10
    assert plan.modules[0].estimated_duration_minutes == 10
    assert result.modules[0].slides[0].citations == plan.modules[0].slides[0].citations


def test_unchanged_content_preserves_estimates_and_aligns_objectives(training_request, plan):
    plan.evidence_gaps = []
    result = training_agent.finalize_training_plan(plan, plan, training_request)
    assert result.modules[0].estimated_duration_minutes == 10
    assert result.modules[0].title == plan.modules[0].title
    assert result.modules[0].slides[0].title == plan.modules[0].slides[0].title
    assert result.learning_objectives == ["Explain: Review the supplied procedure."]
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


def test_changed_wording_invalidates_timing_even_when_no_points_are_removed(training_request, plan):
    revised = plan.model_copy(deep=True)
    revised.modules[0].slides[0].key_teaching_points[0] = (
        "Review the procedure including its conditions."
    )
    result = training_agent.finalize_training_plan(plan, revised, training_request)
    assert result.modules[0].estimated_duration_minutes is None
    assert result.overview.startswith("Incomplete draft:")
    assert result.learning_objectives == ["Explain: Review the procedure including its conditions."]
