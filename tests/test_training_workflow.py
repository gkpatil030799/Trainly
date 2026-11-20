"""Execute the real LangGraph runtime without external provider calls."""

from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI
from langchain_postgres import PGVectorStore
from langgraph.graph import END, START
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from pydantic import ValidationError

from trainly import knowledge_base_documents, training_agent, training_workflow
from trainly.config import SourceDocument
from trainly.knowledge_base_documents import (
    assign_document_to_knowledge_base,
    list_documents_for_knowledge_base,
)
from trainly.knowledge_bases import create_knowledge_base
from trainly.training_design import (
    SlideOutline,
    SourceCitation,
    SourceVersion,
    TrainingModule,
    TrainingPlan,
    TrainingRequest,
)
from trainly.training_validation import GroundingReview, PointReview
from trainly.training_workflow import (
    TrainingContext,
    build_training_workflow,
    training_design_node,
)
from trainly.versioning import record_version


@pytest.fixture
def request_and_plan():
    version = SourceVersion(source_id="technical-guide", edition="1", pdf_sha256="a" * 64)
    request = TrainingRequest(
        topic="Technical preparation",
        target_audience="New technicians",
        duration_minutes=10,
        selected_sources=[version],
    )
    plan = TrainingPlan(
        title="Technical preparation draft",
        overview="Draft for human review.",
        learning_objectives=["Review the supplied procedure."],
        modules=[
            TrainingModule(
                title="Preparation",
                estimated_duration_minutes=10,
                slides=[
                    SlideOutline(
                        title="Preparation steps",
                        key_teaching_points=["Review the supplied procedure."],
                        citations=[
                            SourceCitation(
                                **version.model_dump(), chunk_id="technical:1", source_pages=[1]
                            )
                        ],
                    )
                ],
            )
        ],
        evidence_gaps=["No maintenance guidance was supplied."],
    )
    return request, plan


@pytest.fixture
def dependencies():
    return TrainingContext(store=MagicMock(spec=PGVectorStore), model=MagicMock(spec=ChatOpenAI))


def test_graph_compiles_with_only_the_training_node_and_required_edges():
    workflow = build_training_workflow()
    assert isinstance(workflow, CompiledStateGraph)
    graph = workflow.get_graph()
    assert set(graph.nodes) == {START, "training_design", END}
    assert {(edge.source, edge.target) for edge in graph.edges} == {
        (START, "training_design"),
        ("training_design", END),
    }
    assert workflow.checkpointer is None


def test_node_reuses_agent_and_returns_request_and_plan_updates(
    request_and_plan, dependencies, monkeypatch
):
    request, plan = request_and_plan
    agent = MagicMock(return_value=plan)
    monkeypatch.setattr(training_workflow, "design_training", agent)
    state = {"training_request": request}

    result = training_design_node(state, Runtime(context=dependencies))

    assert result == {"training_request": request, "training_plan": plan}
    assert "training_plan" not in state
    assert result["training_plan"] is plan
    agent.assert_called_once_with(request, dependencies.store, dependencies.model)


def test_graph_executes_existing_entry_point_and_preserves_models(
    request_and_plan, dependencies, monkeypatch
):
    request, plan = request_and_plan
    before = request.model_dump()
    agent = MagicMock(return_value=plan)
    monkeypatch.setattr(training_workflow, "design_training", agent)
    resolver = MagicMock(side_effect=AssertionError("Legacy requests must not resolve a KB"))
    monkeypatch.setattr(training_workflow, "resolve_knowledge_base_sources", resolver)

    result = build_training_workflow().invoke({"training_request": request}, context=dependencies)

    assert set(result) == {"training_request", "training_plan"}
    assert result["training_request"] is request
    assert result["training_plan"] is plan
    assert result["training_plan"].model_dump() == plan.model_dump()
    assert request.model_dump() == before
    agent.assert_called_once_with(request, dependencies.store, dependencies.model)
    resolver.assert_not_called()


def test_agent_failure_propagates_without_retry_or_placeholder(
    request_and_plan, dependencies, monkeypatch
):
    request, _ = request_and_plan
    failure = RuntimeError("Technical provider unavailable")
    agent = MagicMock(side_effect=failure)
    monkeypatch.setattr(training_workflow, "design_training", agent)

    with pytest.raises(RuntimeError, match="Technical provider unavailable") as error:
        build_training_workflow().invoke({"training_request": request}, context=dependencies)

    assert error.value is failure
    agent.assert_called_once()


def test_missing_dependencies_fail_before_agent_execution(request_and_plan, monkeypatch):
    request, _ = request_and_plan
    agent = MagicMock()
    monkeypatch.setattr(training_workflow, "design_training", agent)
    with pytest.raises(ValueError, match="Provide TrainingContext"):
        build_training_workflow().invoke({"training_request": request})
    agent.assert_not_called()


def test_invalid_request_fails_before_agent_execution(dependencies, monkeypatch):
    agent = MagicMock()
    monkeypatch.setattr(training_workflow, "design_training", agent)
    with pytest.raises(ValidationError):
        build_training_workflow().invoke(
            {"training_request": {"topic": "Incomplete input"}}, context=dependencies
        )
    agent.assert_not_called()


def test_runs_inject_their_own_dependencies(request_and_plan, dependencies, monkeypatch):
    request, plan = request_and_plan
    agent = MagicMock(return_value=plan)
    monkeypatch.setattr(training_workflow, "design_training", agent)
    other = TrainingContext(store=MagicMock(spec=PGVectorStore), model=MagicMock(spec=ChatOpenAI))
    workflow = build_training_workflow()

    workflow.invoke({"training_request": request}, context=dependencies)
    workflow.invoke({"training_request": request}, context=other)

    assert agent.call_count == 2
    assert agent.call_args_list[0].args == (request, dependencies.store, dependencies.model)
    assert agent.call_args_list[1].args == (request, other.store, other.model)


def test_graph_runs_real_design_and_grounding_flow_with_mocked_model_execution(
    request_and_plan, tmp_path, monkeypatch
):
    request, draft = request_and_plan
    citation = draft.modules[0].slides[0].citations[0]
    point = draft.modules[0].slides[0].key_teaching_points[0]
    evidence = {**citation.model_dump(), "text": point}
    agent = MagicMock()
    agent.invoke.return_value = {
        "structured_response": draft,
        "messages": [
            ToolMessage(
                content="Technical fixture evidence",
                name="retrieve_training_evidence",
                tool_call_id="technical-search",
                artifact=[evidence],
            )
        ],
    }
    monkeypatch.setattr(training_agent, "create_training_agent", MagicMock(return_value=agent))
    model = MagicMock(spec=ChatOpenAI, model_name="technical-mock", reasoning_effort=None)
    model.with_structured_output.return_value.invoke.return_value = GroundingReview(
        points=[
            PointReview(
                point_id="0:0:0",
                source_conditions=[point],
                missing_conditions=[],
                evidence_sufficient=True,
                supported=True,
                reason="Matches the technical fixture evidence",
            )
        ]
    )
    audit_path = tmp_path / "audit.json"
    monkeypatch.setattr(
        training_workflow,
        "design_training",
        partial(training_agent.design_training, audit_path=audit_path),
    )
    resolver = MagicMock(return_value=request.selected_sources)
    monkeypatch.setattr(training_workflow, "resolve_knowledge_base_sources", resolver)

    result = build_training_workflow().invoke(
        {
            "knowledge_base_id": "technical-kb",
            "topic": request.topic,
            "target_audience": request.target_audience,
            "duration_minutes": request.duration_minutes,
        },
        context=TrainingContext(store=MagicMock(spec=PGVectorStore), model=model),
    )

    plan = result["training_plan"]
    assert isinstance(plan, TrainingPlan)
    assert plan.modules[0].slides[0].key_teaching_points == [point]
    assert plan.modules[0].slides[0].citations == [citation]
    assert plan.learning_objectives == [f"Explain: {point}"]
    assert audit_path.exists()
    agent.invoke.assert_called_once()
    model.with_structured_output.return_value.invoke.assert_called_once()
    assert result["training_request"] == request
    resolver.assert_called_once_with("technical-kb", schema_name=None)


def test_kb_execution_resolves_sources_and_does_not_trust_prior_selected_sources(
    request_and_plan, dependencies, monkeypatch
):
    previous, plan = request_and_plan
    resolved = [SourceVersion(source_id="selected-document", edition="2", pdf_sha256="b" * 64)]
    resolver = MagicMock(return_value=resolved)
    agent = MagicMock(return_value=plan)
    monkeypatch.setattr(training_workflow, "resolve_knowledge_base_sources", resolver)
    monkeypatch.setattr(training_workflow, "design_training", agent)
    context = TrainingContext(
        store=dependencies.store, model=dependencies.model, schema_name="selected_schema"
    )
    inputs = {
        "knowledge_base_id": "selected-kb",
        "topic": "Technical preparation",
        "target_audience": "New technicians",
        "duration_minutes": 10,
        "training_request": previous,
    }

    result = build_training_workflow().invoke(inputs, context=context)

    request = result["training_request"]
    assert isinstance(request, TrainingRequest)
    assert request.selected_sources == resolved
    assert previous.selected_sources[0] not in request.selected_sources
    assert request.topic == inputs["topic"]
    assert request.target_audience == inputs["target_audience"]
    assert request.duration_minutes == inputs["duration_minutes"]
    assert result["training_plan"] is plan
    resolver.assert_called_once_with("selected-kb", schema_name="selected_schema")
    agent.assert_called_once_with(request, context.store, context.model)


@pytest.mark.parametrize(
    "sources,error_message",
    [([], "no resolved source versions"), (None, "missing edition metadata")],
)
def test_empty_kb_and_resolution_failures_do_not_invoke_agent(
    request_and_plan, dependencies, monkeypatch, sources, error_message
):
    request, _ = request_and_plan
    resolver = MagicMock(return_value=sources)
    if sources is None:
        resolver.side_effect = ValueError(error_message)
    monkeypatch.setattr(training_workflow, "resolve_knowledge_base_sources", resolver)
    agent = MagicMock()
    monkeypatch.setattr(training_workflow, "design_training", agent)

    with pytest.raises(ValueError, match=error_message):
        build_training_workflow().invoke(
            {
                "knowledge_base_id": "technical-kb",
                "topic": request.topic,
                "target_audience": request.target_audience,
                "duration_minutes": request.duration_minutes,
            },
            context=dependencies,
        )
    agent.assert_not_called()


@pytest.mark.parametrize("duration", [0, True, "10"])
def test_kb_request_preserves_existing_duration_validation(
    request_and_plan, dependencies, monkeypatch, duration
):
    request, _ = request_and_plan
    monkeypatch.setattr(
        training_workflow,
        "resolve_knowledge_base_sources",
        MagicMock(return_value=request.selected_sources),
    )
    agent = MagicMock()
    monkeypatch.setattr(training_workflow, "design_training", agent)
    with pytest.raises(ValidationError):
        build_training_workflow().invoke(
            {
                "knowledge_base_id": "technical-kb",
                "topic": request.topic,
                "target_audience": request.target_audience,
                "duration_minutes": duration,
            },
            context=dependencies,
        )
    agent.assert_not_called()


def test_agent_errors_propagate_after_kb_resolution(request_and_plan, dependencies, monkeypatch):
    request, _ = request_and_plan
    monkeypatch.setattr(
        training_workflow,
        "resolve_knowledge_base_sources",
        MagicMock(return_value=request.selected_sources),
    )
    failure = RuntimeError("Technical model failure")
    agent = MagicMock(side_effect=failure)
    monkeypatch.setattr(training_workflow, "design_training", agent)
    with pytest.raises(RuntimeError, match="Technical model failure") as error:
        build_training_workflow().invoke(
            {
                "knowledge_base_id": "technical-kb",
                "topic": request.topic,
                "target_audience": request.target_audience,
                "duration_minutes": 10,
            },
            context=dependencies,
        )
    assert error.value is failure
    agent.assert_called_once()


@pytest.mark.parametrize("knowledge_base_id", ["", "  ", None])
def test_invalid_kb_ids_fail_without_resolving_or_using_a_legacy_request(
    knowledge_base_id, request_and_plan, dependencies, monkeypatch
):
    request, _ = request_and_plan
    resolver = MagicMock()
    agent = MagicMock()
    monkeypatch.setattr(training_workflow, "resolve_knowledge_base_sources", resolver)
    monkeypatch.setattr(training_workflow, "design_training", agent)
    with pytest.raises(ValueError, match="nonempty knowledge_base_id"):
        build_training_workflow().invoke(
            {"knowledge_base_id": knowledge_base_id, "training_request": request},
            context=dependencies,
        )
    resolver.assert_not_called()
    agent.assert_not_called()


@pytest.mark.parametrize("edition", ["1", ""])
def test_graph_uses_real_kb_mapping_and_metadata_validation(
    edition, request_and_plan, dependencies, tmp_path, monkeypatch
):
    _, plan = request_and_plan
    catalog = tmp_path / "knowledge_bases.json"
    directory = tmp_path / "documents"
    paths = {
        "catalog_path": catalog,
        "manifest_path": directory / "manifest.json",
        "mapping_path": tmp_path / "mapping.json",
    }
    kb = create_knowledge_base("Selected guides", catalog_path=catalog)
    other = create_knowledge_base("Other guides", catalog_path=catalog)
    pdf = (Path(__file__).parent / "fixtures" / "blank.pdf").read_bytes()
    source = SourceDocument(
        "technical-guide", "Technical fixture", edition, "https://example.com/guide.pdf"
    )
    record = record_version(source, pdf, directory)
    foreign = record_version(
        SourceDocument("foreign-guide", "Other fixture", "1", "https://example.com/other.pdf"),
        pdf,
        directory,
    )
    assign_document_to_knowledge_base(kb["knowledge_base_id"], source.source_id, **paths)
    assign_document_to_knowledge_base(other["knowledge_base_id"], foreign["source_id"], **paths)
    monkeypatch.setattr(
        knowledge_base_documents,
        "list_documents_for_knowledge_base",
        partial(list_documents_for_knowledge_base, **paths),
    )
    connection = MagicMock()
    connection.execute.return_value.fetchone.return_value = (True,)
    connector = MagicMock()
    connector.return_value.__enter__.return_value = connection
    monkeypatch.setattr(knowledge_base_documents, "connect_database", connector)
    agent = MagicMock(return_value=plan)
    monkeypatch.setattr(training_workflow, "design_training", agent)
    inputs = {
        "knowledge_base_id": kb["knowledge_base_id"],
        "topic": "Technical preparation",
        "target_audience": "Technicians",
        "duration_minutes": 10,
    }
    context = TrainingContext(
        store=dependencies.store, model=dependencies.model, schema_name="selected_schema"
    )

    if not edition:
        with pytest.raises(ValueError, match="edition"):
            build_training_workflow().invoke(inputs, context=context)
        agent.assert_not_called()
        connector.assert_not_called()
        return

    result = build_training_workflow().invoke(inputs, context=context)
    assert result["training_request"].selected_sources == [
        SourceVersion(source_id=source.source_id, edition=edition, pdf_sha256=record["sha256"])
    ]
    assert agent.call_args.args[0] == result["training_request"]
    assert connection.execute.call_args.args[1][:3] == (source.source_id, edition, record["sha256"])
    assert '"selected_schema"' in connection.execute.call_args.args[0].as_string()
