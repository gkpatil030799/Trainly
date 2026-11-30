"""Execute the real LangGraph runtime without external provider calls."""

import json
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI
from langchain_postgres import PGVectorStore
from langgraph.graph import END, START
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from openai import OpenAIError
from pydantic import ValidationError

from trainly import knowledge_base_documents, training_agent, training_workflow
from trainly.adaptation import AdaptedContent, MeaningReview
from trainly.config import SourceDocument
from trainly.knowledge_base_documents import (
    assign_document_to_knowledge_base,
    list_documents_for_knowledge_base,
)
from trainly.knowledge_bases import create_knowledge_base
from trainly.lesson import training_plan_to_lesson
from trainly.presentation import (
    PresentationPlan,
    ScreenPresentation,
    numeric_options,
    plan_presentation,
    resolve_screen_presentation,
)
from trainly.retrieval import chunk_vector_id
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
    adapt_learning_screen,
    build_training_workflow,
    content_adaptation_node,
    learning_experience_node,
    prepare_lesson_node,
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


@pytest.fixture(autouse=True)
def presentation_planner(monkeypatch):
    planner = MagicMock(
        return_value=PresentationPlan(
            screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
        )
    )
    monkeypatch.setattr(training_workflow, "plan_presentation", planner)
    return planner


@pytest.fixture(autouse=True)
def screen_adapter(monkeypatch):
    adapter = MagicMock(side_effect=lambda screen, audience, context: screen.model_copy(deep=True))
    monkeypatch.setattr(training_workflow, "adapt_learning_screen", adapter)
    return adapter


def test_graph_compiles_with_training_and_learning_experience_nodes():
    workflow = build_training_workflow()
    assert isinstance(workflow, CompiledStateGraph)
    graph = workflow.get_graph()
    assert set(graph.nodes) == {
        START,
        "training_design",
        "lesson_preparation",
        "learning_experience",
        "content_adaptation",
        END,
    }
    assert {(edge.source, edge.target) for edge in graph.edges} == {
        (START, "training_design"),
        ("training_design", "lesson_preparation"),
        ("lesson_preparation", "content_adaptation"),
        ("content_adaptation", "learning_experience"),
        ("learning_experience", END),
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

    assert set(result) == {
        "training_request",
        "training_plan",
        "lesson",
        "presentation_plan",
        "adapted_lesson",
    }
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
    assert plan.learning_objectives == draft.learning_objectives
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

    result = build_training_workflow().invoke(inputs, context=context)
    assert result["training_request"].selected_sources == [
        SourceVersion(source_id=source.source_id, edition=edition, pdf_sha256=record["sha256"])
    ]
    assert agent.call_args.args[0] == result["training_request"]
    assert connection.execute.call_args.args[1][:3] == (source.source_id, edition, record["sha256"])
    assert '"selected_schema"' in connection.execute.call_args.args[0].as_string()


@pytest.mark.parametrize(
    "presentation_type", ["explanation", "timeline", "step_by_step_process", "comparison"]
)
def test_learning_experience_uses_real_conversion_and_structured_planner(
    request_and_plan, dependencies, monkeypatch, presentation_type
):
    request, plan = request_and_plan
    plan.modules[0].estimated_duration_minutes = None
    citation_data = plan.modules[0].slides[0].citations[0].model_dump()
    citation_data.update(
        url="https://example.com/technical.pdf",
        section_headings=["Preparation"],
        source_item_refs=["#/texts/1"],
    )
    citation = SourceCitation.model_validate(citation_data)
    plan.modules[0].slides[0].citations = [citation]
    second = plan.modules[0].slides[0].model_copy(deep=True)
    second.title = "Second screen"
    second.key_teaching_points = ["Retain this separate technical fixture point."]
    plan.modules[0].slides.append(second)
    before = plan.model_dump()
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=index, presentation_type=presentation_type)
            for index in (1, 2)
        ]
    )
    dependencies.model.with_structured_output.return_value.invoke.return_value = expected
    monkeypatch.setattr(training_workflow, "plan_presentation", plan_presentation)
    agent = MagicMock(return_value=plan)
    monkeypatch.setattr(training_workflow, "design_training", agent)

    result = build_training_workflow().invoke({"training_request": request}, context=dependencies)

    lesson = result["lesson"]
    assert lesson == training_plan_to_lesson(plan, request.target_audience)
    assert lesson.status == "incomplete"
    assert lesson.estimated_duration_minutes is None
    assert lesson.evidence_gaps == plan.evidence_gaps
    assert lesson.learning_objectives == plan.learning_objectives
    assert lesson.screens == plan.modules[0].slides
    assert lesson.screens[0].citations[0].model_dump() == citation.model_dump()
    assert [reference.presentation_type for reference in result["presentation_plan"].screens] == [
        "explanation",
        "explanation",
    ]
    assert plan.model_dump() == before
    agent.assert_called_once_with(request, dependencies.store, dependencies.model)
    dependencies.model.with_structured_output.assert_called_once_with(
        PresentationPlan, method="json_schema", strict=True
    )
    dependencies.model.with_structured_output.return_value.invoke.assert_called_once()
    messages = dependencies.model.with_structured_output.return_value.invoke.call_args.args[0]
    payload = json.loads(messages[1][1])
    assert payload["training_context"] == {
        "topic": request.topic,
        "requested_duration_minutes": request.duration_minutes,
    }
    assert payload["lesson"]["estimated_duration_minutes"] is None
    assert payload["lesson"]["screens"][0]["citations"][0] == citation.model_dump()


@pytest.mark.parametrize("missing_key", ["training_request", "training_plan"])
def test_lesson_preparation_requires_request_and_plan(request_and_plan, missing_key):
    request, plan = request_and_plan
    state = {"training_request": request, "training_plan": plan}
    del state[missing_key]
    with pytest.raises(ValueError, match="Lesson preparation requires"):
        prepare_lesson_node(state)


def test_lesson_preparation_preserves_originals_without_model_calls(request_and_plan):
    request, plan = request_and_plan
    before = plan.model_dump()
    result = prepare_lesson_node({"training_request": request, "training_plan": plan})

    assert result == {"lesson": training_plan_to_lesson(plan, request.target_audience)}
    result["lesson"].screens[0].key_teaching_points.append("Local edit.")
    assert plan.model_dump() == before


@pytest.mark.parametrize("missing_key", ["training_request", "adapted_lesson"])
def test_learning_experience_missing_inputs_fail_before_planning(
    request_and_plan, dependencies, presentation_planner, missing_key
):
    request, plan = request_and_plan
    state = {
        "training_request": request,
        "adapted_lesson": training_plan_to_lesson(plan, request.target_audience),
    }
    del state[missing_key]
    with pytest.raises(ValueError, match="requires a training_request and adapted_lesson"):
        learning_experience_node(state, Runtime(context=dependencies))
    presentation_planner.assert_not_called()


def test_learning_experience_requires_injected_dependencies(request_and_plan, presentation_planner):
    request, plan = request_and_plan
    with pytest.raises(ValueError, match="Provide TrainingContext"):
        learning_experience_node({"training_request": request, "training_plan": plan}, Runtime())
    presentation_planner.assert_not_called()


def test_presentation_failure_propagates_without_rerunning_training(
    request_and_plan, dependencies, monkeypatch, presentation_planner
):
    request, plan = request_and_plan
    agent = MagicMock(return_value=plan)
    monkeypatch.setattr(training_workflow, "design_training", agent)
    failure = RuntimeError("Presentation provider unavailable")
    presentation_planner.side_effect = failure

    with pytest.raises(RuntimeError, match="Presentation provider unavailable") as error:
        build_training_workflow().invoke({"training_request": request}, context=dependencies)

    assert error.value is failure
    agent.assert_called_once()
    presentation_planner.assert_called_once_with(
        training_plan_to_lesson(plan, request.target_audience),
        dependencies.model,
        training_request=request,
    )


def test_invalid_presentation_order_propagates_from_existing_planner(
    request_and_plan, dependencies, monkeypatch
):
    request, plan = request_and_plan
    monkeypatch.setattr(training_workflow, "design_training", MagicMock(return_value=plan))
    monkeypatch.setattr(training_workflow, "plan_presentation", plan_presentation)
    dependencies.model.with_structured_output.return_value.invoke.return_value = PresentationPlan(
        screens=[ScreenPresentation(screen_number=2, presentation_type="explanation")]
    )
    with pytest.raises(ValueError, match="reference every lesson screen once, in order"):
        build_training_workflow().invoke({"training_request": request}, context=dependencies)


@pytest.mark.parametrize("outcome", ["accepted", "meaning_rejected", "grounding_rejected"])
def test_graph_adapts_only_verified_wording_and_preserves_originals(
    request_and_plan, dependencies, monkeypatch, presentation_planner, outcome
):
    request, plan = request_and_plan
    original = training_plan_to_lesson(plan, request.target_audience)
    screen = original.screens[0]
    citation = screen.citations[0]
    dependencies.store.get_by_ids.return_value = [
        Document(page_content=screen.key_teaching_points[0], metadata=citation.model_dump())
    ]
    proposal = AdaptedContent(key_teaching_points=["Review the procedure supplied to you."])
    meaning = MeaningReview(
        meaning_preserved=outcome != "meaning_rejected",
        omitted_facts=[],
        altered_facts=[],
        added_claims=[],
        reason="Technical mock review.",
    )
    grounding = GroundingReview(
        points=[
            PointReview(
                point_id="0",
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                supported=outcome != "grounding_rejected",
                reason="Technical mock grounding.",
            )
        ]
    )
    dependencies.model.with_structured_output.return_value.invoke.side_effect = [
        proposal,
        meaning,
        grounding,
    ]
    monkeypatch.setattr(training_workflow, "adapt_learning_screen", adapt_learning_screen)
    monkeypatch.setattr(training_workflow, "design_training", MagicMock(return_value=plan))
    before = plan.model_dump()

    result = build_training_workflow().invoke({"training_request": request}, context=dependencies)

    assert result["training_plan"].model_dump() == before
    assert result["lesson"] == original
    adapted = result["adapted_lesson"]
    assert adapted is not result["lesson"]
    assert adapted.model_dump(exclude={"screens"}) == original.model_dump(exclude={"screens"})
    expected_points = (
        proposal.key_teaching_points if outcome == "accepted" else screen.key_teaching_points
    )
    assert adapted.screens[0].key_teaching_points == expected_points
    assert adapted.screens[0].citations == screen.citations
    assert adapted.screens[0].title == screen.title
    assert result["presentation_plan"] is presentation_planner.return_value
    presentation_planner.assert_called_once_with(
        adapted, dependencies.model, training_request=request
    )
    dependencies.store.get_by_ids.assert_called_once_with([chunk_vector_id(citation.model_dump())])
    dependencies.store.similarity_search_with_relevance_scores.assert_not_called()
    assert dependencies.model.with_structured_output.return_value.invoke.call_count == (
        2 if outcome == "meaning_rejected" else 3
    )


def test_saved_google_visual_plan_uses_final_adapted_wording_once(
    request_and_plan, dependencies, monkeypatch, screen_adapter
):
    saved = json.loads(Path("tests/fixtures/google_visual_planning_sequence.json").read_text())
    request = TrainingRequest.model_validate(saved["training_request"])
    _, plan = request_and_plan
    original = SlideOutline.model_validate(saved["original_screen"])
    adapted = SlideOutline.model_validate(saved["adapted_screen"])
    plan.modules[0].slides = [original]
    previous = ScreenPresentation.model_validate(saved["previous_presentation"])
    assert (
        resolve_screen_presentation(
            previous, 1, len(adapted.key_teaching_points), adapted.key_teaching_points
        ).presentation_type
        == "explanation"
    )
    assert original.key_teaching_points != adapted.key_teaching_points
    before = plan.model_dump()
    screen_adapter.return_value = adapted
    screen_adapter.side_effect = None
    monkeypatch.setattr(training_workflow, "design_training", MagicMock(return_value=plan))
    monkeypatch.setattr(training_workflow, "plan_presentation", plan_presentation)
    current = previous.model_copy(deep=True)
    current.blocks[1].values = [numeric_options(adapted.key_teaching_points[1])[0]["text"]]
    response = PresentationPlan(screens=[current])
    dependencies.model.with_structured_output.return_value.invoke.return_value = response

    result = build_training_workflow().invoke({"training_request": request}, context=dependencies)

    screen_adapter.assert_called_once()
    invocation = dependencies.model.with_structured_output.return_value.invoke
    invocation.assert_called_once()
    payload = json.loads(invocation.call_args.args[0][1][1])
    assert payload["lesson"] == result["adapted_lesson"].model_dump()
    assert payload["lesson"]["screens"][0] == adapted.model_dump()
    assert result["lesson"].screens[0] == original
    assert plan.model_dump() == before
    assert result["adapted_lesson"].screens[0].citations == original.citations
    assert result["training_request"] == request
    assert result["presentation_plan"] == response
    rendered = resolve_screen_presentation(
        result["presentation_plan"].screens[0],
        1,
        len(adapted.key_teaching_points),
        result["adapted_lesson"].screens[0].key_teaching_points,
    )
    assert rendered == current


@pytest.mark.parametrize("problem", ["missing", "wrong_version", "blank", "no_citations"])
def test_adaptation_missing_exact_evidence_keeps_original_without_model_calls(
    request_and_plan, dependencies, problem
):
    _, plan = request_and_plan
    screen = plan.modules[0].slides[0].model_copy(deep=True)
    metadata = screen.citations[0].model_dump()
    if problem == "wrong_version":
        metadata["pdf_sha256"] = "b" * 64
    if problem == "no_citations":
        screen.citations = []
    dependencies.store.get_by_ids.return_value = (
        []
        if problem == "missing"
        else [
            Document(
                page_content=" " if problem == "blank" else "Technical evidence.", metadata=metadata
            )
        ]
    )
    before = screen.model_dump()

    result = adapt_learning_screen(screen, "New technicians", dependencies)

    assert result.model_dump() == before
    assert result is not screen
    dependencies.model.with_structured_output.assert_not_called()
    if problem == "no_citations":
        dependencies.store.get_by_ids.assert_not_called()


@pytest.mark.parametrize(
    "failure", [OpenAIError("Provider unavailable"), ValueError("Bad proposal")]
)
def test_proposal_failure_keeps_original(request_and_plan, dependencies, failure):
    _, plan = request_and_plan
    screen = plan.modules[0].slides[0]
    dependencies.store.get_by_ids.return_value = [
        Document(page_content="Technical evidence.", metadata=screen.citations[0].model_dump())
    ]
    dependencies.model.with_structured_output.return_value.invoke.side_effect = failure
    assert adapt_learning_screen(screen, "New technicians", dependencies) == screen


def test_database_failure_propagates_instead_of_reporting_adaptation_success(
    request_and_plan, dependencies
):
    _, plan = request_and_plan
    failure = RuntimeError("Database unavailable")
    dependencies.store.get_by_ids.side_effect = failure
    with pytest.raises(RuntimeError, match="Database unavailable") as error:
        adapt_learning_screen(plan.modules[0].slides[0], "New technicians", dependencies)
    assert error.value is failure
    dependencies.model.with_structured_output.assert_not_called()


def test_adaptation_node_preserves_screen_order_and_isolates_results(
    request_and_plan, dependencies, screen_adapter
):
    request, plan = request_and_plan
    lesson = training_plan_to_lesson(plan, request.target_audience)
    second = lesson.screens[0].model_copy(deep=True)
    second.title = "Second screen"
    lesson.screens.append(second)
    before = lesson.model_dump()

    result = content_adaptation_node({"lesson": lesson}, Runtime(context=dependencies))

    assert set(result) == {"adapted_lesson"}
    assert result["adapted_lesson"] == lesson
    assert [call.args for call in screen_adapter.call_args_list] == [
        (screen, lesson.target_audience, dependencies) for screen in lesson.screens
    ]
    result["adapted_lesson"].screens[0].key_teaching_points.append("Local edit.")
    assert lesson.model_dump() == before


def test_adaptation_node_requires_lesson_and_dependencies(dependencies, screen_adapter):
    with pytest.raises(ValueError, match="requires a lesson"):
        content_adaptation_node({}, Runtime(context=dependencies))
    with pytest.raises(ValueError, match="Provide TrainingContext"):
        content_adaptation_node({}, Runtime())
    screen_adapter.assert_not_called()


def test_real_graph_streams_stage_boundaries_without_checkpointing(
    request_and_plan, dependencies, monkeypatch
):
    request, plan = request_and_plan
    monkeypatch.setattr(training_workflow, "design_training", lambda *args: plan)
    workflow = build_training_workflow()

    events = list(
        workflow.stream(
            {"training_request": request}, context=dependencies, stream_mode=["custom", "updates"]
        )
    )

    stages = ["training_design", "content_adaptation", "learning_experience"]
    assert [event for mode, event in events if mode == "custom"] == [
        {"stage": stage, "status": status}
        for stage in stages
        for status in ("Running", "Completed")
    ]
    updates = [event for mode, event in events if mode == "updates"]
    assert [list(update) for update in updates] == [
        ["training_design"],
        ["lesson_preparation"],
        ["content_adaptation"],
        ["learning_experience"],
    ]
    assert updates[-2]["content_adaptation"]["adapted_lesson"].screens[0].key_teaching_points == (
        plan.modules[0].slides[0].key_teaching_points
    )
    assert workflow.checkpointer is None


@pytest.mark.parametrize(
    "failed_stage", ["training_design", "learning_experience", "content_adaptation"]
)
def test_real_graph_failure_stops_before_completed_event(
    request_and_plan, dependencies, monkeypatch, failed_stage
):
    request, plan = request_and_plan
    monkeypatch.setattr(training_workflow, "design_training", lambda *args: plan)
    boundary = {
        "training_design": "design_training",
        "learning_experience": "plan_presentation",
        "content_adaptation": "adapt_learning_screen",
    }[failed_stage]
    monkeypatch.setattr(
        training_workflow, boundary, MagicMock(side_effect=RuntimeError("Unavailable"))
    )
    observed = []

    with pytest.raises(RuntimeError, match="Unavailable"):
        for event in build_training_workflow().stream(
            {"training_request": request}, context=dependencies, stream_mode="custom"
        ):
            observed.append(event)

    assert observed[-1] == {"stage": failed_stage, "status": "Running"}
    assert {"stage": failed_stage, "status": "Completed"} not in observed


@pytest.mark.parametrize("instructions", ["", " \n", "Focus on practical examples."])
def test_kb_request_passes_optional_instructions_to_both_agents(
    request_and_plan, dependencies, monkeypatch, presentation_planner, instructions
):
    previous, plan = request_and_plan
    design = MagicMock(return_value=plan)
    resolver = MagicMock(return_value=previous.selected_sources)
    monkeypatch.setattr(training_workflow, "design_training", design)
    monkeypatch.setattr(training_workflow, "resolve_knowledge_base_sources", resolver)
    result = build_training_workflow().invoke(
        {
            "knowledge_base_id": "selected-kb",
            "topic": previous.topic,
            "target_audience": previous.target_audience,
            "duration_minutes": previous.duration_minutes,
            "additional_instructions": instructions,
        },
        context=dependencies,
    )
    request = result["training_request"]
    assert request.additional_instructions == (instructions.strip() or None)
    assert design.call_args.args[0] == request
    assert presentation_planner.call_args.kwargs["training_request"] == request
    assert request.selected_sources == previous.selected_sources
    resolver.assert_called_once_with("selected-kb", schema_name=dependencies.schema_name)
