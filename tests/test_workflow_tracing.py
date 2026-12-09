"""Real SDK/workflows with in-memory telemetry and fake external providers."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from trainly import embeddings, tracing, training_agent, training_tools, training_workflow
from trainly.adaptation import AdaptedContent, MeaningReview
from trainly.knowledge_bases import create_knowledge_base, list_knowledge_bases
from trainly.lesson import training_plan_to_lesson
from trainly.presentation import PresentationPlan, ScreenPresentation
from trainly.training_design import TrainingPlan, TrainingRequest
from trainly.training_drafts import load_training_draft, save_training_draft, save_training_revision
from trainly.training_feedback import FeedbackInterpretation
from trainly.training_validation import GroundingReview


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    original = httpx.Client.send

    def send(client, *args, **kwargs):
        if isinstance(client, TestClient):
            return original(client, *args, **kwargs)
        raise AssertionError("No network")

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(
        "requests.Session.send", MagicMock(side_effect=AssertionError("No network"))
    )


@pytest.fixture
def telemetry(monkeypatch):
    key = "pk-lf-test-" + uuid4().hex
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", key)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.invalid")
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=key,
        secret_key="sk-lf-test",
        base_url="https://langfuse.invalid",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
    )
    monkeypatch.setattr(tracing, "Langfuse", lambda: client)
    yield client, exporter
    client.flush()
    client.shutdown()


@pytest.fixture
def example():
    source = {"source_id": "technical", "edition": "", "pdf_sha256": "a" * 64}
    chunk = {
        **source,
        "chunk_id": "technical:1",
        "source_pages": [1],
        "text": "Inspect the fixture only after preparation.",
    }
    request = TrainingRequest(
        topic="Inspection",
        target_audience="Technicians",
        duration_minutes=10,
        selected_sources=[source],
    )
    plan = TrainingPlan.model_validate(
        {
            "title": "Inspection",
            "overview": "Draft",
            "learning_objectives": ["Explain inspection"],
            "modules": [
                {
                    "title": "Inspection",
                    "estimated_duration_minutes": 10,
                    "slides": [
                        {
                            "title": "Inspect",
                            "key_teaching_points": [chunk["text"]],
                            "citations": [{k: v for k, v in chunk.items() if k != "text"}],
                        }
                    ],
                }
            ],
        }
    )
    return request, plan, chunk


@pytest.fixture
def provider(example, monkeypatch):
    _, plan, chunk = example
    calls = []

    def generate(self, messages, **kwargs):
        schema = kwargs.get("response_format")
        calls.append(getattr(schema, "__name__", "draft"))
        if schema is GroundingReview:
            slides = json.loads(messages[-1].content)
            parsed = GroundingReview.model_validate(
                {
                    "points": [
                        {
                            "point_id": p["point_id"],
                            "source_conditions": [chunk["text"]],
                            "missing_conditions": [],
                            "evidence_sufficient": True,
                            "supported": True,
                            "reason": "Controlled offline decision",
                        }
                        for s in slides
                        for p in s["points"]
                    ]
                }
            )
        elif schema is AdaptedContent:
            parsed = AdaptedContent(key_teaching_points=[chunk["text"]])
        elif schema is MeaningReview:
            parsed = MeaningReview(
                meaning_preserved=True,
                omitted_facts=[],
                altered_facts=[],
                added_claims=[],
                reason="Controlled offline decision",
            )
        elif schema is FeedbackInterpretation:
            parsed = FeedbackInterpretation.model_validate(
                {
                    "classification": "visual_presentation_improvement",
                    "clarification_question": None,
                    "changes": [
                        {
                            "improvement_type": "visual_presentation_improvement",
                            "requested_change": "Use readable explanation cards",
                            "screen_numbers": [1],
                        }
                    ],
                }
            )
        elif schema is PresentationPlan:
            parsed = PresentationPlan(
                screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
            )
        else:
            retrieved = any(getattr(m, "type", "") == "tool" for m in messages)
            tool = (
                {"name": "TrainingPlan", "args": plan.model_dump(), "id": "plan"}
                if retrieved
                else {
                    "name": "retrieve_training_evidence",
                    "args": {"query": "Inspection"},
                    "id": "search",
                }
            )
            message = AIMessage(content="", tool_calls=[tool])
            parsed = None
        if parsed is not None:
            message = AIMessage(content="", additional_kwargs={"parsed": parsed})
        message.usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        return ChatResult(generations=[ChatGeneration(message=message)])

    monkeypatch.setattr(ChatOpenAI, "_generate", generate)
    monkeypatch.setattr(training_tools, "retrieve_chunks", MagicMock(return_value=[chunk]))
    monkeypatch.setattr(training_workflow, "retrieve_cited_chunks", MagicMock(return_value=[chunk]))
    monkeypatch.setattr(training_agent, "save_training_audit", MagicMock())
    return ChatOpenAI(model="gpt-5-mini-2025-08-07", api_key="not-real"), calls


def finished(telemetry):
    telemetry[0].flush()
    return telemetry[1].get_finished_spans()


@pytest.mark.parametrize("outer", [False, True])
def test_real_graph_one_trace_and_one_observation_per_model_call(
    telemetry, example, provider, outer
):
    request, _, _ = example
    model, calls = provider

    def execute():
        return training_workflow.build_training_workflow().invoke(
            {"training_request": request},
            context=training_workflow.TrainingContext(store=MagicMock(), model=model),
        )

    result = tracing.trace_operation("training.generation")(execute)() if outer else execute()
    assert result["adapted_lesson"].screens[0].citations == result["lesson"].screens[0].citations
    spans = finished(telemetry)
    assert len({s.context.trace_id for s in spans}) == 1
    assert len([s for s in spans if s.parent is None]) == 1
    assert (
        len([s for s in spans if s.attributes.get("langfuse.observation.type") == "generation"])
        == len(calls)
        == 7
    )
    names = {s.name for s in spans}
    assert {
        "training-design",
        "training.resolve-request",
        "lesson.prepare",
        "adaptation.propose",
        "adaptation.meaning-check",
        "adaptation.grounding-check",
        "presentation.plan",
    } <= names


def test_callback_is_reused_and_not_duplicated(telemetry):
    from langchain_core.callbacks import BaseCallbackHandler

    old = BaseCallbackHandler()
    with tracing.workflow_trace("outer") as (_, first):
        with tracing.workflow_trace("inner") as (_, second):
            assert first is second
            config = tracing.trace_config({"callbacks": [old, first]})
            assert config["callbacks"].count(first) == 1 and old in config["callbacks"]
    assert len({s.context.trace_id for s in finished(telemetry)}) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
def test_query_embeddings_return_usage_once(telemetry, asynchronous):
    response = {
        "data": [{"embedding": [1.0] * 1536}],
        "usage": {"prompt_tokens": 12, "total_tokens": 12},
    }
    call = AsyncMock(return_value=response) if asynchronous else MagicMock(return_value=response)
    if asynchronous:
        endpoint = embeddings.AsyncTracedEmbeddingClient(SimpleNamespace(create=call))
        result = asyncio.run(endpoint.create(input=["text"], model=embeddings.MODEL))
        call.assert_awaited_once()
    else:
        endpoint = embeddings.TracedEmbeddingClient(SimpleNamespace(create=call))
        result = endpoint.create(input=["text"], model=embeddings.MODEL)
        call.assert_called_once()
    assert result is response
    spans = finished(telemetry)
    assert len(spans) == 1
    assert spans[0].attributes["langfuse.observation.type"] == "embedding"
    assert json.loads(spans[0].attributes["langfuse.observation.usage_details"]) == {
        "input": 12,
        "total": 12,
    }
    assert "langfuse.observation.cost_details" not in spans[0].attributes


def test_missing_usage_and_provider_error_are_not_hidden(telemetry):
    endpoint = embeddings.TracedEmbeddingClient(
        SimpleNamespace(create=MagicMock(return_value={"data": []}))
    )
    endpoint.create(input=["text"], model=embeddings.MODEL)
    error = RuntimeError("Provider error")
    endpoint.client.create.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        endpoint.create(input=["text"], model=embeddings.MODEL)
    assert caught.value is error
    spans = finished(telemetry)
    assert len(spans) == 2
    assert any(s.attributes.get("langfuse.observation.level") == "ERROR" for s in spans)
    assert all("langfuse.observation.cost_details" not in s.attributes for s in spans)


def test_save_reopen_versions_and_catalog_have_ids(telemetry, example, tmp_path):
    request, plan, _ = example
    lesson = training_plan_to_lesson(plan, request.target_audience)
    presentation = PresentationPlan(
        screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
    )
    catalog = tmp_path / "catalog.json"
    record = create_knowledge_base("Technical", catalog_path=catalog)
    assert list_knowledge_bases(catalog_path=catalog) == [record]
    original = save_training_draft(
        lesson, presentation, request, record["knowledge_base_id"], directory=tmp_path / "drafts"
    )
    assert load_training_draft(str(original.draft_id), directory=tmp_path / "drafts") == original
    revised = lesson.model_copy(deep=True)
    revised.screens[0].key_teaching_points = ["Only after preparation, inspect the fixture."]
    saved = save_training_revision(
        str(original.draft_id),
        revised,
        presentation,
        "Clarify",
        1,
        draft_id=str(uuid4()),
        directory=tmp_path / "drafts",
    )
    assert saved.parent_draft_id == original.draft_id and saved.version_number == 2
    spans = finished(telemetry)
    root = next(s for s in spans if s.name == "draft.accept-revision")
    assert str(original.draft_id) in str(root.attributes)
    create = next(s for s in spans if s.name == "knowledge-base.create")
    assert record["knowledge_base_id"] in str(create.attributes)


def test_async_workers_keep_concurrent_contexts_separate(telemetry):
    @tracing.trace_operation("child")
    def child(value):
        return value

    @tracing.trace_operation("request")
    async def request(value):
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as executor:
            return await loop.run_in_executor(executor, copy_context().run, child, value)

    async def execute():
        return await asyncio.gather(request("one"), request("two"))

    assert asyncio.run(execute()) == ["one", "two"]
    spans = finished(telemetry)
    roots = [s for s in spans if s.parent is None]
    assert len(roots) == 2 and len({s.context.trace_id for s in roots}) == 2
    for root in roots:
        children = [s for s in spans if s.parent and s.parent.span_id == root.context.span_id]
        assert len(children) == 1
        assert (
            children[0].attributes["langfuse.observation.output"]
            == root.attributes["langfuse.observation.output"]
        )


def test_telemetry_failure_does_not_repeat_operation(monkeypatch):
    work = MagicMock(return_value="result")
    decorated = tracing.trace_operation("operation")(work)
    assert decorated() == "result"
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "fake")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "fake")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.invalid")
    monkeypatch.setattr(tracing, "Langfuse", MagicMock(side_effect=RuntimeError("telemetry")))
    assert decorated() == "result"
    assert work.call_count == 2


def test_shared_compiled_graph_isolates_parallel_executions(telemetry, example, provider):
    request, _, _ = example
    model, calls = provider
    graph = training_workflow.build_training_workflow()

    def execute(topic):
        return graph.invoke(
            {"training_request": request.model_copy(update={"topic": topic})},
            context=training_workflow.TrainingContext(store=MagicMock(), model=model),
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(execute, ["One", "Two"]))
    assert len(results) == 2
    spans = finished(telemetry)
    roots = [s for s in spans if s.parent is None]
    assert len(roots) == 2 and len({s.context.trace_id for s in roots}) == 2
    assert len(calls) == 14
    for root in roots:
        generations = [
            s
            for s in spans
            if s.context.trace_id == root.context.trace_id
            and s.attributes.get("langfuse.observation.type") == "generation"
        ]
        assert len(generations) == 7


def test_real_upload_pipeline_and_cache_keep_one_provider_embedding(
    telemetry, tmp_path, monkeypatch
):
    from pathlib import Path

    from docling.datamodel.base_models import ConversionStatus
    from docling_core.types.doc.base import BoundingBox, Size
    from docling_core.types.doc.document import DoclingDocument, ProvenanceItem
    from docling_core.types.doc.labels import DocItemLabel
    from openai.types import CreateEmbeddingResponse

    from trainly import parsing, pipeline
    from trainly.knowledge_base_documents import assign_document_to_knowledge_base
    from trainly.uploaded_sources import register_uploaded_document

    text = "Inspect the fixture only after preparation."
    document = DoclingDocument(name="Synthetic technical fixture")
    document.add_page(page_no=1, size=Size(width=100, height=100))
    document.add_text(
        label=DocItemLabel.PARAGRAPH,
        text=text,
        prov=ProvenanceItem(
            page_no=1, charspan=(0, len(text)), bbox=BoundingBox(l=0, t=0, r=50, b=50)
        ),
    )
    converter = MagicMock()
    converter.convert.return_value = SimpleNamespace(
        status=ConversionStatus.SUCCESS, document=document
    )
    monkeypatch.setattr(parsing, "create_converter", lambda: converter)
    chunker = MagicMock()
    chunker.chunk.return_value = [
        SimpleNamespace(meta=SimpleNamespace(doc_items=document.texts, headings=[]))
    ]
    chunker.contextualize.return_value = text
    chunker.tokenizer.count_tokens.return_value = 8
    monkeypatch.setattr(pipeline, "create_chunker", lambda: chunker)
    client = MagicMock()
    client.embeddings.create.return_value = CreateEmbeddingResponse(
        model=embeddings.MODEL,
        object="list",
        data=[{"index": 0, "object": "embedding", "embedding": [0.1] * 1536}],
        usage={"prompt_tokens": 8, "total_tokens": 8},
    )
    store = MagicMock()
    store.add_embeddings.side_effect = lambda **kwargs: kwargs["ids"]
    catalog = tmp_path / "catalog.json"
    knowledge_base = create_knowledge_base("Technical", catalog_path=catalog)
    paths = {
        "uploaded_directory": tmp_path / "sources",
        "document_directory": tmp_path / "documents",
        "parsed_directory": tmp_path / "parsed",
        "embedding_directory": tmp_path / "embeddings",
    }
    with tracing.workflow_trace("document.upload"):
        registration = register_uploaded_document(
            Path("tests/fixtures/blank.pdf"), directory=paths["uploaded_directory"]
        )
        result = pipeline.process_uploaded_document(
            registration["source_id"], store, client, **paths
        )
        assign_document_to_knowledge_base(
            knowledge_base["knowledge_base_id"],
            registration["source_id"],
            catalog_path=catalog,
            manifest_path=paths["document_directory"] / "manifest.json",
            mapping_path=tmp_path / "mapping.json",
        )
    with tracing.workflow_trace("document.retry"):
        cached = pipeline.process_uploaded_document(
            registration["source_id"], store, client, **paths
        )
    assert result["chunks_upserted"] == cached["chunks_upserted"] == 1
    client.embeddings.create.assert_called_once()
    assert cached["api_calls"] == 0 and cached["cache_hits"] == 1
    spans = finished(telemetry)
    root = next(s for s in spans if s.name == "document.upload")
    names = {s.name for s in spans if s.context.trace_id == root.context.trace_id}
    assert {
        "source.register",
        "source.load",
        "source.version",
        "document.parse",
        "document.chunk",
        "embedding.document",
        "document.index",
        "knowledge-base.associate",
    } <= names
    assert (
        len([s for s in spans if s.attributes.get("langfuse.observation.type") == "embedding"]) == 1
    )


def test_feedback_classification_revision_comparison_and_discard_share_scope(
    telemetry, example, provider, tmp_path, monkeypatch
):
    from trainly import api, backend, home_ui, learner_ui
    from trainly.api_models import OperationRun, RevisionProposal
    from trainly.training_feedback import TrainingFeedback

    request, plan, _ = example
    model, calls = provider
    monkeypatch.setattr(backend, "ChatOpenAI", lambda **kwargs: model)
    lesson = training_plan_to_lesson(plan, request.target_audience)
    presentation = PresentationPlan(
        screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
    )
    draft = save_training_draft(lesson, presentation, request, str(uuid4()), directory=tmp_path)
    feedback = TrainingFeedback(
        draft_id=draft.draft_id, screen_number=1, feedback_text="Use readable explanation cards"
    )
    from nicegui.testing.user_simulation import user_simulation

    async def review():
        with tracing.workflow_trace("feedback.revision"):
            revised, presented = backend.generate_feedback_proposal(draft, feedback)
            async with user_simulation(
                root=lambda: learner_ui.show_revision_comparison(
                    draft.lesson, draft.presentation_plan, revised, presented, 1
                )
            ) as user:
                await user.open("/")

    asyncio.run(review())
    dialog = MagicMock()
    home_ui.discard_feedback(dialog, str(draft.draft_id))
    dialog.delete.assert_called_once()
    identifier = uuid4()
    with TestClient(api.create_app()) as client:
        client.app.state.backend.runs[identifier] = OperationRun(
            run_id=identifier,
            operation="feedback",
            status="completed",
            result=RevisionProposal(
                proposal_id=identifier,
                feedback=feedback,
                lesson=lesson,
                presentation_plan=presentation,
            ),
        )
        assert client.delete(f"/proposals/{identifier}").json()["status"] == "discarded"
    assert load_training_draft(str(draft.draft_id), directory=tmp_path) == draft
    spans = finished(telemetry)
    root = next(s for s in spans if s.name == "feedback.revision")
    names = {s.name for s in spans if s.context.trace_id == root.context.trace_id}
    assert {
        "feedback.classify",
        "feedback.visual-revision",
        "presentation.plan",
        "feedback.compare",
    } <= names
    assert (
        len(
            [
                s
                for s in spans
                if s.context.trace_id == root.context.trace_id
                and s.attributes.get("langfuse.observation.type") == "generation"
            ]
        )
        == 2
    )
    discard = next(s for s in spans if s.name == "feedback.discard")
    assert discard.context.trace_id != root.context.trace_id


def test_flush_lifecycle_is_optional_and_failure_isolated(monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(tracing, "Langfuse", factory)
    tracing.flush_traces()
    factory.assert_not_called()
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"):
        monkeypatch.setenv(name, "configured-test-value")
    factory.return_value.flush.side_effect = RuntimeError("Unavailable export")
    tracing.flush_traces()
    factory.return_value.flush.assert_called_once()


def test_embedding_metadata_failure_preserves_response_and_call_count(telemetry, monkeypatch):
    from langfuse import LangfuseEmbedding

    monkeypatch.setattr(
        LangfuseEmbedding, "update", MagicMock(side_effect=RuntimeError("Telemetry"))
    )
    response = {"data": [], "usage": {"prompt_tokens": 1, "total_tokens": 1}}
    provider = MagicMock(return_value=response)
    endpoint = embeddings.TracedEmbeddingClient(SimpleNamespace(create=provider))
    assert endpoint.create(input=["text"], model=embeddings.MODEL) is response
    provider.assert_called_once()


def test_cached_streamlit_wording_has_no_duplicate_generation(
    telemetry, example, provider, monkeypatch
):
    from trainly import lesson_viewer
    from trainly.training_validation import citation_key, source_citation

    request, plan, chunk = example
    model, calls = provider
    monkeypatch.setattr(lesson_viewer.st, "session_state", {})
    monkeypatch.setattr(lesson_viewer, "ChatOpenAI", lambda **kwargs: model)
    original = plan.modules[0].slides[0]
    evidence = {citation_key(source_citation(chunk)): chunk}
    one = lesson_viewer.verified_screen_for_session(
        original, request.target_audience, evidence, "test"
    )
    two = lesson_viewer.verified_screen_for_session(
        original, request.target_audience, evidence, "test"
    )
    assert one == two == original
    assert len(calls) == 1
    spans = finished(telemetry)
    assert (
        len([s for s in spans if s.attributes.get("langfuse.observation.type") == "generation"])
        == 1
    )
    cached = [s for s in spans if s.name == "lesson.wording"]
    assert len(cached) == 2
    assert any(
        s.attributes.get("langfuse.observation.metadata.cache_hit") == "true" for s in cached
    )


def test_wording_feedback_keeps_source_checks_and_citations_in_one_trace(
    telemetry, example, provider, tmp_path, monkeypatch
):
    from trainly import training_feedback

    request, plan, chunk = example
    model, calls = provider
    original_generate = ChatOpenAI._generate

    def changed_wording(self, messages, **kwargs):
        result = original_generate(self, messages, **kwargs)
        if kwargs.get("response_format") is AdaptedContent:
            result.generations[0].message.additional_kwargs["parsed"] = AdaptedContent(
                key_teaching_points=["Only after preparation, inspect the fixture."]
            )
        return result

    monkeypatch.setattr(ChatOpenAI, "_generate", changed_wording)
    monkeypatch.setattr(training_feedback, "retrieve_cited_chunks", MagicMock(return_value=[chunk]))
    lesson = training_plan_to_lesson(plan, request.target_audience)
    presentation = PresentationPlan(
        screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
    )
    draft = save_training_draft(lesson, presentation, request, str(uuid4()), directory=tmp_path)
    feedback = training_feedback.TrainingFeedback(
        draft_id=draft.draft_id, screen_number=1, feedback_text="Make wording clearer"
    )
    interpretation = FeedbackInterpretation.model_validate(
        {
            "classification": "wording_improvement",
            "clarification_question": None,
            "changes": [
                {
                    "improvement_type": "wording_improvement",
                    "requested_change": "Clarify",
                    "screen_numbers": [1],
                }
            ],
        }
    )
    with tracing.workflow_trace("feedback.revision"):
        revised, _ = training_feedback.propose_wording_revision(
            draft, feedback, interpretation, MagicMock(), model
        )
    assert revised.screens[0].citations == draft.lesson.screens[0].citations
    assert load_training_draft(str(draft.draft_id), directory=tmp_path) == draft
    spans = finished(telemetry)
    root = next(s for s in spans if s.name == "feedback.revision")
    nested = [s for s in spans if s.context.trace_id == root.context.trace_id]
    assert {
        "feedback.wording-revision",
        "adaptation.propose",
        "adaptation.meaning-check",
        "adaptation.grounding-check",
    } <= {s.name for s in nested}
    assert (
        len([s for s in nested if s.attributes.get("langfuse.observation.type") == "generation"])
        == 3
    )


def test_preview_preparation_is_traced_without_model_work(telemetry, example):
    from nicegui.testing.user_simulation import user_simulation

    from trainly.learner_ui import show_lesson_preview

    request, plan, _ = example
    lesson = training_plan_to_lesson(plan, request.target_audience)
    presentation = PresentationPlan(
        screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
    )

    async def preview():
        with tracing.workflow_trace("training.preview", metadata={"draft_id": "synthetic-draft"}):
            async with user_simulation(
                root=lambda: show_lesson_preview(lesson, presentation)
            ) as user:
                await user.open("/")

    asyncio.run(preview())
    spans = finished(telemetry)
    root = next(s for s in spans if s.name == "training.preview")
    nested = [s for s in spans if s.context.trace_id == root.context.trace_id]
    assert "preview.prepare" in {s.name for s in nested}
    assert not any(s.attributes.get("langfuse.observation.type") == "generation" for s in nested)


def test_handled_ui_error_is_visible_without_changing_control_flow(telemetry):
    with tracing.workflow_trace("document.upload"):
        try:
            raise ValueError("Missing schema")
        except ValueError as error:
            tracing.trace_metadata(error=error, status="failed")
    root = next(s for s in finished(telemetry) if s.name == "document.upload")
    assert root.attributes["langfuse.observation.level"] == "ERROR"
    assert root.attributes["langfuse.observation.status_message"] == "ValueError"


def test_independent_ui_actions_do_not_inherit_connection_trace(telemetry):
    from opentelemetry import trace

    connection = TracerProvider().get_tracer("test.nicegui.connection")
    with connection.start_as_current_span("websocket") as ambient:
        for name in ("training.generation", "draft.save", "draft.reopen", "draft.accept-revision"):
            with tracing.workflow_trace(name):
                with tracing.workflow_trace(name + ".step"):
                    pass
            assert trace.get_current_span() is ambient
    spans = finished(telemetry)
    operations = [s for s in spans if s.name != "websocket"]
    roots = [s for s in operations if not s.name.endswith(".step")]
    assert len({s.context.trace_id for s in roots}) == 4
    for root in roots:
        assert root.parent is None
        assert root.context.trace_id != ambient.get_span_context().trace_id
        child = next(s for s in operations if s.name == root.name + ".step")
        assert child.parent.span_id == root.context.span_id
        assert child.context.trace_id == root.context.trace_id


def test_connection_context_restored_after_application_failure(telemetry):
    from opentelemetry import trace

    connection = TracerProvider().get_tracer("test.nicegui.connection")
    error = ValueError("Training failed")
    with connection.start_as_current_span("websocket") as ambient:
        with pytest.raises(ValueError) as caught, tracing.workflow_trace("training.generation"):
            raise error
        assert caught.value is error
        assert trace.get_current_span() is ambient
        with tracing.workflow_trace("draft.reopen"):
            pass
    spans = finished(telemetry)
    generation = next(s for s in spans if s.name == "training.generation")
    reopen = next(s for s in spans if s.name == "draft.reopen")
    assert generation.context.trace_id != reopen.context.trace_id
    assert generation.attributes["langfuse.observation.level"] == "ERROR"


def test_parallel_ui_actions_keep_worker_spans_in_separate_traces(telemetry):
    connection = TracerProvider().get_tracer("test.nicegui.connection")

    async def action(name):
        with tracing.workflow_trace(name):
            await asyncio.sleep(0)
            context = copy_context()
            await asyncio.to_thread(
                context.run, tracing.trace_operation(name + ".worker")(lambda: 1)
            )

    async def execute():
        with connection.start_as_current_span("websocket"):
            await asyncio.gather(action("generation.one"), action("generation.two"))

    asyncio.run(execute())
    spans = finished(telemetry)
    roots = [s for s in spans if s.name in {"generation.one", "generation.two"}]
    assert len({s.context.trace_id for s in roots}) == 2
    for root in roots:
        assert root.parent is None
        child = next(s for s in spans if s.name == root.name + ".worker")
        assert child.context.trace_id == root.context.trace_id
        assert child.parent.span_id == root.context.span_id


@pytest.mark.parametrize("standalone", [False, True])
def test_training_design_nests_or_starts_its_own_trace_under_connection(
    telemetry, example, provider, standalone
):
    request, _, _ = example
    model, calls = provider
    connection = TracerProvider().get_tracer("test.nicegui.connection")
    with connection.start_as_current_span("websocket") as ambient:
        if standalone:
            result = training_agent.design_training(request, MagicMock(), model)
        else:
            with tracing.workflow_trace("training.generation"):
                result = training_workflow.build_training_workflow().invoke(
                    {"training_request": request},
                    context=training_workflow.TrainingContext(store=MagicMock(), model=model),
                )["training_plan"]
    assert result.title == example[1].title
    spans = finished(telemetry)
    roots = [s for s in spans if s.parent is None]
    assert len(roots) == 1
    assert roots[0].name == ("training-design" if standalone else "training.generation")
    assert len({s.context.trace_id for s in spans}) == 1
    assert roots[0].context.trace_id != ambient.get_span_context().trace_id
    generations = [
        s for s in spans if s.attributes.get("langfuse.observation.type") == "generation"
    ]
    assert len(generations) == len(calls)


def test_nested_spans_stay_together_when_callback_creation_fails(telemetry, monkeypatch):
    monkeypatch.setattr(tracing, "create_trace_callback", lambda **kwargs: None)
    with tracing.workflow_trace("training.generation"):
        with tracing.workflow_trace("training-design"):
            pass
    spans = finished(telemetry)
    assert len({s.context.trace_id for s in spans}) == 1
    assert len([s for s in spans if s.parent is None]) == 1


def test_http_generation_keeps_one_trace_across_backend_worker(
    telemetry, example, provider, monkeypatch
):
    import time

    from trainly import api, backend

    request, _, _ = example
    model, calls = provider
    identifier = uuid4()
    monkeypatch.setattr(
        api,
        "list_knowledge_bases",
        lambda: [
            {
                "knowledge_base_id": str(identifier),
                "name": "Telemetry fixture",
                "description": None,
                "created_at": "2026-01-01T00:00:00+00:00",
            }
        ],
    )
    monkeypatch.setattr(backend, "create_engine", lambda: MagicMock(close=AsyncMock()))
    monkeypatch.setattr(backend, "create_vector_store", lambda *args: MagicMock())
    monkeypatch.setattr(backend, "ChatOpenAI", lambda **kwargs: model)
    monkeypatch.setattr(
        training_workflow,
        "resolve_knowledge_base_sources",
        lambda *args, **kwargs: request.selected_sources,
    )
    monkeypatch.setenv("TRAINLY_VECTOR_SCHEMA", "isolated")
    with TestClient(api.create_app()) as client:
        inputs = {
            "run_id": str(uuid4()),
            "knowledge_base_id": str(identifier),
            "topic": request.topic,
            "target_audience": request.target_audience,
            "duration_minutes": request.duration_minutes,
        }
        started = client.post("/training-runs", json=inputs)
        assert started.status_code == 202
        for _ in range(100):
            record = client.get(f"/runs/{inputs['run_id']}").json()
            if record["status"] in ("completed", "failed"):
                break
            time.sleep(0.01)
        assert record["status"] == "completed", record
        assert client.post("/training-runs", json=inputs).status_code == 202
    spans = finished(telemetry)
    root = next(s for s in spans if s.name == "training.generation")
    assert len([s for s in spans if s.parent is None]) == 1
    assert all(s.context.trace_id == root.context.trace_id for s in spans)
    assert (
        len([s for s in spans if s.attributes.get("langfuse.observation.type") == "generation"])
        == len(calls)
        == 7
    )
