"""HTTP-only workflows: real Trainly services with external providers mocked."""

import asyncio
import json
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
import uvicorn
from docling.datamodel.base_models import ConversionStatus
from docling_core.types.doc.base import BoundingBox, Size
from docling_core.types.doc.document import DoclingDocument, ProvenanceItem
from docling_core.types.doc.labels import DocItemLabel
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from openai.types import CreateEmbeddingResponse
from sqlalchemy import URL

from trainly import api, backend, document_upload, knowledge_base_documents, parsing, pipeline
from trainly import hybrid_retrieval as hybrid
from trainly.adaptation import AdaptedContent, MeaningReview
from trainly.presentation import PresentationPlan, ScreenPresentation, VisualBlock
from trainly.training_design import SlideOutline, TrainingModule, TrainingPlan
from trainly.training_feedback import FeedbackChange, FeedbackInterpretation
from trainly.training_validation import GroundingReview, PointReview, source_citation

PDF = (Path(__file__).parent / "fixtures/blank.pdf").read_bytes()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "not-real")
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("TRAINLY_VECTOR_SCHEMA", "isolated-api")
    original = httpx.Client.send

    def send(client, *args, **kwargs):
        if isinstance(client, TestClient) or str(args[0].url).startswith("http://127.0.0.1:"):
            return original(client, *args, **kwargs)
        raise AssertionError("External HTTP is forbidden")

    monkeypatch.setattr(httpx.Client, "send", send)


@pytest.fixture
def providers(monkeypatch):
    text = "Inspect the fixture only after preparation."
    document = DoclingDocument(name="Synthetic technical test fixture")
    document.add_page(page_no=1, size=Size(width=100, height=100))
    document.add_text(
        label=DocItemLabel.PARAGRAPH,
        text=text,
        prov=ProvenanceItem(
            page_no=1,
            charspan=(0, len(text)),
            bbox=BoundingBox(l=0, t=0, r=50, b=50),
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
    engine = MagicMock(close=AsyncMock())
    store = MagicMock()
    indexed = {}

    def add(**kwargs):
        for identifier, content, metadata in zip(
            kwargs["ids"], kwargs["texts"], kwargs["metadatas"], strict=True
        ):
            indexed[identifier] = Document(id=identifier, page_content=content, metadata=metadata)
        return kwargs["ids"]

    def search(query, *, k, filter):
        allowed = filter["$and"][1]["$or"]
        return [
            (d, 1.0)
            for d in indexed.values()
            if any(all(d.metadata[key] == value for key, value in s.items()) for s in allowed)
        ][:k]

    store.add_embeddings.side_effect = add
    store.get_by_ids.side_effect = lambda ids: [indexed[i] for i in ids if i in indexed]
    store.similarity_search_with_relevance_scores.side_effect = search
    store.embeddings.embed_query.return_value = [0.1] * 1536
    store.similarity_search_with_score_by_vector.side_effect = lambda vector, *, k, filter: [
        (doc, 1.0 - score) for doc, score in search("", k=k, filter=filter)
    ]
    # Keep the actual hybrid/cache path; only the external PostgreSQL boundary is mocked.
    engine._pool.url = URL.create("postgresql+psycopg", database="isolated-api")
    engine._run_as_sync.side_effect = asyncio.run
    hybrid.register_store(store, engine, "isolated-api", "trainly_vectors")

    async def snapshot(scope, parameters, known):
        base = json.loads(parameters["base"])
        versions = json.loads(parameters["versions"]) if parameters["versions"] else None
        docs = [
            doc
            for doc in indexed.values()
            if all(doc.metadata.get(k) == v for k, v in base.items())
            and (
                versions is None
                or any(all(doc.metadata.get(k) == v for k, v in s.items()) for s in versions)
            )
        ]
        version = (len(docs), repr([(d.id, d.page_content, d.metadata) for d in docs]))
        return version, None if version == known else docs

    async def current_signature(scope, filters):
        version, _ = await snapshot(scope, hybrid._filter_parameters(filters), None)
        return version

    monkeypatch.setattr(hybrid, "_snapshot", snapshot)
    monkeypatch.setattr(hybrid, "_current_signature", current_signature)
    monkeypatch.setattr(document_upload, "create_engine", lambda: engine)
    monkeypatch.setattr(document_upload, "setup_vector_store", lambda *args: store)
    sdk = MagicMock()
    sdk.embeddings.create.return_value = CreateEmbeddingResponse(
        model="text-embedding-3-small",
        object="list",
        data=[{"index": 0, "object": "embedding", "embedding": [0.1] * 1536}],
        usage={"prompt_tokens": 8, "total_tokens": 8},
    )
    monkeypatch.setattr(
        document_upload,
        "OpenAI",
        lambda: MagicMock(__enter__=lambda self: sdk, __exit__=lambda *args: None),
    )
    monkeypatch.setattr(backend, "create_engine", lambda: engine)
    monkeypatch.setattr(backend, "create_vector_store", lambda *args: store)
    db = MagicMock()
    db.__enter__.return_value.execute.return_value.fetchone.return_value = (True,)
    monkeypatch.setattr(knowledge_base_documents, "connect_database", lambda: db)
    calls, plans = [], []

    def generate(self, messages, **kwargs):
        schema = kwargs.get("response_format")
        calls.append(getattr(schema, "__name__", "agent"))
        if schema is GroundingReview:
            slides = json.loads(messages[-1].content)
            parsed = GroundingReview(
                points=[
                    PointReview(
                        point_id=p["point_id"],
                        source_conditions=[text],
                        missing_conditions=[],
                        evidence_sufficient=True,
                        supported=True,
                        reason="Controlled offline provider",
                    )
                    for s in slides
                    for p in s["points"]
                ]
            )
        elif schema is AdaptedContent:
            parsed = AdaptedContent(
                key_teaching_points=["Only after preparation, inspect the fixture."]
            )
        elif schema is MeaningReview:
            parsed = MeaningReview(
                meaning_preserved=True,
                omitted_facts=[],
                altered_facts=[],
                added_claims=[],
                reason="Controlled offline provider",
            )
        elif schema is FeedbackInterpretation:
            parsed = FeedbackInterpretation(
                classification="visual_presentation_improvement",
                changes=[
                    FeedbackChange(
                        improvement_type="visual_presentation_improvement",
                        requested_change="Use a composition",
                        screen_numbers=[1],
                    )
                ],
                clarification_question=None,
            )
        elif schema is PresentationPlan:
            plans.append(True)
            parsed = PresentationPlan(
                screens=[
                    ScreenPresentation(
                        screen_number=1,
                        presentation_type="explanation" if len(plans) == 1 else "composition",
                        blocks=[]
                        if len(plans) == 1
                        else [VisualBlock(kind="explanation", point_indices=[1])],
                    )
                ]
            )
        else:
            retrieved = any(getattr(m, "type", "") == "tool" for m in messages)
            if retrieved:
                chunk = next(iter(indexed.values()))
                citation = source_citation({**chunk.metadata, "text": chunk.page_content})
                plan = TrainingPlan(
                    title="Technical draft",
                    overview="For review",
                    learning_objectives=["Inspect after preparation"],
                    modules=[
                        TrainingModule(
                            title="Inspection",
                            estimated_duration_minutes=10,
                            slides=[
                                SlideOutline(
                                    title="Inspection",
                                    key_teaching_points=[text],
                                    citations=[citation],
                                )
                            ],
                        )
                    ],
                )
                tool = {"name": "TrainingPlan", "args": plan.model_dump(), "id": "plan"}
            else:
                tool = {
                    "name": "retrieve_training_evidence",
                    "args": {"query": "Inspection"},
                    "id": "search",
                }
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[tool]))]
            )
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content="", additional_kwargs={"parsed": parsed}))
            ]
        )

    monkeypatch.setattr(ChatOpenAI, "_generate", generate)
    return SimpleNamespace(calls=calls, sdk=sdk, store=store, converter=converter, indexed=indexed)


@contextmanager
def live_http():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(api.create_app(), log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.started
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


def finish(client, started):
    assert started.status_code == 202, started.text
    identifier = started.json()["run_id"]
    for _ in range(500):
        record = client.get(f"/runs/{identifier}").json()
        if record["status"] in {"completed", "failed"}:
            return record
        time.sleep(0.01)
    raise AssertionError("Operation did not finish")


def begin_course(client):
    kb = client.post("/knowledge-bases", json={"name": "Technical API fixture"}).json()
    uploaded = finish(
        client,
        client.post(
            f"/knowledge-bases/{kb['knowledge_base_id']}/uploads",
            files={"file": ("guide.pdf", PDF, "application/pdf")},
        ),
    )
    assert uploaded["status"] == "completed", uploaded
    inputs = {
        "run_id": str(uuid4()),
        "knowledge_base_id": kb["knowledge_base_id"],
        "topic": "Inspection",
        "target_audience": "Technicians",
        "duration_minutes": 10,
    }
    generated = finish(client, client.post("/training-runs", json=inputs))
    assert generated["status"] == "completed", generated
    return kb, uploaded, inputs, generated


def test_entire_workflow_over_real_http_without_nicegui(providers):
    with live_http() as client:
        assert client.get("/openapi.json").status_code == 200
        kb, uploaded, inputs, generated = begin_course(client)
        assert [e["status"] for e in uploaded["events"]] == ["Uploaded", "Processing", "Indexed"]
        docs = client.get(f"/knowledge-bases/{kb['knowledge_base_id']}/documents").json()
        assert docs[0]["document_id"] == uploaded["result"]["source_id"]
        run_id = generated["run_id"]
        result = client.get(f"/runs/{run_id}/result").json()
        assert result == generated["result"]
        assert (
            result["training_request"]["selected_sources"][0]["source_id"]
            == uploaded["result"]["source_id"]
        )
        assert result["lesson"]["screens"][0]["key_teaching_points"] == [
            "Only after preparation, inspect the fixture."
        ]
        calls = len(providers.calls)
        for _ in range(3):
            assert client.get(f"/runs/{run_id}/result").json() == result
            assert client.post("/training-runs", json=inputs).json()["run_id"] == run_id
        assert len(providers.calls) == calls
        saved = client.post(f"/training-runs/{run_id}/draft").json()
        assert client.post(f"/training-runs/{run_id}/draft").json() == saved
        original = Path(f".cache/trainly/training_drafts/{saved['draft_id']}.json").read_bytes()
        assert client.get(f"/drafts/{saved['draft_id']}").json() == saved
        feedback = {
            "run_id": str(uuid4()),
            "feedback": {
                "draft_id": saved["draft_id"],
                "screen_number": 1,
                "feedback_text": "Use a composition",
            },
        }
        proposal = finish(client, client.post("/feedback-runs", json=feedback))
        assert proposal["status"] == "completed", proposal
        identifier = proposal["result"]["proposal_id"]
        revised = client.post(f"/proposals/{identifier}/accept")
        assert revised.status_code == 200, revised.text
        child = revised.json()
        assert child["version_number"] == 2 and child["parent_draft_id"] == saved["draft_id"]
        assert (
            child["lesson"] == saved["lesson"]
            and child["training_request"] == saved["training_request"]
        )
        assert client.post(f"/proposals/{identifier}/accept").json() == child
        assert len(list(Path(".cache/trainly/training_drafts").glob("*.json"))) == 2
        feedback["run_id"] = str(uuid4())
        rejected = finish(client, client.post("/feedback-runs", json=feedback))
        identifier = rejected["result"]["proposal_id"]
        assert client.delete(f"/proposals/{identifier}").json()["status"] == "discarded"
        assert client.post(f"/proposals/{identifier}/accept").status_code == 409
        assert (
            Path(f".cache/trainly/training_drafts/{saved['draft_id']}.json").read_bytes()
            == original
        )
        calls = len(providers.calls)
    with TestClient(api.create_app()) as restarted:
        assert restarted.get(f"/drafts/{child['draft_id']}").json() == child
        assert restarted.get(f"/runs/{run_id}").status_code == 404
        assert len(providers.calls) == calls
    providers.converter.convert.assert_called_once()
    providers.sdk.embeddings.create.assert_called_once()


@pytest.mark.parametrize("operation", ["upload", "generation"])
def test_failures_are_pollable_and_never_restarted(providers, monkeypatch, operation):
    with TestClient(api.create_app()) as client:
        kb = client.post("/knowledge-bases", json={"name": "Failure fixture"}).json()[
            "knowledge_base_id"
        ]
        if operation == "upload":
            process = MagicMock(side_effect=RuntimeError("private provider details"))
            monkeypatch.setattr(api, "process_and_associate_upload", process)
            start = client.post(
                f"/knowledge-bases/{kb}/uploads", files={"file": ("guide.pdf", PDF)}
            )
        else:
            process = MagicMock(side_effect=RuntimeError("private provider details"))
            monkeypatch.setattr(backend, "generate_training_plan", process)
            start = client.post(
                "/training-runs",
                json={
                    "knowledge_base_id": kb,
                    "topic": "Inspection",
                    "target_audience": "Technicians",
                    "duration_minutes": 10,
                },
            )
        record = finish(client, start)
        assert record["status"] == "failed" and "private" not in record["error"]
        for _ in range(3):
            assert client.get(f"/runs/{record['run_id']}").json()["status"] == "failed"
        process.assert_called_once()
        assert client.get(f"/knowledge-bases/{kb}/documents").json() == []
        if operation == "upload":
            assert record["progress"]["source_id"] in record["error"]
            assert len(list(Path(".cache/trainly/uploaded_sources").glob("*.pdf"))) == 1


def test_validation_missing_and_conflicting_ids(providers):
    with TestClient(api.create_app()) as client:
        assert client.post("/knowledge-bases", json={"name": "  "}).status_code == 422
        assert client.get(f"/knowledge-bases/{uuid4()}/documents").status_code == 404
        kb = client.post("/knowledge-bases", json={"name": "Empty"}).json()["knowledge_base_id"]
        assert client.post("/knowledge-bases", json={"name": "Empty"}).status_code == 400
        assert (
            client.post(
                f"/knowledge-bases/{kb}/uploads", files={"file": ("guide.txt", b"text")}
            ).status_code
            == 400
        )
        invalid = finish(
            client,
            client.post(
                f"/knowledge-bases/{kb}/uploads", files={"file": ("guide.pdf", b"invalid")}
            ),
        )
        assert invalid["status"] == "failed" and "not a PDF" in invalid["error"]
        inputs = {
            "run_id": str(uuid4()),
            "knowledge_base_id": kb,
            "topic": "Inspection",
            "target_audience": "Technicians",
            "duration_minutes": 10,
        }
        failed = finish(client, client.post("/training-runs", json=inputs))
        assert failed["status"] == "failed"
        assert client.post("/training-runs", json=inputs).json()["run_id"] == inputs["run_id"]
        assert (
            client.post("/training-runs", json={**inputs, "topic": "Different"}).status_code == 409
        )
        assert (
            client.post("/training-runs", json={**inputs, "duration_minutes": 1.5}).status_code
            == 422
        )


def test_polling_remains_responsive_while_generation_is_running(providers, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def blocked(*args, **kwargs):
        started.set()
        if not release.wait(5):
            raise TimeoutError("Test did not release the worker")
        raise ValueError("Controlled generation failure")

    monkeypatch.setattr(backend, "generate_training_plan", blocked)
    with TestClient(api.create_app()) as client:
        kb = client.post("/knowledge-bases", json={"name": "Progress fixture"}).json()
        inputs = {
            "run_id": str(uuid4()),
            "knowledge_base_id": kb["knowledge_base_id"],
            "topic": "Inspection",
            "target_audience": "Technicians",
            "duration_minutes": 10,
        }
        response = client.post("/training-runs", json=inputs)
        try:
            assert started.wait(2)
            identifier = response.json()["run_id"]
            for _ in range(3):
                assert client.get(f"/runs/{identifier}").json()["status"] == "running"
                assert client.get(f"/runs/{identifier}/result").status_code == 409
            assert client.get("/knowledge-bases").status_code == 200
            assert client.post("/training-runs", json=inputs).status_code == 202
        finally:
            release.set()
        assert finish(client, response)["status"] == "failed"


def test_existing_drafts_and_corrupt_files_remain_readable_without_models(providers):
    with TestClient(api.create_app()) as client:
        _, _, _, generated = begin_course(client)
        saved = client.post(f"/training-runs/{generated['run_id']}/draft").json()
    path = Path(f".cache/trainly/training_drafts/{saved['draft_id']}.json")
    legacy = json.loads(path.read_text())
    for key in ("parent_draft_id", "version_number", "accepted_feedback", "revised_screen_number"):
        legacy.pop(key)
    legacy["training_request"].pop("additional_instructions")
    path.write_text(json.dumps(legacy))
    corrupt_id = uuid4()
    path.with_name(f"{corrupt_id}.json").write_text("not JSON")
    count = len(providers.calls)
    with TestClient(api.create_app()) as client:
        reopened = client.get(f"/drafts/{saved['draft_id']}")
        assert reopened.status_code == 200 and reopened.json() == saved
        listing = client.get("/drafts").json()
        assert len(listing["drafts"]) == 1
        assert listing["unreadable"] == [f"{corrupt_id}.json"]
        assert client.get(f"/drafts/{corrupt_id}").status_code == 400
        assert client.get(f"/drafts/{uuid4()}").status_code == 404
    assert len(providers.calls) == count


def test_backend_import_does_not_load_nicegui():
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-c", "import trainly.api, sys; assert 'nicegui' not in sys.modules"],
        check=True,
        timeout=30,
    )


def test_upload_limit_rejects_without_registering_source(monkeypatch):
    monkeypatch.setattr(api, "MAX_PDF_SIZE", 5)
    register = MagicMock()
    monkeypatch.setattr(api, "register_uploaded_document", register)
    with TestClient(api.create_app()) as client:
        kb = client.post("/knowledge-bases", json={"name": "Size fixture"}).json()
        assert (
            client.post(
                f"/knowledge-bases/{kb['knowledge_base_id']}/uploads",
                files={"file": ("guide.pdf", PDF)},
            ).status_code
            == 413
        )
        assert client.get(f"/knowledge-bases/{kb['knowledge_base_id']}/documents").json() == []
        register.assert_not_called()
