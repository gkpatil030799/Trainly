"""Offline telemetry contracts; in-memory traces do not prove Cloud delivery or pricing."""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from langchain_core.callbacks import BaseCallbackHandler, CallbackManager
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from trainly import tracing, training_agent, training_tools
from trainly.training_design import TrainingPlan, TrainingRequest
from trainly.training_evaluation import ExecutionTrace, evaluate_audit
from trainly.training_validation import GroundingReview


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_TRACING_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr("httpx.Client.send", MagicMock(side_effect=AssertionError("No network")))
    monkeypatch.setattr(
        "requests.Session.send", MagicMock(side_effect=AssertionError("No network"))
    )


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test-" + uuid4().hex)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-not-real")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.invalid")


@pytest.fixture
def observation(configured, monkeypatch):
    span = MagicMock()
    manager = MagicMock()
    manager.__enter__.return_value = span
    client = MagicMock()
    client.start_as_current_observation.return_value = manager
    get_client = MagicMock(return_value=client)
    handler = BaseCallbackHandler()
    monkeypatch.setattr(tracing, "Langfuse", get_client)
    monkeypatch.setattr(tracing, "CallbackHandler", MagicMock(return_value=handler))
    return client, manager, span, handler, get_client


@pytest.mark.parametrize(
    "missing", ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"]
)
def test_partial_configuration_never_initializes_sdk(configured, monkeypatch, missing):
    monkeypatch.delenv(missing)
    get_client = MagicMock(side_effect=AssertionError("Disabled"))
    monkeypatch.setattr(tracing, "Langfuse", get_client)
    with tracing.training_trace({"topic": "Technical example"}) as result:
        assert result == (None, None)
    get_client.assert_not_called()


@pytest.mark.parametrize("disabled", ["false", "FALSE", "0", "no", "off"])
def test_explicit_disable(configured, monkeypatch, disabled):
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", disabled)
    with tracing.training_trace({}) as result:
        assert result == (None, None)


def test_callback_created_after_parent_is_entered(observation, monkeypatch):
    client, manager, span, handler, _ = observation
    entered = []
    manager.__enter__.side_effect = lambda: (entered.append(True), span)[1]

    def create_handler(**kwargs):
        assert entered
        return handler

    monkeypatch.setattr(tracing, "CallbackHandler", create_handler)
    with tracing.training_trace({"topic": "Original request"}) as result:
        assert result == (span, handler)
        tracing.update_training_trace(span, output={"title": "Draft"})
    client.start_as_current_observation.assert_called_once_with(
        as_type="span", name="training-design", input={"topic": "Original request"}
    )
    span.update.assert_called_once_with(output={"title": "Draft"})
    manager.__exit__.assert_called_once_with(None, None, None)
    assert handler.raise_error is False


@pytest.mark.parametrize("stage", ["client", "start", "enter", "handler", "update", "exit"])
def test_telemetry_failure_never_repeats_body_or_logs_secret(
    observation, monkeypatch, caplog, stage
):
    client, manager, span, _, get_client = observation
    failure = RuntimeError("secret-value-must-not-be-logged")
    if stage == "client":
        get_client.side_effect = failure
    elif stage == "start":
        client.start_as_current_observation.side_effect = failure
    elif stage == "enter":
        manager.__enter__.side_effect = failure
    elif stage == "handler":
        monkeypatch.setattr(tracing, "CallbackHandler", MagicMock(side_effect=failure))
    elif stage == "update":
        span.update.side_effect = failure
    else:
        manager.__exit__.side_effect = failure
    body = MagicMock(return_value="training result")
    with tracing.training_trace({}) as (active, _):
        assert body() == "training result"
        tracing.update_training_trace(active, output="result")
    body.assert_called_once()
    assert "secret-value" not in caplog.text


@pytest.mark.parametrize("cleanup", ["raises", "suppresses"])
def test_real_error_preserved_when_telemetry_cleanup_fails_or_suppresses(observation, cleanup):
    _, manager, span, _, _ = observation
    error = ValueError("real training failure")
    if cleanup == "raises":
        manager.__exit__.side_effect = RuntimeError("export failed")
        span.update.side_effect = RuntimeError("update failed")
    else:
        manager.__exit__.return_value = True
    with pytest.raises(ValueError) as caught, tracing.training_trace({}):
        raise error
    assert caught.value is error


@pytest.mark.parametrize("manager", [False, True])
def test_existing_callbacks_and_config_are_preserved(observation, manager):
    handler = observation[3]
    existing = BaseCallbackHandler()
    callbacks = CallbackManager([existing]) if manager else [existing]
    config = {
        "callbacks": callbacks,
        "tags": ["existing"],
        "metadata": {"request": "original"},
        "recursion_limit": 17,
    }
    merged = tracing.add_trace_callback(config, handler)
    assert merged["tags"] == ["existing"]
    assert merged["metadata"] == {"request": "original"}
    assert merged["recursion_limit"] == 17
    actual = merged["callbacks"].handlers if manager else merged["callbacks"]
    assert existing in actual and handler in actual
    original = callbacks.handlers if manager else callbacks
    assert original == [existing]
    assert tracing.add_trace_callback(config, None) is config


@pytest.fixture
def example():
    source = {"source_id": "technical", "edition": "", "pdf_sha256": "a" * 64}
    chunk = {
        **source,
        "chunk_id": "technical:1",
        "source_pages": [2],
        "text": "Inspect the fixture only after preparation.",
    }
    citation = {k: v for k, v in chunk.items() if k != "text"}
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
            "evidence_gaps": [],
            "modules": [
                {
                    "title": "Inspection",
                    "estimated_duration_minutes": 10,
                    "slides": [
                        {
                            "title": "Inspect",
                            "key_teaching_points": ["Inspect the fixture."],
                            "citations": [citation],
                        }
                    ],
                }
            ],
        }
    )
    return request, chunk, plan


@pytest.fixture
def memory_tracing(configured, monkeypatch):
    import os

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    client = Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key="sk-lf-not-real",
        base_url="https://langfuse.invalid",
        tracer_provider=provider,
        span_exporter=exporter,
    )
    monkeypatch.setattr(tracing, "Langfuse", lambda **kwargs: client)
    yield client, exporter
    client.flush()
    client.shutdown()


@pytest.fixture
def fake_provider(example, monkeypatch):
    _, chunk, plan = example
    revised = plan.model_copy(deep=True)
    revised.modules[0].slides[0].key_teaching_points = [chunk["text"]]
    calls = []

    def generate(self, messages, **kwargs):
        schema = kwargs.get("response_format")
        if schema is GroundingReview:
            review_number = calls.count("verification")
            calls.append("verification")
            response = GroundingReview.model_validate(
                {
                    "points": [
                        {
                            "point_id": "0:0:0",
                            "source_conditions": [chunk["text"]],
                            "missing_conditions": ["Preparation prerequisite"]
                            if review_number == 0
                            else [],
                            "evidence_sufficient": True,
                            "supported": review_number > 0,
                            "reason": "Controlled offline decision",
                        }
                    ]
                }
            )
            message = AIMessage(content="", additional_kwargs={"parsed": response})
        elif schema is TrainingPlan:
            calls.append("revision")
            message = AIMessage(content="", additional_kwargs={"parsed": revised})
        else:
            calls.append("draft")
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
        message.usage_metadata = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        message.response_metadata = {"model_name": "gpt-5-mini-2025-08-07"}
        return ChatResult(generations=[ChatGeneration(message=message)])

    monkeypatch.setattr(ChatOpenAI, "_generate", generate)
    retrieve = MagicMock(return_value=[chunk])
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    model = ChatOpenAI(model="gpt-5-mini-2025-08-07", api_key="not-real")
    return model, calls, retrieve


@pytest.mark.parametrize("background", [False, True])
def test_real_callbacks_link_draft_tool_verification_revision_and_audit(
    memory_tracing, example, fake_provider, tmp_path, background
):
    client, exporter = memory_tracing
    request, chunk, _ = example
    model, calls, retrieve = fake_provider
    existing = BaseCallbackHandler()
    audit_path, trace_path = tmp_path / "audit.json", tmp_path / "trace.json"

    def run():
        return training_agent.design_training(
            request,
            MagicMock(),
            model,
            audit_path=audit_path,
            trace_path=trace_path,
            config={"callbacks": [existing], "tags": ["caller"]},
        )

    if background:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(run).result(timeout=30)
    else:
        result = run()
    client.flush()
    spans = exporter.get_finished_spans()
    parents = [s for s in spans if s.name == "training-design"]
    assert len(parents) == 1
    parent = parents[0]
    descendants = [s for s in spans if s is not parent]
    assert descendants
    assert all(s.context.trace_id == parent.context.trace_id for s in descendants)
    assert all(s.parent is not None for s in descendants)
    assert "retrieve_training_evidence" in [s.name for s in descendants]
    assert calls == ["draft", "draft", "verification", "revision", "verification"]
    assert (
        len(
            [
                s
                for s in descendants
                if s.attributes.get("langfuse.observation.type") == "generation"
            ]
        )
        == 5
    )
    assert json.loads(parent.attributes["langfuse.observation.input"]) == request.model_dump()
    assert json.loads(parent.attributes["langfuse.observation.output"]) == result.model_dump()
    assert result.modules[0].slides[0].key_teaching_points == [chunk["text"]]
    retrieve.assert_called_once()
    audit = json.loads(audit_path.read_text())
    trace = ExecutionTrace.model_validate_json(trace_path.read_text())
    case = {
        "case_id": "technical",
        "request": request.model_dump(),
        "review_status": "human_reviewed",
        "required_concepts": [
            {
                "objective_id": "inspect",
                "learning_objective": "Inspection",
                "review_status": "human_reviewed",
            }
        ],
    }
    metrics = evaluate_audit(case, audit, trace=trace)["retrieval_tool_metrics"]
    assert metrics["status"] == "observed"
    assert metrics["retrieval_calls"] == 1
    assert audit["revision_attempts"] == 1
    generations = [
        s for s in descendants if s.attributes.get("langfuse.observation.type") == "generation"
    ]
    assert all(s.end_time >= s.start_time for s in generations)
    assert all(
        "gpt-5-mini" in str(s.attributes.get("langfuse.observation.model.name"))
        for s in generations
    )
    for generation in generations:
        usage = json.loads(generation.attributes["langfuse.observation.usage_details"])
        assert usage["input"] == 10
        assert usage["output"] == 5
        assert generation.attributes.get("langfuse.observation.input")
        assert generation.attributes.get("langfuse.observation.output")
    # Prices are inferred by Cloud, not fabricated by this implementation or test.
    assert all("langfuse.observation.cost_details" not in s.attributes for s in generations)


def test_disabled_tracing_keeps_training_and_audit_operational(
    example, fake_provider, tmp_path, monkeypatch
):
    request, _, _ = example
    model, calls, _ = fake_provider
    get_client = MagicMock(side_effect=AssertionError("Tracing disabled"))
    monkeypatch.setattr(tracing, "Langfuse", get_client)
    result = training_agent.design_training(
        request, MagicMock(), model, audit_path=tmp_path / "run.json"
    )
    assert result
    assert len(calls) == 5
    get_client.assert_not_called()


@pytest.mark.parametrize("stage", ["setup", "update", "cleanup", "merge"])
def test_full_training_runs_once_despite_telemetry_failure(
    observation, example, fake_provider, tmp_path, monkeypatch, stage
):
    _, manager, span, _, get_client = observation
    if stage == "setup":
        get_client.side_effect = RuntimeError("Telemetry unavailable")
    elif stage == "update":
        span.update.side_effect = RuntimeError("Telemetry unavailable")
    elif stage == "cleanup":
        manager.__exit__.side_effect = RuntimeError("Telemetry unavailable")
    else:
        monkeypatch.setattr(
            tracing, "merge_configs", MagicMock(side_effect=RuntimeError("Telemetry"))
        )
    request, chunk, _ = example
    model, calls, retrieve = fake_provider
    path = tmp_path / "audit.json"
    result = training_agent.design_training(request, MagicMock(), model, audit_path=path)
    assert result.modules[0].slides[0].key_teaching_points == [chunk["text"]]
    assert len(calls) == 5
    retrieve.assert_called_once()
    assert json.loads(path.read_text())["final_plan"] == result.model_dump()


def test_callback_event_failure_does_not_repeat_training(
    observation, example, fake_provider, tmp_path, monkeypatch
):
    handler = observation[3]
    on_end = MagicMock(side_effect=RuntimeError("Telemetry callback failed"))
    monkeypatch.setattr(handler, "on_llm_end", on_end)
    request, _, _ = example
    model, calls, retrieve = fake_provider
    assert training_agent.design_training(
        request, MagicMock(), model, audit_path=tmp_path / "audit.json"
    )
    assert len(calls) == 5
    retrieve.assert_called_once()
    assert on_end.call_count == 5


def test_real_training_error_is_recorded_and_raised_without_retry(
    memory_tracing, example, monkeypatch, tmp_path
):
    client, exporter = memory_tracing
    error = RuntimeError("Provider unavailable")
    generate = MagicMock(side_effect=error)
    monkeypatch.setattr(ChatOpenAI, "_generate", generate)
    request, _, _ = example
    model = ChatOpenAI(model="gpt-5-mini-2025-08-07", api_key="not-real")
    with pytest.raises(RuntimeError) as caught:
        training_agent.design_training(
            request, MagicMock(), model, audit_path=tmp_path / "audit.json"
        )
    assert caught.value is error
    generate.assert_called_once()
    client.flush()
    spans = exporter.get_finished_spans()
    parent = next(s for s in spans if s.name == "training-design")
    assert parent.attributes["langfuse.observation.level"] == "ERROR"
    assert parent.attributes["langfuse.observation.status_message"] == "RuntimeError"
    assert all(s.context.trace_id == parent.context.trace_id for s in spans)


def test_missing_usage_is_not_replaced_with_zero_cost(
    memory_tracing, example, fake_provider, monkeypatch, tmp_path
):
    client, exporter = memory_tracing
    original_generate = ChatOpenAI._generate

    def without_usage(*args, **kwargs):
        result = original_generate(*args, **kwargs)
        for generation in result.generations:
            generation.message.usage_metadata = None
        return result

    monkeypatch.setattr(ChatOpenAI, "_generate", without_usage)
    request, _, _ = example
    model, _, _ = fake_provider
    training_agent.design_training(request, MagicMock(), model, audit_path=tmp_path / "audit.json")
    client.flush()
    generations = [
        s
        for s in exporter.get_finished_spans()
        if s.attributes.get("langfuse.observation.type") == "generation"
    ]
    assert len(generations) == 5
    assert all(
        s.attributes.get("langfuse.observation.usage_details") in (None, "{}") for s in generations
    )
    assert all("langfuse.observation.cost_details" not in s.attributes for s in generations)


def test_callbacks_do_not_leak_to_unrelated_model_calls(
    memory_tracing, example, fake_provider, tmp_path
):
    client, exporter = memory_tracing
    request, _, _ = example
    model, _, _ = fake_provider
    training_agent.design_training(request, MagicMock(), model, audit_path=tmp_path / "audit.json")
    client.flush()
    count = len(exporter.get_finished_spans())
    model.invoke("Separate model call outside Training Design")
    client.flush()
    assert len(exporter.get_finished_spans()) == count


def test_fresh_project_is_initialized_before_callback_lookup(configured, monkeypatch):
    from langchain_core.runnables import RunnableLambda

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    clients = []

    def initialize():
        client = Langfuse(tracer_provider=provider, span_exporter=exporter)
        clients.append(client)
        return client

    monkeypatch.setattr(tracing, "Langfuse", initialize)
    try:
        with tracing.training_trace({"topic": "Fresh startup"}) as (parent, handler):
            assert parent is not None and handler is not None
            assert len(clients) == 1
            assert (
                RunnableLambda(lambda value: value).invoke(
                    "result", config={"callbacks": [handler]}
                )
                == "result"
            )
        clients[0].flush()
        spans = exporter.get_finished_spans()
        root = next(s for s in spans if s.name == "training-design")
        assert len(spans) == 2
        child = next(s for s in spans if s is not root)
        assert child.parent.span_id == root.context.span_id
        assert child.context.trace_id == root.context.trace_id
    finally:
        for client in clients:
            client.shutdown()
