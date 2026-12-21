"""Live gate tests mock provider/database boundaries; never run paid retrieval."""

import copy
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from trainly import retrieval_live as live
from trainly import retrieval_regression as shared
from trainly.embeddings import DIMENSIONS, MODEL


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    forbidden = MagicMock(side_effect=AssertionError("External service call in offline test"))
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    yield
    forbidden.assert_not_called()


def catalog_payload(benchmark):
    return {
        "knowledge_bases": [
            {"knowledge_base_id": d.knowledge_base_id, "name": "Test " + d.dataset}
            for d in benchmark.datasets
        ],
        "knowledge_base_documents": [
            {"knowledge_base_id": d.knowledge_base_id, "document_id": v.source_id}
            for d in benchmark.datasets
            for v in d.source_versions
        ],
        "documents": [
            {
                "source_id": v.source_id,
                "edition": v.edition,
                "sha256": v.pdf_sha256,
                "registered_at": "2025-01-01T00:00:00+00:00",
            }
            for d in benchmark.datasets
            for v in d.source_versions
        ],
    }


@pytest.fixture
def providers(monkeypatch):
    benchmark = shared.load_benchmark()
    for key in live.REQUIRED_CONFIG:
        monkeypatch.setenv(key, "isolated-test-value")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("TRAINLY_LIVE_RETRIEVAL_ENABLED", "true")
    monkeypatch.setenv("TRAINLY_EVAL_CATALOG_JSON", json.dumps(catalog_payload(benchmark)))
    monkeypatch.setenv("TRAINLY_QUERY_EMBEDDING_USD_PER_MILLION", "0.02")
    sdk = MagicMock()
    sdk.embeddings.create.return_value = {"usage": {"prompt_tokens": 7}, "data": [{}]}
    original_client = MagicMock()
    original_client.with_options.return_value = sdk
    store = SimpleNamespace(
        embeddings=SimpleNamespace(
            model=MODEL,
            dimensions=DIMENSIONS,
            client=SimpleNamespace(client=SimpleNamespace(_client=original_client)),
        )
    )
    engine = MagicMock()
    engine.close = AsyncMock()
    monkeypatch.setattr(live, "create_engine", MagicMock(return_value=engine))
    monkeypatch.setattr(live, "create_vector_store", MagicMock(return_value=store))
    indexed = {}
    rankings = {}
    for dataset in benchmark.datasets:
        indexed[dataset.dataset] = {}
        for case in dataset.cases:
            ids = list(case.candidate_relevant_chunk_ids)
            ids += [
                f"{dataset.source_versions[0].source_id}:fixture-padding-{i}" for i in range(12)
            ]
            ids = list(dict.fromkeys(ids))[:12]
            rows = []
            for chunk in ids:
                version = next(
                    v for v in dataset.source_versions if v.source_id == chunk.partition(":")[0]
                )
                row = {
                    **version.model_dump(),
                    "chunk_id": chunk,
                    "embedding_model": MODEL,
                    "text": "Clearly synthetic provider-boundary evidence.",
                    "similarity": 0.75,
                }
                rows.append(row)
                indexed[dataset.dataset][chunk] = copy.deepcopy(row)
            rankings[case.query] = rows
    preflight = MagicMock(return_value=indexed)
    monkeypatch.setattr(live, "preflight_index", preflight)

    def retrieve(query, passed_store, *, source_versions):
        assert passed_store is store
        store.embeddings.client.client.create(model=MODEL, input=["one query"])
        return copy.deepcopy(rankings[query])

    retrieval = MagicMock(side_effect=retrieve)
    monkeypatch.setattr(live, "retrieve_chunks", retrieval)
    return SimpleNamespace(
        benchmark=benchmark,
        sdk=sdk,
        original_client=original_client,
        engine=engine,
        store=store,
        indexed=indexed,
        rankings=rankings,
        retrieval=retrieval,
        preflight=preflight,
    )


def test_live_runs_73_queries_once_using_production_interface_and_shared_scoring(
    providers, monkeypatch
):
    blocked = MagicMock(side_effect=AssertionError("Live gate must not load replay candidates"))
    monkeypatch.setattr(shared, "load_fixtures", blocked)
    monkeypatch.setattr(shared, "replay_candidates", blocked)
    scorer = MagicMock(wraps=shared.score_case)
    monkeypatch.setattr(shared, "score_case", scorer)
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "Retrieval-related PR")
    assert report["status"] == "passed"
    assert report["case_count"] == 73 and scorer.call_count == 73
    assert report["review_status"] == "pending_human_review"
    assert report["usage"]["api_calls"] == providers.retrieval.call_count == 73
    assert report["usage"]["input_tokens"] == 73 * 7
    assert report["usage"]["estimated_cost_usd"] == pytest.approx(511 * 0.02 / 1_000_000)
    assert [call.args[0] for call in providers.retrieval.call_args_list] == [
        c.query for d in providers.benchmark.datasets for c in d.cases
    ]
    offset = 0
    for dataset in providers.benchmark.datasets:
        for _ in dataset.cases:
            assert providers.retrieval.call_args_list[offset].kwargs == {
                "source_versions": [v.model_dump() for v in dataset.source_versions]
            }
            offset += 1
    providers.original_client.with_options.assert_called_once_with(max_retries=0, timeout=30)
    providers.preflight.assert_called_once()
    providers.engine.close.assert_awaited_once()
    providers.sdk.close.assert_called_once()
    blocked.assert_not_called()


@pytest.mark.parametrize("missing", list(live.REQUIRED_CONFIG))
def test_missing_configuration_fails_before_database_or_paid_calls(providers, monkeypatch, missing):
    monkeypatch.delenv(missing)
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "failed" and missing in report["errors"][0]
    assert report["usage"]["api_calls"] == 0
    providers.preflight.assert_not_called()
    providers.retrieval.assert_not_called()


def test_operator_activation_is_required(providers, monkeypatch):
    monkeypatch.setenv("TRAINLY_LIVE_RETRIEVAL_ENABLED", "false")
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "failed" and "not been enabled" in report["errors"][0]
    providers.preflight.assert_not_called()


@pytest.mark.parametrize("value", ["nan", "inf", "-.01", "0", "unknown"])
def test_invalid_price_configuration_fails_before_requests(providers, monkeypatch, value):
    monkeypatch.setenv("TRAINLY_QUERY_EMBEDDING_USD_PER_MILLION", value)
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "failed" and report["usage"]["api_calls"] == 0


def test_missing_optional_price_is_unavailable_not_zero(providers, monkeypatch):
    monkeypatch.delenv("TRAINLY_QUERY_EMBEDDING_USD_PER_MILLION")
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "passed"
    assert report["usage"]["estimated_cost_usd"] is None


@pytest.mark.parametrize("mutation", ["membership", "version", "newer_version", "missing_catalog"])
def test_catalog_identity_and_latest_versions_are_checked(providers, mutation):
    data = catalog_payload(providers.benchmark)
    if mutation == "membership":
        data["knowledge_base_documents"].pop()
    elif mutation == "version":
        data["documents"][0]["edition"] = "incompatible"
    elif mutation == "newer_version":
        newer = {
            **data["documents"][0],
            "sha256": "b" * 64,
            "registered_at": "2026-01-01T00:00:00+00:00",
        }
        data["documents"].append(newer)
    else:
        data["knowledge_bases"].pop()
    with pytest.raises(live.LiveEvaluationError, match="Catalog identity"):
        live.validate_catalog(providers.benchmark, json.dumps(data))


def test_index_preflight_failure_stops_all_queries(providers):
    providers.preflight.side_effect = live.LiveEvaluationError("Missing indexed corpus: apple")
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "failed" and "apple" in report["errors"][0]
    assert report["usage"]["api_calls"] == 0
    providers.retrieval.assert_not_called()


def test_provider_error_is_sanitized_and_evaluation_is_incomplete(providers):
    secret = "private-key-and-document-content"
    providers.sdk.embeddings.create.side_effect = RuntimeError(secret)
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "failed" and "penguin R01" in report["errors"][0]
    assert secret not in json.dumps(report)
    assert report["usage"]["api_calls"] == providers.retrieval.call_count == 1
    assert "metrics" not in report


def test_missing_fresh_embedding_cannot_pass(providers):
    providers.retrieval.side_effect = lambda query, *args, **kwargs: providers.rankings[query]
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "failed" and report["usage"]["api_calls"] == 0
    assert "one fresh embedding" in report["errors"][0]


def test_live_uses_the_same_blocking_thresholds(providers, monkeypatch):
    monkeypatch.setattr(shared, "score_case", lambda *args: dict.fromkeys(shared.METRICS, 0.0))
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "failed" and len(report["errors"]) == 3
    assert report["usage"]["api_calls"] == 73


def test_budget_limits_calls_and_never_retries():
    client = MagicMock()
    client.create.return_value = {"usage": {"prompt_tokens": 3}}
    budget = live.EmbeddingBudget(client, None)
    for _ in range(73):
        budget.query_calls = 0
        budget.create(input=["one"])
    budget.query_calls = 0
    with pytest.raises(live.LiveEvaluationError, match="budget exceeded"):
        budget.create(input=["one"])
    assert client.create.call_count == budget.api_calls == 73
    assert budget.usage()["input_tokens"] == 219


def test_multiple_embeddings_in_one_query_or_batch_are_blocked():
    client = MagicMock()
    client.create.return_value = {"usage": {"prompt_tokens": 3}}
    budget = live.EmbeddingBudget(client, None)
    with pytest.raises(live.LiveEvaluationError, match="one query"):
        budget.create(input=["a", "b"])
    client.create.assert_not_called()
    budget.create(input=["a"])
    with pytest.raises(live.LiveEvaluationError, match="budget exceeded"):
        budget.create(input=["a"])
    assert client.create.call_count == 1


@pytest.mark.parametrize("mutation", ["empty", "foreign", "version", "score", "short"])
def test_invalid_retrieved_results_fail_closed(providers, mutation):
    case = providers.benchmark.datasets[0].cases[0]
    rows = providers.rankings[case.query]
    if mutation == "empty":
        rows[0]["text"] = " "
    elif mutation == "foreign":
        rows[0]["chunk_id"] = "foreign:chunk"
    elif mutation == "version":
        rows[0]["pdf_sha256"] = "f" * 64
    elif mutation == "score":
        rows[0]["similarity"] = float("nan")
    else:
        rows.pop()
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "failed"
    assert report["usage"]["api_calls"] == 1


@pytest.fixture
def sql_preflight(monkeypatch):
    benchmark = shared.load_benchmark()
    original = benchmark.datasets[0]
    case = original.cases[0]
    source = next(
        v
        for v in original.source_versions
        if v.source_id == case.candidate_relevant_chunk_ids[0].partition(":")[0]
    )
    dataset = original.model_copy(
        update={
            "cases": [case],
            "source_versions": [source],
            "chunk_count": len(case.candidate_relevant_chunk_ids),
        }
    )
    benchmark = benchmark.model_copy(update={"datasets": [dataset]})
    rows = [
        ({**source.model_dump(), "chunk_id": chunk, "embedding_model": MODEL}, DIMENSIONS, True)
        for chunk in case.candidate_relevant_chunk_ids
    ]
    connection = MagicMock()
    connect = MagicMock()
    connect.return_value.__enter__.return_value = connection
    monkeypatch.setattr(live, "connect_database", connect)
    permissions = MagicMock()
    permissions.fetchone.return_value = (True,) * 5
    selected = MagicMock()
    selected.fetchall.return_value = rows
    connection.execute.side_effect = [MagicMock(), permissions, selected]
    return SimpleNamespace(
        benchmark=benchmark,
        rows=rows,
        connection=connection,
        permissions=permissions,
        selected=selected,
        source=source,
    )


def test_preflight_uses_read_only_role_exact_versions_and_model_filters(sql_preflight):
    data = sql_preflight
    result = live.preflight_index(data.benchmark, "evaluation")
    assert len(result["penguin"]) == len(data.rows)
    assert data.connection.execute.call_args_list[0].args == ("BEGIN READ ONLY",)
    privilege_query = str(data.connection.execute.call_args_list[1].args[0])
    assert (
        "default_transaction_read_only" in privilege_query
        and "has_table_privilege" in privilege_query
    )
    query, params = data.connection.execute.call_args_list[2].args
    assert "pdf_sha256" in str(query) and "vector_dims" in str(query)
    assert params[0] == MODEL
    assert json.loads(params[1]) == [data.source.model_dump()]


@pytest.mark.parametrize(
    "condition", ["writer", "missing", "dimensions", "empty", "model", "labels", "metadata"]
)
def test_incompatible_indexes_are_rejected_before_embeddings(sql_preflight, condition):
    data = sql_preflight
    if condition == "writer":
        data.permissions.fetchone.return_value = (True, True, True, False, True)
    elif condition == "missing":
        data.selected.fetchall.return_value = []
    elif condition == "dimensions":
        meta, _, nonempty = data.rows[0]
        data.rows[0] = (meta, 1024, nonempty)
    elif condition == "empty":
        meta, dim, _ = data.rows[0]
        data.rows[0] = (meta, dim, False)
    elif condition == "model":
        data.rows[0][0]["embedding_model"] = "another-model"
    elif condition == "labels":
        data.rows[0][0]["chunk_id"] = data.source.source_id + ":missing-label"
    else:
        data.rows[0] = ("invalid metadata", DIMENSIONS, True)
    with pytest.raises(live.LiveEvaluationError):
        live.preflight_index(data.benchmark, "evaluation")


def test_summary_contains_trigger_baseline_usage_and_no_document_contents(
    providers, tmp_path, monkeypatch, capsys
):
    report = live.run_live(
        shared.BENCHMARK, shared.BASELINE, "Retrieval-related PR (2 changed paths)"
    )
    monkeypatch.setattr(live, "run_live", lambda *args: report)
    monkeypatch.setattr(sys, "argv", ["retrieval_live"])
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    live.main()
    text = summary.read_text()
    assert "Live retrieval quality gate" in text and "73/73" in text
    assert "Retrieval-related PR" in text and "baseline" in text
    assert "511" in text and "Duration:" in text and "73/73" in text
    assert "Clearly synthetic provider-boundary evidence" not in text
    assert "Clearly synthetic provider-boundary evidence" not in capsys.readouterr().out


def test_workflow_exposes_secrets_only_in_protected_trusted_live_step():
    content = Path(".github/workflows/ci.yml").read_text()
    job = content.split("  live-retrieval:")[1].split("  ci-status:")[0]
    prefix, run = job.split("      - name: Run live retrieval quality gate")
    assert "secrets.OPENAI_API_KEY" not in prefix
    assert "head.repo.full_name == github.repository" in prefix
    assert "author_association" in prefix
    assert "environment: retrieval-evaluation" in prefix and "timeout-minutes: 15" in prefix
    assert "TRAINLY_LIVE_RETRIEVAL_ENABLED" in prefix and "exit 1" in prefix
    assert "secrets.OPENAI_API_KEY" in run and "TRAINLY_EVAL_CATALOG_JSON" in run
    assert "pull_request_target" not in content
    assert "false &&" in content.split("  ai-evaluations:")[1]


@pytest.mark.parametrize("flag", range(5))
def test_every_read_only_privilege_guard_is_required(sql_preflight, flag):
    privileges = [True] * 5
    privileges[flag] = False
    sql_preflight.permissions.fetchone.return_value = tuple(privileges)
    with pytest.raises(live.LiveEvaluationError, match="restricted and read-only"):
        live.preflight_index(sql_preflight.benchmark, "evaluation")


def test_database_errors_never_expose_credentials(sql_preflight):
    sql_preflight.connection.execute.side_effect = RuntimeError("password-secret-and-document")
    with pytest.raises(live.LiveEvaluationError) as error:
        live.preflight_index(sql_preflight.benchmark, "evaluation")
    assert "password-secret-and-document" not in str(error.value)
    assert "RuntimeError" in str(error.value)


def test_query_model_compatibility_is_checked_before_embeddings(providers):
    providers.store.embeddings.dimensions = 1024
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "failed" and "incompatible" in report["errors"][0]
    assert report["usage"]["api_calls"] == 0
    providers.retrieval.assert_not_called()


def test_failed_runs_identify_uncompleted_queries(providers):
    providers.sdk.embeddings.create.side_effect = RuntimeError("provider unavailable")
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["status"] == "failed"
    assert sum(len(ids) for ids in report["uncompleted_queries"].values()) == 73
    assert "Queries without successful retrieval results" in shared.markdown_summary(report)


def test_current_production_settings_are_reported_without_overrides(providers, monkeypatch):
    monkeypatch.setattr(shared.config, "HYBRID_WEIGHTS", (0.7, 0.3))
    monkeypatch.setattr(shared.config, "HYBRID_RRF_C", 55)
    report = live.run_live(shared.BENCHMARK, shared.BASELINE, "required")
    assert report["production_configuration"]["weights"] == (0.7, 0.3)
    assert report["production_configuration"]["rrf_c"] == 55
