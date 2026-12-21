"""Hybrid ranking/cache checks with real BM25/RRF and mocked external boundaries."""

import asyncio
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_postgres import PGEngine, PGVectorStore
from sqlalchemy import URL
from sqlalchemy.dialects import postgresql

from trainly import hybrid_retrieval as hybrid
from trainly import retrieval
from trainly.config import retrieval_mode
from trainly.embeddings import MODEL
from trainly.training_design import SourceVersion
from trainly.training_tools import create_retrieval_tool
from trainly.training_validation import source_citation


def document(number, **metadata):
    return Document(
        id=f"vector-{number}",
        page_content=f"Source evidence {number}. turbine oil inspection",
        metadata={
            "chunk_id": f"chunk-{number}",
            "source_id": "selected",
            "edition": "",
            "pdf_sha256": "a" * 64,
            "source_pages": [2],
            "section_headings": ["Inspection"],
            "embedding_model": MODEL,
            "token_count": 15,
            **metadata,
        },
    )


def selected_rows(state, parameters):
    base = json.loads(parameters["base"])
    versions = json.loads(parameters["versions"]) if parameters["versions"] is not None else None
    return [
        d
        for d in state["rows"]
        if all(d.metadata.get(k) == v for k, v in base.items())
        and (
            versions is None
            or any(all(d.metadata.get(k) == v for k, v in source.items()) for source in versions)
        )
    ]


def signature(state, rows):
    return len(rows), repr([(d.id, state["epochs"].get(d.id, 1)) for d in rows])


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.delenv("TRAINLY_RETRIEVAL_MODE", raising=False)
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    hybrid._cache.clear()
    state = {
        "rows": [document(i) for i in range(45)],
        "epochs": {},
        "loads": 0,
        "snapshots": 0,
        "score_reads": 0,
        "semantic_limit": None,
    }
    engine = MagicMock(spec=PGEngine)
    engine._pool = MagicMock()
    engine._pool.url = URL.create(
        "postgresql+psycopg",
        username="user",
        password="private-password",
        host="localhost",
        database="database",
    )
    engine._pool.dialect = postgresql.dialect()
    engine._run_as_sync.side_effect = asyncio.run
    store = MagicMock(spec=PGVectorStore)
    store.embeddings.embed_query.return_value = [0.1, 0.2]
    hybrid.register_store(store, engine, "index_schema", "trainly_vectors")

    async def snapshot(scope, parameters, known):
        state["snapshots"] += 1
        rows = selected_rows(state, parameters)
        version = signature(state, rows)
        if version == known:
            return version, None
        state["loads"] += 1
        time.sleep(0.002)  # Exercise simultaneous cold-cache access.
        return version, copy.deepcopy(rows)

    async def current(scope, filters):
        rows = selected_rows(state, hybrid._filter_parameters(filters))
        return signature(state, rows)

    async def scores(scope, filters, ids, embedding):
        state["score_reads"] += 1
        assert embedding == [0.1, 0.2]
        allowed = {d.id for d in selected_rows(state, hybrid._filter_parameters(filters))}
        return {key: 0.42 for key in ids if key in allowed}

    def semantic(embedding, *, k, filter):
        assert embedding == [0.1, 0.2]
        rows = selected_rows(state, hybrid._filter_parameters(filter))
        if state["semantic_limit"] is not None:
            rows = rows[: state["semantic_limit"]]
        return [(copy.deepcopy(d), 0.1 + i / 1000) for i, d in enumerate(rows[:k])]

    store.similarity_search_with_score_by_vector.side_effect = semantic
    monkeypatch.setattr(hybrid, "_snapshot", snapshot)
    monkeypatch.setattr(hybrid, "_current_signature", current)
    monkeypatch.setattr(hybrid, "_missing_scores", scores)
    yield store, engine, state
    hybrid._cache.clear()


def test_default_is_hybrid_and_one_embedding_feeds_both_searches(backend):
    store, _, state = backend
    assert retrieval_mode() == "hybrid"
    result = retrieval.retrieve_chunks("turbine oil", store)
    assert len(result) == 12 and len({c["chunk_id"] for c in result}) == 12
    store.embeddings.embed_query.assert_called_once_with("turbine oil")
    store.similarity_search_with_score_by_vector.assert_called_once_with(
        [0.1, 0.2], k=30, filter={"embedding_model": MODEL}
    )
    store.similarity_search_with_relevance_scores.assert_not_called()
    assert state["loads"] == 1
    assert all(
        c["similarity"] == pytest.approx(0.9 - int(c["chunk_id"].split("-")[1]) / 1000)
        for c in result
    )
    assert "rrf_score" not in result[0]


def test_weighted_fusion_uses_official_rrf_and_chunk_identity():
    a, b, c = [document(i) for i in range(3)]
    for d in [a, b, c]:
        d.page_content = "Identical content, separate indexed identities"
    result = hybrid._fuse("q", [a, b, c], [c, b, a])
    assert [d.id for d in result] == [a.id, b.id, c.id]
    with patch.object(hybrid, "EnsembleRetriever") as ensemble:
        ensemble.return_value.invoke.return_value = []
        hybrid._fuse("q", [a], [b])
    assert ensemble.call_args.kwargs["weights"] == [0.8, 0.2]
    assert ensemble.call_args.kwargs["c"] == 60
    assert ensemble.call_args.kwargs["id_key"] == "chunk_id"


@pytest.mark.parametrize("top_k,candidates", [(1, 30), (12, 30), (35, 35), (100, 45)])
def test_top_k_expands_candidates_and_respects_small_corpora(backend, top_k, candidates):
    store, _, _ = backend
    result = retrieval.retrieve_chunks("oil", store, top_k=top_k)
    assert len(result) == min(top_k, 45)
    assert store.similarity_search_with_score_by_vector.call_args.kwargs["k"] == candidates
    store.embeddings.embed_query.assert_called_once()


def test_duplicate_ids_expand_candidates_without_another_embedding(backend, monkeypatch):
    store, _, state = backend
    state["rows"] = [
        document(i, chunk_id="duplicate" if i < 35 else f"chunk-{i}") for i in range(50)
    ]
    monkeypatch.setattr(
        hybrid.BM25Retriever, "invoke", lambda self, *args, **kw: self.docs[: self.k]
    )
    result = retrieval.retrieve_chunks("oil", store)
    assert len(result) == len({c["chunk_id"] for c in result}) == 12
    assert [c.kwargs["k"] for c in store.similarity_search_with_score_by_vector.call_args_list] == [
        30,
        50,
    ]
    store.embeddings.embed_query.assert_called_once()


def test_cache_reuse_does_not_reload_corpus_text(backend):
    store, _, state = backend
    retrieval.retrieve_chunks("oil", store)
    retrieval.retrieve_chunks("different query", store)
    assert state["snapshots"] == 2 and state["loads"] == 1
    assert len(hybrid._cache) == 1
    assert store.embeddings.embed_query.call_count == 2


@pytest.mark.parametrize("change", ["addition", "removal", "replacement", "metadata", "reindex"])
def test_committed_corpus_changes_rebuild_cache_even_when_row_count_is_unchanged(backend, change):
    store, _, state = backend
    retrieval.retrieve_chunks("oil", store)
    original = next(iter(hybrid._cache.values()))[1]
    if change == "addition":
        state["rows"].append(document(99))
    elif change == "removal":
        state["rows"].pop()
    else:
        row = state["rows"][0]
        if change == "replacement":
            row.page_content = "Replacement wording preserving indexed identity"
        elif change == "metadata":
            row.metadata["source_pages"] = [8]
        state["epochs"][row.id] = 2  # A changed PostgreSQL tuple version.
    retrieval.retrieve_chunks("oil", store)
    rebuilt = next(iter(hybrid._cache.values()))[1]
    assert state["loads"] == 2 and rebuilt is not original
    if change == "replacement":
        assert rebuilt.docs[0].page_content.startswith("Replacement wording")
    if change == "metadata":
        assert rebuilt.docs[0].metadata["source_pages"] == [8]


def test_cache_keys_use_effective_source_set_edition_and_model(backend):
    store, _, state = backend
    other = document(99, source_id="other", edition="2026", pdf_sha256="b" * 64)
    state["rows"].append(other)
    versions = [{"source_id": "selected", "edition": "", "pdf_sha256": "a" * 64}]
    result = retrieval.retrieve_chunks("oil", store, source_versions=versions)
    assert all(c["source_id"] == "selected" and c["edition"] == "" for c in result)
    filters = store.similarity_search_with_score_by_vector.call_args.kwargs["filter"]
    assert hybrid._filter_parameters(filters)["versions"] == json.dumps(versions, sort_keys=True)
    assert retrieval.retrieve_chunks("oil", store, edition="wrong", source_versions=versions) == []
    assert len(hybrid._cache) == 2
    assert (
        retrieval.retrieve_chunks(
            "oil",
            store,
            edition="2026",
            source_versions=[{"source_id": "other", "edition": "2026", "pdf_sha256": "b" * 64}],
        )[0]["source_id"]
        == "other"
    )
    hybrid._cached_bm25(store, {"embedding_model": "different-model"})
    assert len(hybrid._cache) == 4
    assert all("private-password" not in str(key) for key in hybrid._cache)


def test_unknown_version_cannot_expand_to_the_whole_database(backend):
    store, _, state = backend
    result = retrieval.retrieve_chunks(
        "oil",
        store,
        source_versions=[{"source_id": "selected", "edition": "", "pdf_sha256": "b" * 64}],
    )
    assert result == [] and state["loads"] == 1
    store.embeddings.embed_query.assert_not_called()
    assert retrieval.retrieve_chunks("oil", store, source_versions=[]) == []
    assert state["loads"] == 1


def test_filter_order_reuses_effective_corpus(backend):
    store, _, state = backend
    versions = [
        {"source_id": "selected", "edition": "", "pdf_sha256": "a" * 64},
        {"source_id": "other", "edition": "", "pdf_sha256": "b" * 64},
    ]
    retrieval.retrieve_chunks("q", store, source_versions=versions)
    retrieval.retrieve_chunks("q", store, source_versions=list(reversed(versions)))
    retrieval.retrieve_chunks("q", store, source_versions=versions + [versions[0]])
    assert state["loads"] == 1


def test_cache_is_shared_across_store_handles_only_for_the_same_database_index(backend):
    store, engine, state = backend
    hybrid._cached_bm25(store, {"embedding_model": MODEL})
    second = MagicMock(spec=PGVectorStore)
    hybrid.register_store(second, engine, "index_schema", "trainly_vectors")
    hybrid._cached_bm25(second, {"embedding_model": MODEL})
    assert state["loads"] == 1
    hybrid.register_store(second, engine, "other_schema", "trainly_vectors")
    hybrid._cached_bm25(second, {"embedding_model": MODEL})
    assert state["loads"] == 2
    engine._pool.url = engine._pool.url.set(database="other_database")
    hybrid._cached_bm25(second, {"embedding_model": MODEL})
    assert state["loads"] == 3
    hybrid.register_store(second, engine, "other_schema", "other_table")
    hybrid._cached_bm25(second, {"embedding_model": MODEL})
    assert state["loads"] == 4


def test_cache_has_lru_bound_and_rebuilds_evicted_corpora(backend, monkeypatch):
    store, _, state = backend
    monkeypatch.setattr(hybrid, "BM25_CACHE_MAX_ENTRIES", 2)
    for edition in ["a", "b", "a", "c"]:
        hybrid._cached_bm25(store, {"embedding_model": MODEL, "edition": edition})
    assert len(hybrid._cache) == 2 and state["loads"] == 3
    hybrid._cached_bm25(store, {"embedding_model": MODEL, "edition": "b"})
    assert len(hybrid._cache) == 2 and state["loads"] == 4


def test_empty_cached_corpus_becomes_visible_after_an_addition(backend):
    store, _, state = backend
    state["rows"] = []
    assert retrieval.retrieve_chunks("q", store) == []
    assert retrieval.retrieve_chunks("q", store) == []
    assert state["loads"] == 1
    store.embeddings.embed_query.assert_not_called()
    state["rows"] = [document(0)]
    assert len(retrieval.retrieve_chunks("q", store)) == 1
    assert state["loads"] == 2


def test_empty_corpus_change_during_validation_does_not_return_stale_empty(backend, monkeypatch):
    store, _, state = backend
    state["rows"] = []

    async def added(scope, filters):
        state["rows"] = [document(1)]
        return signature(state, state["rows"])

    monkeypatch.setattr(hybrid, "_current_signature", added)
    with pytest.raises(RuntimeError, match="changed during retrieval"):
        retrieval.retrieve_chunks("q", store)
    assert not hybrid._cache
    store.embeddings.embed_query.assert_not_called()


def test_concurrent_requests_share_one_build_and_do_not_mutate_cached_k(backend):
    store, _, state = backend
    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(
            pool.map(
                lambda k: retrieval.retrieve_chunks("oil", store, top_k=k),
                [1, 12, 35, 3, 12, 2, 40, 4],
            )
        )
    assert [len(a) for a in answers] == [1, 12, 35, 3, 12, 2, 40, 4]
    assert state["loads"] == 1 and len(hybrid._cache) == 1
    assert next(iter(hybrid._cache.values()))[1].k == 30


def test_public_metadata_mutation_does_not_poison_cached_evidence(backend):
    store, _, _ = backend
    first = retrieval.retrieve_chunks("oil", store)
    first[0]["source_pages"].append(999)
    second = retrieval.retrieve_chunks("oil", store)
    assert all(999 not in item["source_pages"] for item in second)
    assert all(
        999 not in d.metadata["source_pages"] for d in next(iter(hybrid._cache.values()))[1].docs
    )


def test_keyword_only_results_keep_actual_cosine_scores_and_use_the_existing_vector(backend):
    store, _, state = backend
    state["rows"] = [document(i) for i in range(3)]
    state["semantic_limit"] = 1
    result = retrieval.retrieve_chunks("oil", store)
    assert len(result) == 3 and state["score_reads"] == 1
    assert next(c for c in result if c["chunk_id"] == "chunk-0")["similarity"] == pytest.approx(0.9)
    assert all(c["similarity"] == 0.42 for c in result if c["chunk_id"] != "chunk-0")
    store.embeddings.embed_query.assert_called_once()


def test_missing_vector_identity_cannot_receive_another_documents_score(backend, monkeypatch):
    store, _, state = backend
    state["rows"] = [document(0)]
    broken = document(0)
    broken.id = None
    monkeypatch.setattr(hybrid, "_fuse", lambda *args: [broken])
    with pytest.raises(ValueError, match="vector record ID"):
        retrieval.retrieve_chunks("q", store)
    store.embeddings.embed_query.assert_called_once()


def test_corpus_change_during_query_fails_closed_without_repeating_embedding(backend):
    store, _, state = backend
    original = store.similarity_search_with_score_by_vector.side_effect

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        state["epochs"]["vector-0"] = 2
        return result

    store.similarity_search_with_score_by_vector.side_effect = mutate
    with pytest.raises(RuntimeError, match="changed during retrieval"):
        retrieval.retrieve_chunks("oil", store)
    assert not hybrid._cache
    store.embeddings.embed_query.assert_called_once()


def test_semantic_mode_bypasses_cache_and_preserves_public_response(backend, monkeypatch):
    store, _, state = backend
    monkeypatch.setenv("TRAINLY_RETRIEVAL_MODE", "semantic")
    d = document(1)
    store.similarity_search_with_relevance_scores.return_value = [(d, 0.77)]
    assert retrieval.retrieve_chunks("q", store, top_k=2) == [
        {**d.metadata, "text": d.page_content, "similarity": 0.77}
    ]
    store.similarity_search_with_relevance_scores.assert_called_once_with(
        "q", k=2, filter={"embedding_model": MODEL}
    )
    assert state["loads"] == 0
    store.embeddings.embed_query.assert_not_called()


def test_provider_failure_is_not_retried_or_hidden(backend):
    store, _, _ = backend
    store.embeddings.embed_query.side_effect = RuntimeError("provider failed")
    with pytest.raises(RuntimeError, match="provider failed"):
        retrieval.retrieve_chunks("q", store)
    store.embeddings.embed_query.assert_called_once()
    store.similarity_search_with_score_by_vector.assert_not_called()


def test_unregistered_store_has_a_clear_error_without_embedding():
    store = MagicMock(spec=PGVectorStore)
    with pytest.raises(ValueError, match="create_vector_store"):
        retrieval.retrieve_chunks("q", store)
    store.embeddings.embed_query.assert_not_called()


def test_invalid_mode_is_not_a_silent_fallback(backend, monkeypatch):
    store, _, _ = backend
    monkeypatch.setenv("TRAINLY_RETRIEVAL_MODE", "unsupported")
    with pytest.raises(ValueError, match="TRAINLY_RETRIEVAL_MODE"):
        retrieval.retrieve_chunks("q", store)
    store.embeddings.embed_query.assert_not_called()


def test_hybrid_response_still_forms_an_exact_source_citation(backend):
    store, _, _ = backend
    result = retrieval.retrieve_chunks("q", store)[0]
    citation = source_citation(result)
    assert citation.chunk_id == result["chunk_id"]
    assert citation.source_pages == [2] and citation.edition == ""


def test_training_tool_consumes_default_hybrid_results_with_source_limits(backend):
    store, _, _ = backend
    version = SourceVersion(source_id="selected", edition="", pdf_sha256="a" * 64)
    results = create_retrieval_tool(store, [version]).invoke({"query": "oil"})
    assert len(results) == 12
    assert all(source_citation(row).source_id == "selected" for row in results)
    store.embeddings.embed_query.assert_called_once()


def test_continuation_in_hybrid_mode_does_not_touch_the_cache_or_embeddings(backend):
    store, _, state = backend
    first, second = document(1), document(2)
    first.metadata.update(chunk_order=1, previous_chunk_id=None, next_chunk_id="chunk-2")
    second.metadata.update(chunk_order=2, previous_chunk_id="chunk-1", next_chunk_id=None)
    rows = {retrieval.chunk_vector_id(d.metadata): d for d in [first, second]}
    store.get_by_ids.side_effect = lambda ids: [rows[key] for key in ids]
    result = retrieval.retrieve_following_chunks(source_citation(first.metadata), store)
    assert [r["chunk_id"] for r in result] == ["chunk-2"]
    assert state["loads"] == 0
    store.embeddings.embed_query.assert_not_called()


def sql_scope():
    connection = AsyncMock()

    @asynccontextmanager
    async def context():
        yield connection

    connection.execution_options.return_value = connection
    connection.begin = MagicMock(side_effect=context)
    engine = MagicMock(spec=PGEngine)
    engine._pool = MagicMock()
    engine._pool.connect.side_effect = context
    engine._pool.dialect = postgresql.dialect()
    return hybrid.StoreScope(engine, 'quoted"schema', "index"), connection


def test_snapshot_signature_and_corpus_load_share_a_read_only_snapshot():
    scope, connection = sql_scope()
    sig, rows = MagicMock(), MagicMock()
    sig.mappings.return_value.one.return_value = {"size": 1, "version": "revision"}
    d = document(1)
    rows.mappings.return_value = [{"id": d.id, "content": d.page_content, "metadata": d.metadata}]
    connection.execute.side_effect = [sig, rows]
    filters = {"embedding_model": MODEL, "edition": "2026' OR '1'='1"}
    result, docs = asyncio.run(hybrid._snapshot(scope, hybrid._filter_parameters(filters), None))
    assert result == (1, "revision") and docs[0] == d
    connection.execution_options.assert_awaited_once_with(
        isolation_level="REPEATABLE READ", postgresql_readonly=True
    )
    query = str(connection.execute.await_args_list[0].args[0])
    assert "v.xmin" in query and "v.ctid" in query and "v.tableoid" in query
    assert "v.content" not in query and "v.embedding" not in query
    assert "CAST(v.langchain_metadata AS jsonb)" in query
    assert '"quoted""schema"."index"' in query
    assert "2026' OR" not in query  # User strings remain bound parameters.


def test_snapshot_hit_reads_only_the_signature_not_chunk_text():
    scope, connection = sql_scope()
    sig = MagicMock()
    sig.mappings.return_value.one.return_value = {"size": 1, "version": "revision"}
    connection.execute.return_value = sig
    signature, docs = asyncio.run(
        hybrid._snapshot(
            scope, hybrid._filter_parameters({"embedding_model": MODEL}), (1, "revision")
        )
    )
    assert signature == (1, "revision") and docs is None
    assert connection.execute.await_count == 1


def test_extra_cosine_scoring_keeps_the_same_filters_and_vector():
    scope, connection = sql_scope()
    result = MagicMock()
    result.mappings.return_value = [{"id": "vector-1", "similarity": 0.73}]
    connection.execute.return_value = result
    filters = {
        "$and": [
            {"embedding_model": MODEL, "edition": ""},
            {"$or": [{"source_id": "selected", "edition": "", "pdf_sha256": "a" * 64}]},
        ]
    }
    scores = asyncio.run(hybrid._missing_scores(scope, filters, ["vector-1"], [0.1, 0.2]))
    assert scores == {"vector-1": 0.73}
    args = connection.execute.await_args.args
    assert "<=>" in str(args[0]) and "CAST(:embedding AS vector)" in str(args[0])
    assert args[1]["embedding"] == json.dumps([0.1, 0.2])
    assert {k: args[1][k] for k in ["base", "versions"]} == hybrid._filter_parameters(filters)
