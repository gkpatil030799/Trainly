"""Check use of public LangChain APIs without network or database calls."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_postgres.v2.indexes import DistanceStrategy

from trainly import training_tools
from trainly.embeddings import DIMENSIONS, MODEL
from trainly.retrieval import (
    TABLE_NAME,
    chunk_vector_id,
    create_engine,
    create_vector_store,
    import_embeddings,
    initialize_vector_table,
    retrieve_chunks,
    retrieve_cited_chunks,
    retrieve_following_chunks,
)
from trainly.training_design import SourceVersion
from trainly.training_validation import source_citation


@pytest.fixture(autouse=True)
def semantic_mode(monkeypatch):
    """These existing contract checks cover the retained semantic-only path."""
    monkeypatch.setenv("TRAINLY_RETRIEVAL_MODE", "semantic")


@pytest.fixture
def records():
    return [
        {
            "document_id": 1,
            "source_id": "technical",
            "pdf_sha256": "a" * 64,
            "chunk_id": "shared-id",
            "edition": "test",
            "url": "https://example.com/technical.pdf",
            "text": "Technical fixture text.",
            "embedding": [0.25] * DIMENSIONS,
            "embedding_model": MODEL,
            "source_pages": [1],
            "section_headings": ["Technical"],
            "chunk_order": None,
            "previous_chunk_id": None,
            "next_chunk_id": None,
            "context_uncertain": None,
        }
    ]


def test_engine_uses_environment_credentials(monkeypatch):
    for key, value in {
        "POSTGRES_USER": "test-user",
        "POSTGRES_PASSWORD": "test-only-password",
        "POSTGRES_HOST": "localhost",
        "POSTGRES_PORT": "5433",
        "POSTGRES_DB": "test-db",
    }.items():
        monkeypatch.setenv(key, value)
    with patch("trainly.retrieval.PGEngine.from_connection_string") as create:
        assert create_engine() is create.return_value
    url = create.call_args.kwargs["url"]
    assert url.drivername == "postgresql+psycopg"
    assert (url.username, url.password, url.host, url.port, url.database) == (
        "test-user",
        "test-only-password",
        "localhost",
        5433,
        "test-db",
    )


def test_setup_uses_official_engine_and_store_apis():
    engine, embedding_service = MagicMock(), MagicMock()
    initialize_vector_table(engine, "isolated_test")
    engine.init_vectorstore_table.assert_called_once_with(
        table_name=TABLE_NAME, vector_size=DIMENSIONS, schema_name="isolated_test"
    )
    with patch("trainly.retrieval.PGVectorStore.create_sync") as create:
        assert (
            create_vector_store(engine, "isolated_test", embedding_service) is create.return_value
        )
        create.assert_called_once_with(
            engine=engine,
            table_name=TABLE_NAME,
            schema_name="isolated_test",
            embedding_service=embedding_service,
            distance_strategy=DistanceStrategy.COSINE_DISTANCE,
        )


def test_default_query_embedding_model_matches_stored_vectors():
    with (
        patch("trainly.retrieval.OpenAIEmbeddings") as embedding,
        patch("trainly.retrieval.PGVectorStore.create_sync"),
    ):
        create_vector_store(MagicMock(), "isolated_test")
        embedding.assert_called_once_with(model=MODEL, dimensions=DIMENSIONS)


def test_exact_lookup_uses_imported_ids_preserves_order_and_never_searches(records):
    records.append({**records[0], "pdf_sha256": "b" * 64, "edition": "next"})
    store = MagicMock()
    import_embeddings(store, records)
    imported_ids = store.add_embeddings.call_args.kwargs["ids"]
    store.get_by_ids.return_value = [
        Document(page_content=record["text"], metadata=record) for record in reversed(records)
    ]
    citations = [source_citation(record) for record in records]

    result = retrieve_cited_chunks(citations, store)

    assert result == records
    store.get_by_ids.assert_called_once_with(imported_ids)
    store.similarity_search_with_relevance_scores.assert_not_called()
    assert len(set(imported_ids)) == 2


@pytest.mark.parametrize(
    "problem", ["missing", "edition", "source_id", "pdf_sha256", "chunk_id", "duplicate", "empty"]
)
def test_exact_lookup_rejects_missing_or_mismatched_source_evidence(records, problem):
    original = records[0]
    changed = dict(original)
    if problem in {"edition", "source_id", "pdf_sha256", "chunk_id"}:
        changed[problem] = "b" * 64 if problem == "pdf_sha256" else "another"
    document = Document(
        page_content="" if problem == "empty" else original["text"], metadata=changed
    )
    store = MagicMock()
    store.get_by_ids.return_value = (
        []
        if problem == "missing"
        else [document, document]
        if problem == "duplicate"
        else [document]
    )
    with pytest.raises(ValueError):
        retrieve_cited_chunks([source_citation(original)], store)
    store.similarity_search_with_relevance_scores.assert_not_called()


def test_exact_lookup_deduplicates_citations_and_empty_list_needs_no_query(records):
    citation = source_citation(records[0])
    store = MagicMock()
    assert retrieve_cited_chunks([], store) == []
    store.get_by_ids.assert_not_called()
    store.get_by_ids.return_value = [Document(page_content=records[0]["text"], metadata=records[0])]
    assert len(retrieve_cited_chunks([citation, citation], store)) == 1
    store.get_by_ids.assert_called_once_with([chunk_vector_id(records[0])])


def test_vector_identity_stays_compatible_with_existing_imported_records(records):
    assert chunk_vector_id(records[0]) == "41639ec7-29bb-577f-9fd4-cfd3c5b1129c"


@pytest.fixture
def linked_records(records):
    base = {k: v for k, v in records[0].items() if k != "embedding"}
    ids = [
        "section-intro",
        "checkpoint-z",
        "sparse-model",
        "checkpoint-a",
        "sparse-rehearsal",
        "handoff",
    ]
    return [
        {
            **base,
            "chunk_id": key,
            "text": f"Indexed evidence {key}.",
            "chunk_order": i + 1,
            "previous_chunk_id": ids[i - 1] if i else None,
            "next_chunk_id": ids[i + 1] if i + 1 < len(ids) else None,
        }
        for i, key in enumerate(ids)
    ]


def linked_store(rows):
    indexed = {
        chunk_vector_id(row): Document(page_content=row["text"], metadata=row) for row in rows
    }
    store = MagicMock()
    store.get_by_ids.side_effect = lambda ids: [indexed[key] for key in ids if key in indexed]
    return store


def test_source_continuation_reads_actual_link_order_without_similarity_search(linked_records):
    store = linked_store(linked_records)
    result = retrieve_following_chunks(source_citation(linked_records[0]), store, top_k=5)
    assert result == linked_records[1:]
    store.similarity_search_with_relevance_scores.assert_not_called()
    assert all(r["source_pages"] == [1] and r["pdf_sha256"] == "a" * 64 for r in result)


def test_source_continuation_respects_cutoff_and_source_end(linked_records):
    store = linked_store(linked_records)
    assert (
        retrieve_following_chunks(source_citation(linked_records[0]), store, top_k=1)
        == linked_records[1:2]
    )
    assert store.get_by_ids.call_count == 2
    assert retrieve_following_chunks(source_citation(linked_records[-1]), store) == []


def test_continuation_recovers_sparse_ordered_items_omitted_by_top_k(monkeypatch, linked_records):
    ranked = [linked_records[i] for i in [0, 3, 5]]
    retrieve = MagicMock(return_value=ranked)
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    version = SourceVersion.model_validate(
        {k: linked_records[0][k] for k in SourceVersion.model_fields}
    )
    store = linked_store(linked_records)
    tool = training_tools.create_retrieval_tool(store, [version])
    first = tool.invoke({"query": "Complete ordered milestones"})
    following = tool.invoke({"continue_from": source_citation(first[0]).model_dump(), "top_k": 5})
    missing = {linked_records[i]["chunk_id"] for i in [2, 4]}
    assert not missing & {r["chunk_id"] for r in first}
    assert missing <= {r["chunk_id"] for r in following}
    assert following == linked_records[1:]
    retrieve.assert_called_once_with(
        "Complete ordered milestones", store, top_k=12, source_versions=[version.model_dump()]
    )
    store.similarity_search_with_relevance_scores.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, True])
def test_source_continuation_rejects_invalid_cutoffs_before_reading(records, top_k):
    store = MagicMock()
    with pytest.raises(ValueError, match="Top-K"):
        retrieve_following_chunks(source_citation(records[0]), store, top_k=top_k)
    store.get_by_ids.assert_not_called()


@pytest.mark.parametrize(
    "problem",
    ["missing_links", "missing_order", "cycle", "backlink", "order", "missing", "wrong_version"],
)
def test_source_continuation_fails_closed_on_broken_links_or_version_mismatch(
    linked_records, problem
):
    if problem == "missing_links":
        del linked_records[0]["next_chunk_id"]
    if problem == "missing_order":
        linked_records[0]["chunk_order"] = None
        linked_records[0]["next_chunk_id"] = None
    if problem == "cycle":
        linked_records[1]["next_chunk_id"] = linked_records[0]["chunk_id"]
    if problem == "backlink":
        linked_records[1]["previous_chunk_id"] = "other"
    if problem == "order":
        linked_records[1]["chunk_order"] = 99
    if problem == "missing":
        linked_records.pop(1)
    store = linked_store(linked_records)
    if problem == "wrong_version":
        original = store.get_by_ids.side_effect

        def wrong_version(ids):
            result = original(ids)
            if result and result[0].metadata["chunk_order"] == 2:
                result[0].metadata = {**result[0].metadata, "pdf_sha256": "b" * 64}
            return result

        store.get_by_ids.side_effect = wrong_version
    with pytest.raises(ValueError):
        retrieve_following_chunks(source_citation(linked_records[0]), store, top_k=5)
    store.similarity_search_with_relevance_scores.assert_not_called()


def test_import_reuses_vectors_and_preserves_metadata_and_version_identity(records):
    store = MagicMock()
    records.append({**records[0], "document_id": 2, "pdf_sha256": "b" * 64})
    import_embeddings(store, records)
    arguments = store.add_embeddings.call_args.kwargs
    assert arguments["texts"] == [record["text"] for record in records]
    assert arguments["embeddings"] == [record["embedding"] for record in records]
    assert arguments["metadatas"] == [
        {key: value for key, value in record.items() if key not in ("text", "embedding")}
        for record in records
    ]
    ids = arguments["ids"]
    assert len(set(ids)) == 2
    import_embeddings(store, records)
    assert store.add_embeddings.call_args.kwargs["ids"] == ids
    store.add_documents.assert_not_called()
    store.add_texts.assert_not_called()


def test_non_null_relationship_metadata_passes_through(records):
    records[0].update(
        {
            "chunk_order": 2,
            "previous_chunk_id": "technical-1",
            "next_chunk_id": "technical-3",
            "context_uncertain": False,
        }
    )
    store = MagicMock()
    import_embeddings(store, records)
    metadata = store.add_embeddings.call_args.kwargs["metadatas"][0]
    for field in ("chunk_order", "previous_chunk_id", "next_chunk_id", "context_uncertain"):
        assert metadata[field] == records[0][field]


@pytest.mark.parametrize("problem", ["model", "dimensions"])
def test_invalid_stored_embedding_is_not_imported(records, problem):
    if problem == "model":
        records[0]["embedding_model"] = "different-model"
    else:
        records[0]["embedding"] = [0.0]
    store = MagicMock()
    with pytest.raises(ValueError):
        import_embeddings(store, records)
    store.add_embeddings.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, True, False, 1.5, "3", None])
def test_invalid_top_k_does_not_search(top_k):
    store = MagicMock()
    with pytest.raises(ValueError, match="positive integer"):
        retrieve_chunks("Technical question?", store, top_k=top_k)
    store.similarity_search_with_relevance_scores.assert_not_called()


@pytest.mark.parametrize("question", ["", " ", "\n\t"])
def test_blank_question_does_not_search(question):
    store = MagicMock()
    with pytest.raises(ValueError, match="empty"):
        retrieve_chunks(question, store)
    store.similarity_search_with_relevance_scores.assert_not_called()


@pytest.mark.parametrize("edition", [None, "test", ""])
def test_search_uses_langchain_filters_and_retains_source_metadata(records, edition):
    store = MagicMock()
    metadata = {key: value for key, value in records[0].items() if key not in ("text", "embedding")}
    document = Document(page_content=records[0]["text"], metadata=metadata)
    store.similarity_search_with_relevance_scores.return_value = [(document, 0.9)]
    assert retrieve_chunks("Technical question?", store, top_k=3, edition=edition) == [
        {**metadata, "text": records[0]["text"], "similarity": 0.9}
    ]
    filters = {"embedding_model": MODEL}
    if edition is not None:
        filters["edition"] = edition
    store.similarity_search_with_relevance_scores.assert_called_once_with(
        "Technical question?", k=3, filter=filters
    )


def test_empty_results_and_provider_errors_are_not_hidden():
    store = MagicMock()
    store.similarity_search_with_relevance_scores.return_value = []
    assert retrieve_chunks("Technical question?", store) == []
    store.similarity_search_with_relevance_scores.side_effect = RuntimeError("Provider failed")
    with pytest.raises(RuntimeError, match="Provider failed"):
        retrieve_chunks("Technical question?", store)


def test_exact_source_versions_are_filtered_before_top_k():
    store = MagicMock()
    store.similarity_search_with_relevance_scores.return_value = []
    versions = [
        {"source_id": "technical-a", "edition": "revision-a", "pdf_sha256": "a" * 64},
        {"source_id": "technical-b", "edition": "revision-b", "pdf_sha256": "b" * 64},
    ]
    assert (
        retrieve_chunks(
            "Technical question?", store, top_k=2, edition="revision-a", source_versions=versions
        )
        == []
    )
    store.similarity_search_with_relevance_scores.assert_called_once_with(
        "Technical question?",
        k=2,
        filter={"$and": [{"embedding_model": MODEL, "edition": "revision-a"}, {"$or": versions}]},
    )


def test_empty_explicit_selection_never_searches_all_documents():
    store = MagicMock()
    assert retrieve_chunks("Technical question?", store, source_versions=[]) == []
    store.similarity_search_with_relevance_scores.assert_not_called()


def test_empty_edition_survives_source_filter_and_exact_citation_lookup(records):
    record = {**records[0], "edition": ""}
    citation = source_citation(record)
    version = {field: record[field] for field in ("source_id", "edition", "pdf_sha256")}
    store = MagicMock()
    document = Document(page_content=record["text"], metadata=record)
    store.similarity_search_with_relevance_scores.return_value = [(document, 0.9)]
    store.get_by_ids.return_value = [document]
    before = dict(record)

    results = retrieve_chunks("Technical question?", store, source_versions=[version])
    assert source_citation(results[0]) == citation
    store.similarity_search_with_relevance_scores.assert_called_once_with(
        "Technical question?",
        k=12,
        filter={"$and": [{"embedding_model": MODEL}, {"$or": [version]}]},
    )
    assert retrieve_cited_chunks([citation], store) == [record]
    store.get_by_ids.assert_called_once_with([chunk_vector_id(record)])
    assert citation.edition == ""
    assert record == before


def test_unknown_edition_does_not_match_a_replacement_label(records):
    record = {**records[0], "edition": ""}
    store = MagicMock()
    store.get_by_ids.return_value = [
        Document(page_content=record["text"], metadata={**record, "edition": "Unspecified"})
    ]
    with pytest.raises(ValueError, match="requested citation identities"):
        retrieve_cited_chunks([source_citation(record)], store)


def test_default_semantic_limit_is_12_and_preserves_backend_ranking():
    store = MagicMock()
    ranked = [
        (Document(page_content=f"Evidence {i}", metadata={"chunk_id": f"chunk-{i}"}), 0.9 - i / 100)
        for i in range(15)
    ]
    store.similarity_search_with_relevance_scores.side_effect = lambda question, *, k, filter: (
        ranked[:k]
    )
    results = retrieve_chunks("Technical question?", store)
    assert len(results) == 12
    assert results == [
        {**doc.metadata, "text": doc.page_content, "similarity": score}
        for doc, score in ranked[:12]
    ]
    store.similarity_search_with_relevance_scores.assert_called_once_with(
        "Technical question?", k=12, filter={"embedding_model": MODEL}
    )


def test_default_continuation_stops_after_five_following_chunks(linked_records):
    rows = [
        {
            **linked_records[0],
            "chunk_id": f"point-{i}",
            "chunk_order": i + 1,
            "previous_chunk_id": f"point-{i - 1}" if i else None,
            "next_chunk_id": f"point-{i + 1}" if i < 7 else None,
        }
        for i in range(8)
    ]
    store = linked_store(rows)
    assert retrieve_following_chunks(source_citation(rows[0]), store) == rows[1:6]
    assert store.get_by_ids.call_count == 6
    store.similarity_search_with_relevance_scores.assert_not_called()
