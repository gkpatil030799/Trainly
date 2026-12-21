"""Import existing FDA vectors into a new isolated LangChain-managed table."""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from langchain_core.embeddings import Embeddings
from psycopg import sql

from trainly.database import connect_database
from trainly.embeddings import DIMENSIONS
from trainly.retrieval import (
    TABLE_NAME,
    create_engine,
    create_vector_store,
    import_embeddings,
    initialize_vector_table,
    retrieve_chunks,
)

pytestmark = [pytest.mark.integration, pytest.mark.database]


@pytest.fixture(autouse=True)
def semantic_mode(monkeypatch):
    """The cosine ordering assertions exercise the semantic-only configuration."""
    monkeypatch.setenv("TRAINLY_RETRIEVAL_MODE", "semantic")


@pytest.fixture(scope="module")
def migrated_store():
    if os.getenv("TRAINLY_RUN_LANGCHAIN_DATABASE") != "1":
        pytest.skip("Set TRAINLY_RUN_LANGCHAIN_DATABASE=1 and database credentials")
    with connect_database() as connection:
        connection.execute("SET TRANSACTION READ ONLY")
        documents = [
            row[0]
            for row in connection.execute(
                "SELECT to_jsonb(d) FROM public.documents d ORDER BY document_id"
            ).fetchall()
        ]
        chunks = [
            row[0]
            for row in connection.execute(
                "SELECT to_jsonb(c) FROM public.chunks c ORDER BY document_id, chunk_id"
            ).fetchall()
        ]
    assert len(documents) == 1 and len(chunks) == 10
    document_by_id = {document["document_id"]: document for document in documents}
    records = []
    for chunk in chunks:
        record = {**document_by_id[chunk["document_id"]], **chunk}
        record["pdf_sha256"] = record.pop("sha256")
        record["embedding"] = json.loads(record["embedding"])
        records.append(record)

    schema = "trainly_langchain_test_" + uuid4().hex
    with connect_database() as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    engine = create_engine()
    embedding_service = MagicMock(spec=Embeddings)
    embedding_service.embed_query.return_value = records[0]["embedding"]
    embedding_service.aembed_query.return_value = records[0]["embedding"]
    embedding_service.embed_documents.side_effect = AssertionError("Do not re-embed documents")
    embedding_service.aembed_documents.side_effect = AssertionError("Do not re-embed documents")
    try:
        initialize_vector_table(engine, schema)
        store = create_vector_store(engine, schema, embedding_service)
        ids = import_embeddings(store, records)
        assert len(ids) == len(set(ids)) == 10
        yield store, records, ids, schema
    finally:
        asyncio.run(engine.close())
        embedding_service.embed_documents.assert_not_called()
        embedding_service.aembed_documents.assert_not_called()
        with connect_database() as connection:
            connection.execute("SET TRANSACTION READ ONLY")
            assert documents == [
                row[0]
                for row in connection.execute(
                    "SELECT to_jsonb(d) FROM public.documents d ORDER BY document_id"
                ).fetchall()
            ]
            assert chunks == [
                row[0]
                for row in connection.execute(
                    "SELECT to_jsonb(c) FROM public.chunks c ORDER BY document_id, chunk_id"
                ).fetchall()
            ]
        print(f"Original tables unchanged. Isolated vector table retained: {schema}.{TABLE_NAME}")
        output = Path(".cache/trainly/langchain-validation.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "schema": schema,
                    "table": TABLE_NAME,
                    "vectors_imported": 10,
                    "dimensions": DIMENSIONS,
                    "original_documents": 1,
                    "original_chunks": 10,
                    "original_tables_unchanged": True,
                    "document_embedding_api_calls": 0,
                    "query_embeddings_mocked": True,
                },
                indent=2,
            )
        )


def test_retrieval_uses_existing_vectors_and_preserves_citations(migrated_store):
    store, records, _, _ = migrated_store
    results = retrieve_chunks("Technical integration query", store, top_k=20, edition="2026")
    assert len(results) == 10
    assert results[0]["similarity"] == pytest.approx(1.0, abs=1e-6)
    assert [result["similarity"] for result in results] == sorted(
        [result["similarity"] for result in results], reverse=True
    )
    originals = {record["chunk_id"]: record for record in records}
    for result in results:
        original = originals[result["chunk_id"]]
        for key, value in original.items():
            if key != "embedding":
                assert result[key] == value
        for key in ("chunk_order", "previous_chunk_id", "next_chunk_id", "context_uncertain"):
            assert result[key] is None
    assert len(retrieve_chunks("Technical query", store, top_k=3)) == 3


def test_edition_and_version_filters(migrated_store):
    store, records, _, _ = migrated_store
    assert retrieve_chunks("Technical query", store, edition="2022") == []
    assert retrieve_chunks("Technical query", store, edition="2026' OR '1'='1") == []
    assert (
        len(
            store.similarity_search(
                "Technical query", k=20, filter={"pdf_sha256": records[0]["pdf_sha256"]}
            )
        )
        == 10
    )
    assert (
        store.similarity_search("Technical query", filter={"pdf_sha256": "missing-version"}) == []
    )


def test_idempotent_import_and_exact_vector_preservation(migrated_store):
    store, records, ids, schema = migrated_store
    assert import_embeddings(store, records) == ids
    assert len(store.get_by_ids(ids)) == 10
    with connect_database() as connection:
        rows = connection.execute(
            sql.SQL("SELECT langchain_metadata, embedding::text FROM {}.{}").format(
                sql.Identifier(schema), sql.Identifier(TABLE_NAME)
            )
        ).fetchall()
    assert len(rows) == 10
    originals = {record["chunk_id"]: record for record in records}
    for metadata, vector in rows:
        assert json.loads(vector) == pytest.approx(
            originals[metadata["chunk_id"]]["embedding"], abs=1e-8
        )
        assert len(json.loads(vector)) == DIMENSIONS
