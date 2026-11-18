"""Reuse real FDA caches in an isolated table; never re-embed or reparse PDFs."""

import hashlib
import json
import os
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from langchain_core.embeddings import Embeddings
from openai import OpenAI
from psycopg import sql

from trainly import pipeline
from trainly.config import FDA_DOCUMENTS
from trainly.database import connect_database
from trainly.retrieval import TABLE_NAME, create_vector_store

pytestmark = [pytest.mark.integration, pytest.mark.database]


def existing_data_fingerprint() -> str:
    digest = hashlib.sha256()
    with connect_database() as connection:
        connection.execute("SET TRANSACTION READ ONLY")
        for schema, table, order in (
            ("public", "documents", "document_id"),
            ("public", "chunks", "chunk_id"),
            ("trainly_fda_2026_full", TABLE_NAME, "langchain_id"),
        ):
            with connection.cursor(name="pipeline_snapshot") as cursor:
                cursor.execute(
                    sql.SQL("SELECT row_to_json(t)::text FROM {}.{} t ORDER BY {}").format(
                        sql.Identifier(schema), sql.Identifier(table), sql.Identifier(order)
                    )
                )
                for (row,) in cursor:
                    digest.update(row.encode())
    return digest.hexdigest()


def test_full_cached_fda_pipeline_twice_keeps_existing_index_unchanged(monkeypatch, tmp_path):
    if os.getenv("TRAINLY_RUN_PIPELINE_DATABASE") != "1":
        pytest.skip("Set TRAINLY_RUN_PIPELINE_DATABASE=1 to use existing FDA caches and PostgreSQL")
    run = Path(".cache/trainly/full-fda-2026")
    record = json.loads((run / "record.json").read_text())
    source = FDA_DOCUMENTS[record["source_id"]]
    content = Path(record["local_path"]).read_bytes()
    assert hashlib.sha256(content).hexdigest() == record["sha256"]
    monkeypatch.setattr(pipeline, "ingest_document", lambda source_id: (source, content))
    converter = MagicMock(side_effect=AssertionError("Existing batches must not be parsed again"))
    monkeypatch.setattr("trainly.parsing.create_converter", converter)
    client = MagicMock(spec=OpenAI)
    client.embeddings.create.side_effect = AssertionError(
        "Existing vectors must not be regenerated"
    )
    sdk = MagicMock()
    sdk.return_value.__enter__.return_value = client
    monkeypatch.setattr(pipeline, "OpenAI", sdk)
    service = MagicMock(spec=Embeddings)
    service.embed_documents.side_effect = AssertionError("Import existing vectors only")
    service.aembed_documents.side_effect = AssertionError("Import existing vectors only")
    monkeypatch.setattr(
        pipeline, "create_vector_store", partial(create_vector_store, embedding_service=service)
    )
    schema = "trainly_pipeline_test_" + uuid4().hex
    before = existing_data_fingerprint()
    with connect_database() as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        arguments = {
            "schema_name": schema,
            "document_directory": tmp_path / "documents",
            "parsed_directory": Path(".cache/trainly/parsed-three-batches-l5t9_2vj"),
            "embedding_directory": run / "embedding-cache",
        }
        for _ in range(2):
            result = pipeline.run_pipeline(source.source_id, **arguments)[0]
            assert result["chunks_upserted"] == 2000
            assert result["parsed_batches"] == 30
            assert result["cache_hits"] == 2000
            assert result["api_calls"] == result["embedded_texts"] == 0
            with connect_database() as connection:
                rows = connection.execute(
                    sql.SQL(
                        "SELECT langchain_metadata,vector_dims(embedding) FROM {}.{} "
                        "ORDER BY (langchain_metadata->>'chunk_order')::integer"
                    ).format(sql.Identifier(schema), sql.Identifier(TABLE_NAME))
                ).fetchall()
            assert len(rows) == 2000
            for index, (metadata, dimensions) in enumerate(rows):
                assert dimensions == 1536
                assert metadata["source_id"] == source.source_id
                assert metadata["edition"] == source.edition
                assert metadata["title"] == source.title and metadata["url"] == source.url
                assert metadata["pdf_sha256"] == record["sha256"]
                assert metadata["source_pages"] and metadata["source_item_refs"]
                assert metadata["chunk_order"] == index + 1
                assert metadata["previous_chunk_id"] == (
                    rows[index - 1][0]["chunk_id"] if index else None
                )
                assert metadata["next_chunk_id"] == (
                    rows[index + 1][0]["chunk_id"] if index < 1999 else None
                )
        converter.assert_not_called()
        client.embeddings.create.assert_not_called()
        service.embed_documents.assert_not_called()
        service.aembed_documents.assert_not_called()
        print(
            "Two runs: 2,000 chunks, 30 reused batches, zero embedding calls, unchanged FDA index"
        )
    finally:
        with connect_database() as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
        assert existing_data_fingerprint() == before
