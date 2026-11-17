"""Opt-in PostgreSQL verification using existing FDA records and vectors."""

import json
import os
from pathlib import Path

import pytest

from trainly.database import connect_database, initialize_database, load_document_chunks


@pytest.mark.integration
@pytest.mark.database
def test_existing_fda_chunks_roundtrip_and_duplicate_insertion() -> None:
    record_path = os.getenv("TRAINLY_DATABASE_RECORD")
    embeddings_path = os.getenv("TRAINLY_DATABASE_EMBEDDINGS")
    if not record_path or not embeddings_path:
        pytest.skip("Set TRAINLY_DATABASE_RECORD and TRAINLY_DATABASE_EMBEDDINGS")
    document = json.loads(Path(record_path).read_text())
    data = json.loads(Path(embeddings_path).read_text())
    chunks = data["chunks"][:10]
    assert len(chunks) == len({chunk["chunk_id"] for chunk in chunks}) == 10

    with connect_database() as connection:
        initialize_database(connection)
        load_document_chunks(connection, document, Path(embeddings_path))
        assert load_document_chunks(connection, document, Path(embeddings_path)) == 0
        saved_document = connection.execute(
            """SELECT document_id, source_id, edition, url, sha256, title, local_path
               FROM documents WHERE source_id = %s AND sha256 = %s""",
            (document["source_id"], document["sha256"]),
        ).fetchone()
        assert saved_document is not None
        assert saved_document[1:] == tuple(
            document[key]
            for key in ("source_id", "edition", "url", "sha256", "title", "local_path")
        )
        rows = connection.execute(
            """SELECT chunk_id, text, section_headings, source_pages, missing_page_references,
                      batch_file, text_sha256, token_count, embedding_model,
                      vector_dims(embedding), embedding::text
               FROM chunks WHERE document_id = %s""",
            (saved_document[0],),
        ).fetchall()
        assert len(rows) == 10
        saved = {row[0]: row[1:] for row in rows}
        for chunk in chunks:
            row = saved[chunk["chunk_id"]]
            assert row[:8] == tuple(
                chunk[key]
                for key in (
                    "text",
                    "section_headings",
                    "source_pages",
                    "missing_page_references",
                    "batch_file",
                    "text_sha256",
                    "token_count",
                )
            ) + (data["model"],)
            assert row[8] == 1536
            assert json.loads(row[9]) == pytest.approx(chunk["embedding"], rel=1e-6, abs=1e-8)
