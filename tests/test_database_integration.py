"""Use fresh transactional tables; never migrate the existing database."""

import copy
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import psycopg
import pytest
from docling_core.types.doc.base import BoundingBox, Size
from docling_core.types.doc.document import DoclingDocument, ProvenanceItem
from docling_core.types.doc.labels import DocItemLabel
from openai import OpenAI
from psycopg import sql

from trainly.chunking import chunk_document, create_chunker
from trainly.database import (
    connect_database,
    initialize_database,
    load_document_chunks,
    save_chunk,
    save_document,
)
from trainly.embeddings import MODEL, embed_chunks, save_embeddings

pytestmark = [pytest.mark.integration, pytest.mark.database]


@pytest.fixture
def database():
    if os.getenv("TRAINLY_RUN_DATABASE_RELATIONSHIPS") != "1":
        pytest.skip("Set TRAINLY_RUN_DATABASE_RELATIONSHIPS=1 and database credentials")
    with connect_database() as connection:
        with connection.transaction(force_rollback=True):
            schema = sql.Identifier("trainly_test_" + uuid4().hex)
            connection.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
            connection.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(schema))
            initialize_database(connection)
            yield connection
            connection.execute("SET CONSTRAINTS ALL IMMEDIATE")


@pytest.fixture
def embedded_chain(tmp_path: Path):
    document = {
        "source_id": "technical-fixture",
        "title": "Technical pipeline fixture",
        "edition": "test",
        "url": "https://example.com/technical.pdf",
        "sha256": "a" * 64,
        "local_path": "technical.pdf",
        "registered_at": "2026-01-01T00:00:00Z",
    }
    directory = tmp_path / document["sha256"]
    directory.mkdir()
    paths = []
    for start in (1, 26):
        parsed = DoclingDocument(name="Technical fixture, not an FDA publication")
        for page in range(start, start + 25):
            parsed.add_page(page_no=page, size=Size(width=100, height=100))
        prov = ProvenanceItem(
            page_no=start, bbox=BoundingBox(l=0, t=90, r=90, b=0), charspan=(0, 20)
        )
        if start == 1:
            parsed.add_heading("Technical heading", level=1, prov=prov)
        parsed.add_text(label=DocItemLabel.TEXT, text=f"Technical body on page {start}.", prov=prov)
        path = directory / f"pages-{start:04d}-{start + 24:04d}.json"
        parsed.save_as_json(path)
        paths.append(path)
    chunks = list(chunk_document(document, paths, create_chunker()))
    cache = tmp_path / "embeddings-cache"
    for chunk in chunks:
        digest = hashlib.sha256(chunk["text"].encode()).hexdigest()
        save_embeddings([0.25] * 1536, cache / MODEL / f"{digest}.json")
    client = MagicMock(spec=OpenAI)
    client.embeddings.create.side_effect = AssertionError("The pipeline must reuse cached vectors")
    data = embed_chunks(chunks, client, cache)
    assert data["cache_hits"] == 2 and data["api_calls"] == 0
    for original, embedded in zip(chunks, data["chunks"], strict=True):
        for field in ("chunk_order", "previous_chunk_id", "next_chunk_id", "context_uncertain"):
            assert original[field] == embedded[field]
    path = tmp_path / "embedded-chain.json"
    save_embeddings(data, path)
    return document, data, path


def test_pipeline_preserves_relationships_across_batches(database, embedded_chain):
    document, data, path = embedded_chain
    assert load_document_chunks(database, document, path) == 2
    rows = database.execute(
        """SELECT chunk_id, chunk_order, previous_chunk_id, next_chunk_id, context_uncertain,
                  source_pages, vector_dims(embedding) FROM chunks ORDER BY chunk_order"""
    ).fetchall()
    first, second = data["chunks"]
    assert rows == [
        (first["chunk_id"], 1, None, second["chunk_id"], True, [1], 1536),
        (second["chunk_id"], 2, first["chunk_id"], None, True, [26], 1536),
    ]
    assert load_document_chunks(database, document, path) == 2
    assert database.execute("SELECT count(*) FROM documents").fetchone()[0] == 1
    assert database.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2


def test_upsert_changes_only_relationships_and_preserves_documents(
    database, embedded_chain, tmp_path
):
    document, data, path = embedded_chain
    load_document_chunks(database, document, path)
    immutable_query = """SELECT chunk_id, text, section_headings, source_pages,
        missing_page_references, batch_file, text_sha256, token_count, embedding_model,
        embedding::text FROM chunks ORDER BY chunk_id"""
    before_chunks = database.execute(immutable_query).fetchall()
    before_documents = database.execute("SELECT row_to_json(d)::text FROM documents d").fetchall()
    database.execute("""UPDATE chunks SET chunk_order = 3 - chunk_order,
        previous_chunk_id = NULL, next_chunk_id = NULL, context_uncertain = FALSE""")
    incoming = copy.deepcopy(data)
    incoming["chunks"][0]["embedding"] = [0.5] * 1536
    replacement = tmp_path / "incoming.json"
    save_embeddings(incoming, replacement)
    assert load_document_chunks(database, document, replacement) == 2
    assert database.execute(immutable_query).fetchall() == before_chunks
    assert (
        database.execute("SELECT row_to_json(d)::text FROM documents d").fetchall()
        == before_documents
    )
    assert database.execute(
        "SELECT chunk_order, context_uncertain FROM chunks ORDER BY chunk_order"
    ).fetchall() == [(1, True), (2, True)]


@pytest.mark.parametrize(
    "field", ["text", "text_sha256", "section_headings", "source_pages", "model"]
)
def test_stored_content_mismatch_rolls_back_entire_load(database, embedded_chain, tmp_path, field):
    document, data, path = embedded_chain
    load_document_chunks(database, document, path)
    before = database.execute(
        "SELECT row_to_json(c)::text FROM chunks c ORDER BY chunk_id"
    ).fetchall()
    incoming = copy.deepcopy(data)
    incoming["chunks"][0]["context_uncertain"] = False
    if field == "model":
        incoming["model"] = "different-model"
    else:
        incoming["chunks"][1][field] = (
            [999]
            if field == "source_pages"
            else (["Different heading"] if field == "section_headings" else "different")
        )
    mismatch = tmp_path / "mismatch.json"
    save_embeddings(incoming, mismatch)
    with pytest.raises(ValueError, match="Stored content"):
        load_document_chunks(database, document, mismatch)
    assert (
        database.execute("SELECT row_to_json(c)::text FROM chunks c ORDER BY chunk_id").fetchall()
        == before
    )


def test_relationship_cannot_reference_another_document_version(database, embedded_chain):
    document, data, path = embedded_chain
    load_document_chunks(database, document, path)
    other = {**document, "sha256": "b" * 64}
    other_id = save_document(database, other)
    incoming = {
        **data["chunks"][0],
        "chunk_id": "other-version-only",
        "previous_chunk_id": None,
        "next_chunk_id": None,
    }
    save_chunk(database, other_id, incoming, data["model"])
    original_id = database.execute(
        "SELECT document_id FROM documents WHERE sha256 = %s", (document["sha256"],)
    ).fetchone()[0]
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        with database.transaction():
            database.execute(
                "UPDATE chunks SET next_chunk_id = %s WHERE document_id = %s AND chunk_order = 2",
                ("other-version-only", original_id),
            )
            database.execute("SET CONSTRAINTS ALL IMMEDIATE")


def test_document_chunk_order_is_unique(database, embedded_chain):
    document, _, path = embedded_chain
    load_document_chunks(database, document, path)
    with pytest.raises(psycopg.errors.UniqueViolation):
        with database.transaction():
            database.execute("UPDATE chunks SET chunk_order = 1")
            database.execute("SET CONSTRAINTS ALL IMMEDIATE")


def test_shorter_chain_cannot_unlink_existing_chunks(database, embedded_chain, tmp_path):
    document, data, path = embedded_chain
    load_document_chunks(database, document, path)
    shortened = copy.deepcopy(data)
    shortened["chunks"] = shortened["chunks"][:1]
    shortened["chunks"][0]["next_chunk_id"] = None
    path = tmp_path / "shortened.json"
    save_embeddings(shortened, path)
    with pytest.raises(ValueError, match="every stored chunk"):
        load_document_chunks(database, document, path)
    assert database.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2


def test_existing_fda_chunks_require_verified_relationship_metadata(database):
    record_path = os.getenv("TRAINLY_DATABASE_RECORD")
    embeddings_path = os.getenv("TRAINLY_DATABASE_EMBEDDINGS")
    if not record_path or not embeddings_path:
        pytest.skip("Set paths to existing FDA records with verified relationship metadata")
    document = json.loads(Path(record_path).read_text())
    data = json.loads(Path(embeddings_path).read_text())
    fields = {"chunk_order", "previous_chunk_id", "next_chunk_id", "context_uncertain"}
    if not all(fields <= chunk.keys() for chunk in data["chunks"]):
        pytest.skip(
            "Legacy FDA embeddings need verified relationship backfill; no metadata invented"
        )
    assert load_document_chunks(database, document, Path(embeddings_path)) == len(data["chunks"])
    assert load_document_chunks(database, document, Path(embeddings_path)) == len(data["chunks"])
    assert database.execute("SELECT count(*) FROM chunks").fetchone()[0] == len(data["chunks"])
