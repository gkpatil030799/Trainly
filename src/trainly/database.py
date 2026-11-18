"""Store existing document records and embedded chunks in PostgreSQL."""

import json
import os
from pathlib import Path
from typing import cast

import psycopg
from psycopg import Connection


def connect_database() -> Connection[tuple[object, ...]]:
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB", "trainly"),
        user=os.getenv("POSTGRES_USER", "trainly"),
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=10,
    )


def initialize_database(connection: Connection[tuple[object, ...]]) -> None:
    connection.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))


def save_document(connection: Connection[tuple[object, ...]], document: dict[str, str]) -> int:
    connection.execute(
        """INSERT INTO documents
           (source_id, title, edition, url, sha256, local_path, registered_at)
           VALUES (%s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (source_id, sha256) DO NOTHING""",
        (
            document["source_id"],
            document["title"],
            document["edition"],
            document["url"],
            document["sha256"],
            document["local_path"],
            document["registered_at"],
        ),
    )
    row = connection.execute(
        "SELECT document_id FROM documents WHERE source_id = %s AND sha256 = %s",
        (document["source_id"], document["sha256"]),
    ).fetchone()
    if row is None:
        raise RuntimeError("Document was not saved")
    return cast(int, row[0])


def validate_chunk_relationships(chunks: list[dict[str, object]]) -> None:
    """Accept a complete ordered chain, not a truncated slice with dangling links."""
    ids = [chunk["chunk_id"] for chunk in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate chunk IDs in the document chain")
    for index, chunk in enumerate(chunks):
        required = {"chunk_order", "previous_chunk_id", "next_chunk_id", "context_uncertain"}
        if not required <= chunk.keys():
            raise ValueError("Chunks require verified relationship metadata before loading")
        if type(chunk["chunk_order"]) is not int or chunk["chunk_order"] != index + 1:
            raise ValueError("Chunk order must be sequential, starting at 1")
        if not isinstance(chunk["context_uncertain"], bool):
            raise ValueError("Context uncertainty must be a boolean")
        previous_id = ids[index - 1] if index else None
        next_id = ids[index + 1] if index + 1 < len(ids) else None
        if chunk["previous_chunk_id"] != previous_id or chunk["next_chunk_id"] != next_id:
            raise ValueError("Chunk links must match the supplied complete document chain")


def save_chunk(
    connection: Connection[tuple[object, ...]],
    document_id: int,
    chunk: dict[str, object],
    model: str,
) -> int:
    embedding = chunk["embedding"]
    if not isinstance(embedding, list) or len(embedding) != 1536:
        raise ValueError("Chunk embedding must contain 1,536 dimensions")
    cursor = connection.execute(
        """INSERT INTO chunks
           (document_id, chunk_id, text, section_headings, source_pages,
            missing_page_references, batch_file, text_sha256, token_count,
            embedding_model, embedding, chunk_order, previous_chunk_id, next_chunk_id,
            context_uncertain)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s, %s, %s)
           ON CONFLICT (document_id, chunk_id) DO UPDATE SET
               chunk_order = EXCLUDED.chunk_order,
               previous_chunk_id = EXCLUDED.previous_chunk_id,
               next_chunk_id = EXCLUDED.next_chunk_id,
               context_uncertain = EXCLUDED.context_uncertain
           WHERE (chunks.text, chunks.section_headings, chunks.source_pages,
                  chunks.missing_page_references, chunks.batch_file, chunks.text_sha256,
                  chunks.token_count, chunks.embedding_model)
               IS NOT DISTINCT FROM
                 (EXCLUDED.text, EXCLUDED.section_headings, EXCLUDED.source_pages,
                  EXCLUDED.missing_page_references, EXCLUDED.batch_file, EXCLUDED.text_sha256,
                  EXCLUDED.token_count, EXCLUDED.embedding_model)""",
        (
            document_id,
            chunk["chunk_id"],
            chunk["text"],
            chunk["section_headings"],
            chunk["source_pages"],
            chunk["missing_page_references"],
            chunk["batch_file"],
            chunk["text_sha256"],
            chunk["token_count"],
            model,
            json.dumps(embedding),
            chunk["chunk_order"],
            chunk["previous_chunk_id"],
            chunk["next_chunk_id"],
            chunk["context_uncertain"],
        ),
    )
    if cursor.rowcount == 0:
        raise ValueError(
            f"Stored content, provenance or model differs for chunk {chunk['chunk_id']}"
        )
    return cursor.rowcount


def load_document_chunks(
    connection: Connection[tuple[object, ...]],
    document: dict[str, str],
    embeddings_path: Path,
    limit: int | None = None,
) -> int:
    if limit is not None and limit < 1:
        raise ValueError("Chunk limit must be positive")
    data = json.loads(embeddings_path.read_text(encoding="utf-8"))
    chunks = data["chunks"][:limit]
    if not chunks:
        raise ValueError("Embedding file contains no chunks")
    for chunk in chunks:
        if (chunk["source_id"], chunk["edition"], chunk["pdf_sha256"]) != (
            document["source_id"],
            document["edition"],
            document["sha256"],
        ):
            raise ValueError("Chunk source metadata does not match the document")
    validate_chunk_relationships(chunks)
    with connection.transaction():
        document_id = save_document(connection, document)
        existing_ids = {
            row[0]
            for row in connection.execute(
                "SELECT chunk_id FROM chunks WHERE document_id = %s", (document_id,)
            ).fetchall()
        }
        if not existing_ids <= {chunk["chunk_id"] for chunk in chunks}:
            raise ValueError(
                "Provide verified relationships for every stored chunk in this version"
            )
        saved = 0
        for chunk in chunks:
            saved += save_chunk(connection, document_id, chunk, data["model"])
        return saved
