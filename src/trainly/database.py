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
            embedding_model, embedding)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
           ON CONFLICT (document_id, chunk_id) DO NOTHING""",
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
        ),
    )
    return cursor.rowcount


def load_document_chunks(
    connection: Connection[tuple[object, ...]],
    document: dict[str, str],
    embeddings_path: Path,
    limit: int = 10,
) -> int:
    if limit < 1:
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
    with connection.transaction():
        document_id = save_document(connection, document)
        inserted = 0
        for chunk in chunks:
            inserted += save_chunk(connection, document_id, chunk, data["model"])
        return inserted
