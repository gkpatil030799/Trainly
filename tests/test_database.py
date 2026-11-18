"""Use technical metadata and mocked connections, never synthetic FDA content."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from trainly.database import (
    connect_database,
    load_document_chunks,
    save_chunk,
    save_document,
    validate_chunk_relationships,
)


@pytest.fixture
def document() -> dict[str, str]:
    return {
        "source_id": "technical-fixture",
        "title": "Technical fixture",
        "edition": "test",
        "url": "https://example.com/technical.pdf",
        "sha256": "a" * 64,
        "local_path": "technical.pdf",
        "registered_at": "2026-01-01T00:00:00Z",
    }


@pytest.fixture
def chunk(document: dict[str, str]) -> dict[str, object]:
    return {
        "chunk_id": "technical-1",
        "source_id": document["source_id"],
        "edition": document["edition"],
        "pdf_sha256": document["sha256"],
        "text": "Technical fixture text.",
        "section_headings": ["Technical heading"],
        "source_pages": [1],
        "missing_page_references": False,
        "batch_file": "a/pages-0001-0025.json",
        "text_sha256": "b" * 64,
        "token_count": 5,
        "embedding": [0.25] * 1536,
        "chunk_order": 1,
        "previous_chunk_id": None,
        "next_chunk_id": None,
        "context_uncertain": True,
    }


def test_connection_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "POSTGRES_HOST": "localhost",
        "POSTGRES_PORT": "5433",
        "POSTGRES_DB": "technical",
        "POSTGRES_USER": "test-user",
        "POSTGRES_PASSWORD": "test-only-password",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    with patch("trainly.database.psycopg.connect") as connect:
        assert connect_database() is connect.return_value
        connect.assert_called_once_with(
            host="localhost",
            port="5433",
            dbname="technical",
            user="test-user",
            password="test-only-password",
            connect_timeout=10,
        )


def test_document_values_are_parameters(document: dict[str, str]) -> None:
    connection = MagicMock()
    document["title"] = "Technical title'); DROP TABLE documents; --"
    connection.execute.return_value.fetchone.return_value = (7,)
    assert save_document(connection, document) == 7
    sql, parameters = connection.execute.call_args_list[0].args
    assert document["title"] not in sql
    assert parameters[1] == document["title"]
    assert "ON CONFLICT (source_id, sha256) DO NOTHING" in sql


def test_chunk_preserves_vector_and_metadata(chunk: dict[str, object]) -> None:
    connection = MagicMock()
    connection.execute.return_value.rowcount = 1
    assert save_chunk(connection, 7, chunk, "test-model") == 1
    sql, parameters = connection.execute.call_args.args
    assert parameters[:5] == (7, chunk["chunk_id"], chunk["text"], chunk["section_headings"], [1])
    assert parameters[9] == "test-model"
    assert json.loads(parameters[10]) == chunk["embedding"]
    assert parameters[11:] == (1, None, None, True)
    updates = sql.split("DO UPDATE SET")[1].split("WHERE")[0]
    for field in ("text", "embedding", "section_headings", "source_pages", "text_sha256"):
        assert f"{field} =" not in updates
    assert "IS NOT DISTINCT FROM" in sql
    for field in ("text", "text_sha256", "embedding_model", "section_headings", "source_pages"):
        assert f"chunks.{field}" in sql and f"EXCLUDED.{field}" in sql


def test_existing_content_mismatch_is_reported(chunk: dict[str, object]) -> None:
    connection = MagicMock()
    connection.execute.return_value.rowcount = 0
    with pytest.raises(ValueError, match="Stored content"):
        save_chunk(connection, 7, chunk, "test-model")


@pytest.mark.parametrize("dimensions", [1535, 1537])
def test_wrong_vector_dimensions_rejected(chunk: dict[str, object], dimensions: int) -> None:
    connection = MagicMock()
    chunk["embedding"] = [0.0] * dimensions
    with pytest.raises(ValueError, match="1,536"):
        save_chunk(connection, 7, chunk, "test-model")
    connection.execute.assert_not_called()


def test_loader_limits_input_and_uses_transaction(
    document: dict[str, str], chunk: dict[str, object], tmp_path: Path
) -> None:
    path = tmp_path / "embeddings.json"
    path.write_text(json.dumps({"model": "test-model", "chunks": [chunk, chunk]}))
    connection = MagicMock()
    with (
        patch("trainly.database.save_document", return_value=7),
        patch("trainly.database.save_chunk", return_value=1) as save,
    ):
        assert load_document_chunks(connection, document, path, limit=1) == 1
        connection.transaction.assert_called_once()
        save.assert_called_once_with(connection, 7, chunk, "test-model")


@pytest.mark.parametrize("field", ["source_id", "edition", "pdf_sha256"])
def test_wrong_document_relationship_rejected(
    document: dict[str, str], chunk: dict[str, object], tmp_path: Path, field: str
) -> None:
    chunk[field] = "different"
    path = tmp_path / "embeddings.json"
    path.write_text(json.dumps({"model": "test-model", "chunks": [chunk]}))
    connection = MagicMock()
    with pytest.raises(ValueError, match="source metadata"):
        load_document_chunks(connection, document, path)
    connection.execute.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1])
def test_nonpositive_limit_rejected(document: dict[str, str], tmp_path: Path, limit: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        load_document_chunks(MagicMock(), document, tmp_path / "unused.json", limit=limit)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chunk_order", 0),
        ("chunk_order", True),
        ("chunk_order", 2),
        ("context_uncertain", None),
        ("context_uncertain", "false"),
        ("previous_chunk_id", "different-version-chunk"),
        ("next_chunk_id", "missing-chunk"),
    ],
)
def test_invalid_relationships_rejected(
    chunk: dict[str, object], field: str, value: object
) -> None:
    chunk[field] = value
    with pytest.raises(ValueError):
        validate_chunk_relationships([chunk])


def test_duplicate_ids_rejected(chunk: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="Duplicate chunk IDs"):
        validate_chunk_relationships([chunk, chunk])


@pytest.mark.parametrize(
    "field", ["chunk_order", "previous_chunk_id", "next_chunk_id", "context_uncertain"]
)
def test_missing_relationships_are_not_invented(chunk: dict[str, object], field: str) -> None:
    del chunk[field]
    with pytest.raises(ValueError, match="verified relationship metadata"):
        validate_chunk_relationships([chunk])
    assert field not in chunk


def test_loader_rejects_truncating_a_linked_chain(
    document: dict[str, str], chunk: dict[str, object], tmp_path: Path
) -> None:
    second = {
        **chunk,
        "chunk_id": "technical-2",
        "chunk_order": 2,
        "previous_chunk_id": chunk["chunk_id"],
    }
    chunk["next_chunk_id"] = second["chunk_id"]
    path = tmp_path / "embeddings.json"
    path.write_text(json.dumps({"model": "test-model", "chunks": [chunk, second]}))
    connection = MagicMock()
    with pytest.raises(ValueError, match="complete document chain"):
        load_document_chunks(connection, document, path, limit=1)
    connection.execute.assert_not_called()
