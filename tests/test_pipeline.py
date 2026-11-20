"""Exercise orchestration using technical chunks and mocked external services."""

import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai import OpenAI
from openai.types import CreateEmbeddingResponse

from trainly import pipeline
from trainly.config import SourceDocument
from trainly.embeddings import DIMENSIONS, MODEL
from trainly.uploaded_sources import register_uploaded_document


@pytest.fixture
def stages(monkeypatch, tmp_path):
    source = SourceDocument("technical-a", "Technical fixture", "test", "https://example.com/a.pdf")
    content = Path("tests/fixtures/blank.pdf").read_bytes()
    download = MagicMock(return_value=(source, content))
    monkeypatch.setattr(pipeline, "ingest_document", download)
    paths = [tmp_path / "pages-0001-0025.json", tmp_path / "pages-0026-0050.json"]
    parsed = MagicMock(side_effect=lambda *args, **kwargs: iter(paths))
    monkeypatch.setattr(pipeline, "parse_pdf", parsed)
    monkeypatch.setattr(pipeline, "create_chunker", MagicMock())
    produced = []

    def chunks(record, batch_paths, chunker):
        assert batch_paths == paths
        for index in range(101):
            produced.append(index)
            yield {
                "chunk_id": f"{record['source_id']}:technical:{index + 1}",
                "source_id": record["source_id"],
                "edition": record["edition"],
                "pdf_sha256": record["sha256"],
                "source_pages": [1],
                "source_item_refs": [f"#/texts/{index}"],
                "section_headings": ["Technical"],
                "text": f"Technical paragraph {index % 100}.",
                "token_count": 5,
                "chunk_order": index + 1,
                "previous_chunk_id": f"{record['source_id']}:technical:{index}" if index else None,
                "next_chunk_id": f"{record['source_id']}:technical:{index + 2}"
                if index < 100
                else None,
                "context_uncertain": index in (0, 100),
            }

    monkeypatch.setattr(pipeline, "chunk_document", chunks)
    client = MagicMock(spec=OpenAI)

    def embed(**kwargs):
        count = len(kwargs["input"])
        return CreateEmbeddingResponse(
            model=MODEL,
            object="list",
            data=[
                {"index": index, "object": "embedding", "embedding": [0.25] * DIMENSIONS}
                for index in range(count)
            ],
            usage={"prompt_tokens": count * 5, "total_tokens": count * 5},
        )

    client.embeddings.create.side_effect = embed
    rows = {}
    consumed_at_import = []

    def insert(**kwargs):
        consumed_at_import.append(len(produced))
        for index, row_id in enumerate(kwargs["ids"]):
            rows[row_id] = (
                kwargs["texts"][index],
                kwargs["metadatas"][index],
                kwargs["embeddings"][index],
            )
        return kwargs["ids"]

    store = MagicMock()
    store.add_embeddings.side_effect = insert
    directories = {
        "document_directory": tmp_path / "documents",
        "parsed_directory": tmp_path / "parsed",
        "embedding_directory": tmp_path / "embeddings",
    }
    return source, download, parsed, client, store, rows, directories, consumed_at_import


def test_one_document_streams_batches_preserves_metadata_and_reruns_without_api_calls(stages):
    source, _, parsed, client, store, rows, directories, consumed = stages
    result = pipeline.process_document(source.source_id, store, client, **directories)
    assert result["chunks_upserted"] == len(rows) == 101
    assert "chunks_indexed" not in result
    assert result["embedded_texts"] == 100
    assert result["api_calls"] == 10
    assert result["cache_hits"] == 1
    assert consumed == [50, 100, 101]
    assert [len(call.kwargs["texts"]) for call in store.add_embeddings.call_args_list] == [
        50,
        50,
        1,
    ]
    assert parsed.call_args.kwargs["batch_size"] == 25
    for text, metadata, vector in rows.values():
        assert metadata["source_id"] == source.source_id
        assert metadata["title"] == source.title and metadata["edition"] == source.edition
        assert metadata["url"] == source.url
        assert metadata["pdf_sha256"] == result["pdf_sha256"]
        assert metadata["source_pages"] == [1] and metadata["source_item_refs"]
        order = metadata["chunk_order"]
        assert metadata["previous_chunk_id"] == (
            f"technical-a:technical:{order - 1}" if order > 1 else None
        )
        assert metadata["next_chunk_id"] == (
            f"technical-a:technical:{order + 1}" if order < 101 else None
        )
        assert text.startswith("Technical paragraph") and len(vector) == DIMENSIONS
    before = copy.deepcopy(rows)
    client.reset_mock()
    repeated = pipeline.process_document(source.source_id, store, client, **directories)
    assert repeated["api_calls"] == repeated["embedded_texts"] == 0
    assert repeated["chunks_upserted"] == 101
    client.embeddings.create.assert_not_called()
    assert rows == before
    assert len(json.loads((directories["document_directory"] / "manifest.json").read_text())) == 1


def test_uploaded_document_reuses_pipeline_and_keeps_uuid_and_caches(stages, tmp_path):
    _, download, parsed, client, store, rows, directories, _ = stages
    upload = tmp_path / "guide.pdf"
    upload.write_bytes(Path("tests/fixtures/blank.pdf").read_bytes())
    uploaded_directory = tmp_path / "uploaded"
    registration = register_uploaded_document(upload, directory=uploaded_directory)
    source_id = registration["source_id"]
    upload.unlink()
    registry_before = (uploaded_directory / "registry.json").read_bytes()
    arguments = {"uploaded_directory": uploaded_directory, **directories}

    result = pipeline.process_uploaded_document(source_id, store, client, **arguments)

    assert result["source_id"] == source_id
    assert result["chunks_upserted"] == len(rows) == 101
    assert result["parsed_batches"] == 2
    download.assert_not_called()
    record = parsed.call_args.args[0]
    assert record["source_id"] == source_id
    assert record["title"] == registration["original_filename"]
    assert record["edition"] == record["url"] == ""
    assert record["sha256"] == result["pdf_sha256"]
    assert parsed.call_args.kwargs["batch_size"] == 25
    for _, metadata, vector in rows.values():
        assert metadata["source_id"] == source_id
        assert metadata["pdf_sha256"] == result["pdf_sha256"]
        assert metadata["title"] == "guide.pdf"
        assert metadata["edition"] == metadata["url"] == ""
        assert metadata["chunk_id"].startswith(source_id + ":")
        assert metadata["source_pages"] == [1]
        assert len(vector) == DIMENSIONS

    manifest = directories["document_directory"] / "manifest.json"
    manifest_before = manifest.read_bytes()
    indexed_before = copy.deepcopy(rows)
    client.reset_mock()
    repeated = pipeline.process_uploaded_document(source_id, store, client, **arguments)
    assert repeated["api_calls"] == repeated["embedded_texts"] == 0
    assert repeated["pdf_sha256"] == result["pdf_sha256"]
    assert repeated["cache_hits"] == 101
    client.embeddings.create.assert_not_called()
    assert rows == indexed_before
    assert manifest.read_bytes() == manifest_before
    assert len(json.loads(manifest.read_text())) == 1
    assert (uploaded_directory / "registry.json").read_bytes() == registry_before


def test_unknown_uploaded_source_fails_before_processing(stages, tmp_path):
    _, download, parsed, client, store, _, directories, _ = stages
    with pytest.raises(ValueError, match="Unknown uploaded source ID"):
        pipeline.process_uploaded_document(
            "missing", store, client, uploaded_directory=tmp_path / "uploaded", **directories
        )
    download.assert_not_called()
    parsed.assert_not_called()
    client.embeddings.create.assert_not_called()
    store.add_embeddings.assert_not_called()
    assert not directories["document_directory"].exists()


def test_missing_registered_pdf_fails_before_versioning_or_processing(stages, tmp_path):
    _, download, parsed, client, store, _, directories, _ = stages
    uploaded_directory = tmp_path / "uploaded"
    registration = register_uploaded_document(
        Path("tests/fixtures/blank.pdf"), directory=uploaded_directory
    )
    Path(registration["local_path"]).unlink()
    with pytest.raises(FileNotFoundError, match="Registered PDF is missing"):
        pipeline.process_uploaded_document(
            registration["source_id"],
            store,
            client,
            uploaded_directory=uploaded_directory,
            **directories,
        )
    download.assert_not_called()
    parsed.assert_not_called()
    assert not directories["document_directory"].exists()


@pytest.mark.parametrize(
    "stage", ["parse_pdf", "chunk_document", "embed_document_chunks", "index_document_chunks"]
)
def test_uploaded_processing_failure_is_propagated_and_version_is_retained(
    stage, stages, tmp_path, monkeypatch
):
    _, download, _, client, store, _, directories, _ = stages
    uploaded_directory = tmp_path / "uploaded"
    registration = register_uploaded_document(
        Path("tests/fixtures/blank.pdf"), directory=uploaded_directory
    )
    monkeypatch.setattr(
        pipeline, stage, MagicMock(side_effect=RuntimeError("Processing interrupted"))
    )
    with pytest.raises(RuntimeError, match="Processing interrupted"):
        pipeline.process_uploaded_document(
            registration["source_id"],
            store,
            client,
            uploaded_directory=uploaded_directory,
            **directories,
        )
    download.assert_not_called()
    records = json.loads((directories["document_directory"] / "manifest.json").read_text())
    assert len(records) == 1
    assert records[0]["source_id"] == registration["source_id"]
    assert Path(registration["local_path"]).is_file()


def test_failed_embedding_request_keeps_completed_vectors_for_retry(stages):
    source, _, _, client, store, rows, directories, _ = stages
    real_response = client.embeddings.create.side_effect
    calls = 0

    def fail_second(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Embedding service interrupted")
        return real_response(**kwargs)

    client.embeddings.create.side_effect = fail_second
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.process_document(source.source_id, store, client, **directories)
    assert not rows
    assert len(list(directories["embedding_directory"].rglob("*.json"))) == 10
    client.embeddings.create.side_effect = real_response
    result = pipeline.process_document(source.source_id, store, client, **directories)
    assert result["embedded_texts"] == 90
    assert result["cache_hits"] == 11
    assert len(rows) == 101


def test_failed_indexing_reuses_embeddings_and_upserts_the_same_ids(stages):
    source, _, _, client, store, rows, directories, _ = stages
    insert = store.add_embeddings.side_effect
    calls = 0

    def fail_second(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Database interrupted")
        return insert(**kwargs)

    store.add_embeddings.side_effect = fail_second
    with pytest.raises(RuntimeError, match="Database interrupted"):
        pipeline.process_document(source.source_id, store, client, **directories)
    assert len(rows) == 50
    store.add_embeddings.side_effect = insert
    client.reset_mock()
    result = pipeline.process_document(source.source_id, store, client, **directories)
    client.embeddings.create.assert_not_called()
    assert result["api_calls"] == 0 and len(rows) == 101


def test_changed_pdf_preserves_old_version_and_uses_distinct_vector_ids(stages):
    source, download, _, client, store, rows, directories, _ = stages
    first = pipeline.process_document(source.source_id, store, client, **directories)
    download.return_value = (source, download.return_value[1] + b"\n% Technical version change\n")
    client.reset_mock()
    second = pipeline.process_document(source.source_id, store, client, **directories)
    assert first["pdf_sha256"] != second["pdf_sha256"]
    assert len(rows) == 202
    assert len(list(directories["document_directory"].glob("*.pdf"))) == 2
    client.embeddings.create.assert_not_called()


@pytest.mark.parametrize(
    "source_id,table_exists,fail",
    [(None, True, False), ("technical-b", False, False), (None, True, True)],
)
def test_pipeline_runs_selected_sources_sequentially_with_one_client_and_store(
    monkeypatch, source_id, table_exists, fail
):
    configured = {
        key: SourceDocument(key, "Technical", "test", "https://example.com/a.pdf")
        for key in ("technical-a", "technical-b")
    }
    monkeypatch.setattr(pipeline, "FDA_DOCUMENTS", configured)
    engine = MagicMock()
    engine.close = AsyncMock()
    monkeypatch.setattr(pipeline, "create_engine", MagicMock(return_value=engine))
    connection = MagicMock()
    connection.__enter__.return_value.execute.return_value.fetchone.return_value = (
        True,
        table_exists,
    )
    monkeypatch.setattr(pipeline, "connect_database", MagicMock(return_value=connection))
    initialize = MagicMock()
    monkeypatch.setattr(pipeline, "initialize_vector_table", initialize)
    store = MagicMock()
    create_store = MagicMock(return_value=store)
    monkeypatch.setattr(pipeline, "create_vector_store", create_store)
    sdk = MagicMock()
    monkeypatch.setattr(pipeline, "OpenAI", sdk)
    calls = []

    def process(selected, vector_store, client, **kwargs):
        calls.append((selected, vector_store, client))
        if fail:
            raise RuntimeError("Document failed")
        return {"source_id": selected}

    monkeypatch.setattr(pipeline, "process_document", process)
    expected = list(configured) if source_id is None else [source_id]
    if fail:
        with pytest.raises(RuntimeError, match="Document failed"):
            pipeline.run_pipeline(source_id, schema_name="selected_schema")
        expected = expected[:1]
    else:
        assert pipeline.run_pipeline(source_id, schema_name="selected_schema") == [
            {"source_id": key} for key in expected
        ]
    assert calls == [(key, store, sdk.return_value.__enter__.return_value) for key in expected]
    create_store.assert_called_once_with(engine, "selected_schema")
    assert initialize.call_count == (0 if table_exists else 1)
    if not table_exists:
        initialize.assert_called_once_with(engine, "selected_schema")
    connection.__enter__.return_value.execute.assert_called_once()
    assert connection.__enter__.return_value.execute.call_args.args[1] == (
        "selected_schema",
        "selected_schema",
        pipeline.TABLE_NAME,
    )
    engine.close.assert_awaited_once()
    sdk.return_value.__exit__.assert_called_once()


def test_unknown_source_fails_before_external_services(monkeypatch):
    engine = MagicMock()
    monkeypatch.setattr(pipeline, "create_engine", engine)
    with pytest.raises(ValueError, match="Unknown configured source"):
        pipeline.run_pipeline("not-configured", schema_name="selected_schema")
    engine.assert_not_called()


def test_missing_schema_stops_before_initialization_or_document_work(monkeypatch):
    engine = MagicMock()
    engine.close = AsyncMock()
    monkeypatch.setattr(pipeline, "create_engine", MagicMock(return_value=engine))
    connection = MagicMock()
    connection.__enter__.return_value.execute.return_value.fetchone.return_value = (False, False)
    monkeypatch.setattr(pipeline, "connect_database", MagicMock(return_value=connection))
    initialize = MagicMock()
    monkeypatch.setattr(pipeline, "initialize_vector_table", initialize)
    process = MagicMock()
    monkeypatch.setattr(pipeline, "process_document", process)
    with pytest.raises(ValueError, match="does not exist or is inaccessible"):
        pipeline.run_pipeline(schema_name="missing_schema")
    initialize.assert_not_called()
    process.assert_not_called()
    engine.close.assert_awaited_once()


def test_schema_selection_is_explicit_in_python_and_cli():
    with pytest.raises(TypeError, match="schema_name"):
        pipeline.run_pipeline()
    with pytest.raises(SystemExit) as error:
        pipeline.parse_arguments([])
    assert error.value.code == 2
    arguments = pipeline.parse_arguments(["--schema", "selected_schema"])
    assert arguments.source_id is None and arguments.schema == "selected_schema"
    selected = pipeline.parse_arguments(["technical-a", "--schema", "selected_schema"])
    assert selected.source_id == "technical-a"
