"""Test document membership and source resolution using isolated records and mocked SQL."""

import importlib
import json
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from trainly import knowledge_base_documents
from trainly.config import SourceDocument
from trainly.embeddings import MODEL
from trainly.knowledge_base_documents import (
    assign_document_to_knowledge_base,
    list_documents_for_knowledge_base,
    resolve_knowledge_base_sources,
)
from trainly.knowledge_bases import create_knowledge_base
from trainly.training_design import SourceVersion
from trainly.versioning import record_version


@pytest.fixture
def registered_data(tmp_path):
    catalog = tmp_path / "knowledge_bases.json"
    directory = tmp_path / "documents"
    paths = {
        "catalog_path": catalog,
        "manifest_path": directory / "manifest.json",
        "mapping_path": tmp_path / "mappings" / "documents.json",
    }
    kb = create_knowledge_base("Technical guides", catalog_path=catalog)
    source = SourceDocument(
        "technical-guide", "Technical guide", "1", "https://example.com/guide.pdf"
    )
    content = (Path(__file__).parent / "fixtures" / "blank.pdf").read_bytes()
    record = record_version(source, content, directory)
    return kb["knowledge_base_id"], source, content, record, paths


def test_assignment_and_listing_preserve_original_document_metadata(registered_data):
    kb_id, source, _, record, paths = registered_data
    manifest_before = paths["manifest_path"].read_bytes()
    pdf_before = Path(record["local_path"]).read_bytes()

    assign_document_to_knowledge_base(kb_id, source.source_id, **paths)

    assert list_documents_for_knowledge_base(kb_id, **paths) == [
        {"document_id": source.source_id, "versions": [record]}
    ]
    assert json.loads(paths["mapping_path"].read_text()) == [
        {"knowledge_base_id": kb_id, "document_id": source.source_id}
    ]
    assert paths["manifest_path"].read_bytes() == manifest_before
    assert Path(record["local_path"]).read_bytes() == pdf_before


def test_unassigned_knowledge_base_is_empty_without_automatic_mapping(registered_data):
    kb_id, _, _, _, paths = registered_data
    assert list_documents_for_knowledge_base(kb_id, **paths) == []
    assert not paths["mapping_path"].exists()


def test_repeat_assignment_is_idempotent(registered_data):
    kb_id, source, _, _, paths = registered_data
    assign_document_to_knowledge_base(kb_id, source.source_id, **paths)
    before = paths["mapping_path"].read_bytes()
    assign_document_to_knowledge_base(kb_id, source.source_id, **paths)
    assert paths["mapping_path"].read_bytes() == before
    assert len(list_documents_for_knowledge_base(kb_id, **paths)) == 1


def test_associations_survive_module_reload(registered_data):
    kb_id, source, _, record, paths = registered_data
    assign_document_to_knowledge_base(kb_id, source.source_id, **paths)
    reloaded = importlib.reload(knowledge_base_documents)
    assert reloaded.list_documents_for_knowledge_base(kb_id, **paths) == [
        {"document_id": source.source_id, "versions": [record]}
    ]


@pytest.mark.parametrize("invalid_id", ["", "missing", "not-a-uuid"])
def test_unknown_knowledge_base_is_rejected(invalid_id, registered_data):
    _, source, _, _, paths = registered_data
    with pytest.raises(ValueError, match="Unknown knowledge base"):
        assign_document_to_knowledge_base(invalid_id, source.source_id, **paths)
    with pytest.raises(ValueError, match="Unknown knowledge base"):
        list_documents_for_knowledge_base(invalid_id, **paths)
    assert not paths["mapping_path"].exists()


@pytest.mark.parametrize("invalid_id", ["", "missing", "1"])
def test_unknown_documents_and_version_row_ids_are_rejected(invalid_id, registered_data):
    kb_id, _, _, _, paths = registered_data
    with pytest.raises(ValueError, match="Unknown document"):
        assign_document_to_knowledge_base(kb_id, invalid_id, **paths)
    assert not paths["mapping_path"].exists()


def test_hash_and_filename_are_not_document_identifiers(registered_data):
    kb_id, _, _, record, paths = registered_data
    for invalid_id in [record["sha256"], record["local_path"]]:
        with pytest.raises(ValueError, match="Unknown document"):
            assign_document_to_knowledge_base(kb_id, invalid_id, **paths)


def test_membership_retains_history_and_includes_new_versions(registered_data):
    kb_id, source, content, first, paths = registered_data
    directory = paths["manifest_path"].parent
    second = record_version(source, content + b"\n% technical fixture version 2\n", directory)
    assign_document_to_knowledge_base(kb_id, source.source_id, **paths)
    mapping_before = paths["mapping_path"].read_bytes()
    third = record_version(source, content + b"\n% technical fixture version 3\n", directory)

    assert list_documents_for_knowledge_base(kb_id, **paths) == [
        {"document_id": source.source_id, "versions": [first, second, third]}
    ]
    assert paths["mapping_path"].read_bytes() == mapping_before


def test_multiple_documents_and_knowledge_bases_are_isolated(registered_data):
    kb_id, source, content, first, paths = registered_data
    other_kb = create_knowledge_base("Other guides", catalog_path=paths["catalog_path"])
    other_source = SourceDocument(
        "other-guide", "Other guide", "1", "https://example.com/other.pdf"
    )
    second = record_version(other_source, content, paths["manifest_path"].parent)
    assign_document_to_knowledge_base(kb_id, source.source_id, **paths)
    assign_document_to_knowledge_base(kb_id, other_source.source_id, **paths)
    assign_document_to_knowledge_base(
        other_kb["knowledge_base_id"], other_source.source_id, **paths
    )

    assert list_documents_for_knowledge_base(kb_id, **paths) == [
        {"document_id": source.source_id, "versions": [first]},
        {"document_id": other_source.source_id, "versions": [second]},
    ]
    assert list_documents_for_knowledge_base(other_kb["knowledge_base_id"], **paths) == [
        {"document_id": other_source.source_id, "versions": [second]}
    ]


def test_missing_registered_document_is_reported_instead_of_silently_dropped(registered_data):
    kb_id, source, _, _, paths = registered_data
    assign_document_to_knowledge_base(kb_id, source.source_id, **paths)
    paths["manifest_path"].unlink()
    with pytest.raises(ValueError, match="missing from the version manifest"):
        list_documents_for_knowledge_base(kb_id, **paths)


def test_corrupt_mapping_is_reported_without_overwriting(registered_data):
    kb_id, source, _, _, paths = registered_data
    paths["mapping_path"].parent.mkdir()
    paths["mapping_path"].write_text("invalid json")
    with pytest.raises(json.JSONDecodeError):
        assign_document_to_knowledge_base(kb_id, source.source_id, **paths)
    with pytest.raises(json.JSONDecodeError):
        list_documents_for_knowledge_base(kb_id, **paths)
    assert paths["mapping_path"].read_text() == "invalid json"


@pytest.fixture
def sources_setup(tmp_path, monkeypatch):
    catalog = tmp_path / "knowledge_bases.json"
    documents = tmp_path / "documents"
    paths = {
        "catalog_path": catalog,
        "manifest_path": documents / "manifest.json",
        "mapping_path": tmp_path / "mapping.json",
    }
    kb = create_knowledge_base("Technical guides", catalog_path=catalog)
    other = create_knowledge_base("Other guides", catalog_path=catalog)
    monkeypatch.setattr(
        knowledge_base_documents,
        "list_documents_for_knowledge_base",
        partial(list_documents_for_knowledge_base, **paths),
    )
    connection = MagicMock()
    connection.execute.return_value.fetchone.return_value = (True,)
    connect = MagicMock()
    connect.return_value.__enter__.return_value = connection
    monkeypatch.setattr(knowledge_base_documents, "connect_database", connect)
    monkeypatch.setenv("TRAINLY_VECTOR_SCHEMA", "isolated_source_test")
    return (
        kb["knowledge_base_id"],
        other["knowledge_base_id"],
        documents,
        paths,
        connection,
        connect,
    )


def register_source(source_id, edition, content, directory):
    pdf = (Path(__file__).parent / "fixtures" / "blank.pdf").read_bytes()
    return record_version(
        SourceDocument(
            source_id, "Technical fixture", edition, "https://example.com/technical.pdf"
        ),
        pdf + b"\n% technical fixture: " + content + b"\n",
        directory,
    )


@pytest.mark.parametrize("edition", ["1", ""])
def test_resolves_exact_recorded_metadata_and_parameterizes_index_check(sources_setup, edition):
    kb_id, _, directory, paths, connection, _ = sources_setup
    record = register_source("technical-a", edition, b"technical fixture bytes", directory)
    assign_document_to_knowledge_base(kb_id, record["source_id"], **paths)
    before = paths["manifest_path"].read_bytes()

    result = resolve_knowledge_base_sources(kb_id)

    assert result == [
        SourceVersion(source_id="technical-a", edition=edition, pdf_sha256=record["sha256"])
    ]
    query, parameters = connection.execute.call_args.args
    assert '"isolated_source_test"."trainly_vectors"' in query.as_string()
    assert parameters == ("technical-a", edition, record["sha256"], MODEL)
    assert "SELECT EXISTS" in query.as_string()
    assert paths["manifest_path"].read_bytes() == before


def test_multiple_documents_and_knowledge_base_isolation(sources_setup):
    kb_id, other_id, directory, paths, connection, _ = sources_setup
    a = register_source("technical-a", "1", b"a", directory)
    b = register_source("technical-b", "2", b"b", directory)
    c = register_source("technical-c", "3", b"c", directory)
    assign_document_to_knowledge_base(kb_id, a["source_id"], **paths)
    assign_document_to_knowledge_base(kb_id, b["source_id"], **paths)
    assign_document_to_knowledge_base(other_id, c["source_id"], **paths)

    assert [source.source_id for source in resolve_knowledge_base_sources(kb_id)] == [
        "technical-a",
        "technical-b",
    ]
    assert [source.source_id for source in resolve_knowledge_base_sources(other_id)] == [
        "technical-c"
    ]
    assert connection.execute.call_count == 3


def test_empty_knowledge_base_needs_no_database_or_schema(sources_setup, monkeypatch):
    kb_id, _, _, _, _, connect = sources_setup
    monkeypatch.delenv("TRAINLY_VECTOR_SCHEMA")
    assert resolve_knowledge_base_sources(kb_id) == []
    connect.assert_not_called()


def test_latest_selection_uses_timestamps_not_list_order(sources_setup):
    kb_id, _, directory, paths, _, _ = sources_setup
    first = register_source("technical-a", "1", b"old", directory)
    latest = register_source("technical-a", "2", b"new", directory)
    first["registered_at"] = "2026-01-01T00:00:00+00:00"
    latest["registered_at"] = "2026-02-01T00:00:00+00:00"
    paths["manifest_path"].write_text(json.dumps([latest, first]))
    assign_document_to_knowledge_base(kb_id, "technical-a", **paths)
    assert resolve_knowledge_base_sources(kb_id) == [
        SourceVersion(source_id="technical-a", edition="2", pdf_sha256=latest["sha256"])
    ]


def test_unindexed_latest_version_is_not_replaced_by_an_older_version(sources_setup):
    kb_id, _, directory, paths, connection, _ = sources_setup
    register_source("technical-a", "1", b"old", directory)
    latest = register_source("technical-a", "2", b"new", directory)
    assign_document_to_knowledge_base(kb_id, "technical-a", **paths)
    connection.execute.return_value.fetchone.return_value = (False,)
    with pytest.raises(ValueError, match="No matching indexed chunks"):
        resolve_knowledge_base_sources(kb_id)
    connection.execute.assert_called_once()
    assert connection.execute.call_args.args[1][2] == latest["sha256"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("edition", None),
        ("sha256", "invalid"),
        ("source_id", "another-source"),
        ("edition", " 1 "),
    ],
)
def test_missing_invalid_or_changed_metadata_is_rejected(field, value, sources_setup, monkeypatch):
    kb_id, _, _, _, _, connect = sources_setup
    record = {
        "source_id": "technical-a",
        "edition": "1",
        "sha256": "a" * 64,
        "registered_at": "2026-01-01T00:00:00+00:00",
    }
    record[field] = value
    monkeypatch.setattr(
        knowledge_base_documents,
        "list_documents_for_knowledge_base",
        lambda kb: [{"document_id": "technical-a", "versions": [record]}],
    )
    with pytest.raises(ValueError, match="pdf_sha256" if field == "sha256" else field):
        resolve_knowledge_base_sources(kb_id)
    connect.assert_not_called()


@pytest.mark.parametrize("versions", [[], None])
def test_missing_versions_are_reported(versions, sources_setup, monkeypatch):
    kb_id, _, _, _, _, connect = sources_setup
    monkeypatch.setattr(
        knowledge_base_documents,
        "list_documents_for_knowledge_base",
        lambda kb: [{"document_id": "technical-a", "versions": versions}],
    )
    with pytest.raises(ValueError, match="no recorded versions"):
        resolve_knowledge_base_sources(kb_id)
    connect.assert_not_called()


@pytest.mark.parametrize("timestamp", [None, "invalid", "2026-01-01T00:00:00"])
def test_invalid_timestamps_are_not_guessed(timestamp, sources_setup, monkeypatch):
    kb_id, _, _, _, _, _ = sources_setup
    record = {
        "source_id": "technical-a",
        "edition": "1",
        "sha256": "a" * 64,
        "registered_at": timestamp,
    }
    monkeypatch.setattr(
        knowledge_base_documents,
        "list_documents_for_knowledge_base",
        lambda kb: [{"document_id": "technical-a", "versions": [record]}],
    )
    with pytest.raises(ValueError, match="timestamp"):
        resolve_knowledge_base_sources(kb_id)


def test_tied_latest_versions_are_reported_as_ambiguous(sources_setup, monkeypatch):
    kb_id, _, _, _, _, _ = sources_setup
    first = {
        "source_id": "technical-a",
        "edition": "1",
        "sha256": "a" * 64,
        "registered_at": "2026-01-01T00:00:00+00:00",
    }
    second = {**first, "sha256": "b" * 64}
    monkeypatch.setattr(
        knowledge_base_documents,
        "list_documents_for_knowledge_base",
        lambda kb: [{"document_id": "technical-a", "versions": [first, second]}],
    )
    with pytest.raises(ValueError, match="ambiguous latest"):
        resolve_knowledge_base_sources(kb_id)


def test_missing_schema_and_unknown_knowledge_base_are_reported(sources_setup, monkeypatch):
    kb_id, _, directory, paths, _, connect = sources_setup
    record = register_source("technical-a", "1", b"fixture", directory)
    assign_document_to_knowledge_base(kb_id, record["source_id"], **paths)
    monkeypatch.delenv("TRAINLY_VECTOR_SCHEMA")
    with pytest.raises(ValueError, match="TRAINLY_VECTOR_SCHEMA"):
        resolve_knowledge_base_sources(kb_id)
    with pytest.raises(ValueError, match="Unknown knowledge base"):
        resolve_knowledge_base_sources("missing")
    connect.assert_not_called()


def test_explicit_schema_is_safely_quoted(sources_setup):
    kb_id, _, directory, paths, connection, _ = sources_setup
    record = register_source("technical-a", "1", b"fixture", directory)
    assign_document_to_knowledge_base(kb_id, record["source_id"], **paths)
    resolve_knowledge_base_sources(kb_id, schema_name='schema"name')
    assert '"schema""name"."trainly_vectors"' in connection.execute.call_args.args[0].as_string()


def test_database_failure_does_not_return_unconfirmed_sources(sources_setup):
    kb_id, _, directory, paths, _, connect = sources_setup
    record = register_source("technical-a", "1", b"fixture", directory)
    assign_document_to_knowledge_base(kb_id, record["source_id"], **paths)
    connect.side_effect = RuntimeError("Technical fixture: database unavailable")
    with pytest.raises(RuntimeError, match="database unavailable"):
        resolve_knowledge_base_sources(kb_id)
