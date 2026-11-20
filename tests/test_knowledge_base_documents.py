"""Use isolated catalogs and registered technical PDF fixtures for document membership."""

import importlib
import json
from pathlib import Path

import pytest

from trainly import knowledge_base_documents
from trainly.config import SourceDocument
from trainly.knowledge_base_documents import (
    assign_document_to_knowledge_base,
    list_documents_for_knowledge_base,
)
from trainly.knowledge_bases import create_knowledge_base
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
