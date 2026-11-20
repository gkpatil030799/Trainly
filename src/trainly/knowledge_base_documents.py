"""Associate knowledge bases with stable source IDs, independently of PDF versions."""

import json
from pathlib import Path

from trainly.config import (
    DOCUMENT_MANIFEST_PATH,
    KNOWLEDGE_BASE_CATALOG_PATH,
    KNOWLEDGE_BASE_DOCUMENTS_PATH,
)
from trainly.knowledge_bases import list_knowledge_bases


def _read_records(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    records: list[dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))
    return records


def _validate_knowledge_base(knowledge_base_id: str, catalog_path: Path) -> None:
    records = list_knowledge_bases(catalog_path=catalog_path)
    if not any(record["knowledge_base_id"] == knowledge_base_id for record in records):
        raise ValueError("Unknown knowledge base ID")


def assign_document_to_knowledge_base(
    knowledge_base_id: str,
    document_id: str,
    *,
    catalog_path: Path = KNOWLEDGE_BASE_CATALOG_PATH,
    manifest_path: Path = DOCUMENT_MANIFEST_PATH,
    mapping_path: Path = KNOWLEDGE_BASE_DOCUMENTS_PATH,
) -> None:
    """Idempotently link a registered source_id, not a PDF hash or database version-row ID."""
    _validate_knowledge_base(knowledge_base_id, catalog_path)
    documents = _read_records(manifest_path)
    if not any(record["source_id"] == document_id for record in documents):
        raise ValueError("Unknown document ID: use a registered source_id")

    associations = _read_records(mapping_path)
    association = {"knowledge_base_id": knowledge_base_id, "document_id": document_id}
    if association in associations:
        return
    associations.append(association)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_path.write_text(json.dumps(associations, indent=2), encoding="utf-8")


def list_documents_for_knowledge_base(
    knowledge_base_id: str,
    *,
    catalog_path: Path = KNOWLEDGE_BASE_CATALOG_PATH,
    manifest_path: Path = DOCUMENT_MANIFEST_PATH,
    mapping_path: Path = KNOWLEDGE_BASE_DOCUMENTS_PATH,
) -> list[dict[str, object]]:
    """Return each associated source once, with all its unchanged registered version records."""
    _validate_knowledge_base(knowledge_base_id, catalog_path)
    document_ids = {
        record["document_id"]
        for record in _read_records(mapping_path)
        if record["knowledge_base_id"] == knowledge_base_id
    }
    if not document_ids:
        return []

    versions: dict[str, list[dict[str, str]]] = {}
    for record in _read_records(manifest_path):
        if record["source_id"] in document_ids:
            versions.setdefault(record["source_id"], []).append(record)
    if document_ids - versions.keys():
        raise ValueError("An associated document is missing from the version manifest")
    return [
        {"document_id": document_id, "versions": records}
        for document_id, records in versions.items()
    ]
