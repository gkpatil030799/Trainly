"""Manage knowledge-base document membership and resolve recorded source versions."""

import json
import os
from datetime import datetime
from pathlib import Path

from psycopg import sql
from pydantic import ValidationError

from trainly.config import (
    DOCUMENT_MANIFEST_PATH,
    KNOWLEDGE_BASE_CATALOG_PATH,
    KNOWLEDGE_BASE_DOCUMENTS_PATH,
)
from trainly.database import connect_database
from trainly.embeddings import MODEL
from trainly.knowledge_bases import list_knowledge_bases
from trainly.retrieval import TABLE_NAME
from trainly.tracing import trace_operation
from trainly.training_design import SourceVersion


def _read_records(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    records: list[dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))
    return records


def _validate_knowledge_base(knowledge_base_id: str, catalog_path: Path) -> None:
    records = list_knowledge_bases(catalog_path=catalog_path)
    if not any(record["knowledge_base_id"] == knowledge_base_id for record in records):
        raise ValueError("Unknown knowledge base ID")


@trace_operation("knowledge-base.associate")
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


@trace_operation("knowledge-base.documents")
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


def _latest_source_version(document: dict[str, object]) -> SourceVersion:
    document_id = document.get("document_id")
    records = document.get("versions")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Document {document_id} has no recorded versions")
    dated_records = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"Invalid version record for document {document_id}")
        try:
            registered_at = datetime.fromisoformat(record["registered_at"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Document {document_id} needs a valid registration timestamp"
            ) from error
        if registered_at.utcoffset() is None:
            raise ValueError(
                f"Document {document_id} needs a timezone-aware registration timestamp"
            )
        dated_records.append((registered_at, record))

    latest_time = max(timestamp for timestamp, _ in dated_records)
    latest = [record for timestamp, record in dated_records if timestamp == latest_time]
    if len(latest) != 1:
        raise ValueError(f"Document {document_id} has ambiguous latest versions")
    metadata = {
        "source_id": latest[0].get("source_id"),
        "edition": latest[0].get("edition"),
        "pdf_sha256": latest[0].get("sha256"),
    }
    try:
        source = SourceVersion.model_validate(metadata)
    except ValidationError as error:
        fields = ", ".join(str(issue["loc"][0]) for issue in error.errors())
        raise ValueError(f"Document {document_id} has invalid metadata fields: {fields}") from error
    if source.source_id != document_id or source.model_dump() != metadata:
        raise ValueError(
            f"Document {document_id} has inconsistent or noncanonical source_id metadata"
        )
    return source


@trace_operation("knowledge-base.resolve-sources")
def resolve_knowledge_base_sources(
    knowledge_base_id: str, *, schema_name: str | None = None
) -> list[SourceVersion]:
    documents = list_documents_for_knowledge_base(knowledge_base_id)
    sources = [_latest_source_version(document) for document in documents]
    if not sources:
        return []
    schema_name = schema_name or os.getenv("TRAINLY_VECTOR_SCHEMA")
    if not schema_name:
        raise ValueError("Set TRAINLY_VECTOR_SCHEMA or provide schema_name to check the index")
    with connect_database() as connection:
        for source in sources:
            row = connection.execute(
                sql.SQL("""SELECT EXISTS (
                    SELECT 1 FROM {}
                    WHERE langchain_metadata->>'source_id' = %s
                      AND langchain_metadata->>'edition' = %s
                      AND langchain_metadata->>'pdf_sha256' = %s
                      AND langchain_metadata->>'embedding_model' = %s
                )""").format(sql.Identifier(schema_name, TABLE_NAME)),
                (source.source_id, source.edition, source.pdf_sha256, MODEL),
            ).fetchone()
            if row is None or not row[0]:
                raise ValueError(
                    f"No matching indexed chunks for latest version of {source.source_id} "
                    f"({source.pdf_sha256})"
                )
    return sources
