"""Record local source versions, one document at a time."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from trainly.config import SourceDocument
from trainly.tracing import trace_metadata, trace_operation


@trace_operation("source.version")
def record_version(
    source: SourceDocument,
    content: bytes,
    directory: Path = Path(".cache/trainly/documents"),
) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)

    document_hash = hashlib.sha256(content).hexdigest()
    pdf_path = directory / f"{document_hash}.pdf"
    manifest_path = directory / "manifest.json"

    records: list[dict[str, str]] = (
        json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    )

    if not pdf_path.exists():
        pdf_path.write_bytes(content)

    for record in records:
        if record["source_id"] == source.source_id and record["sha256"] == document_hash:
            trace_metadata(cache_hit=True, source_id=source.source_id, pdf_sha256=document_hash)
            return record

    record = {
        "source_id": source.source_id,
        "title": source.title,
        "edition": source.edition,
        "url": source.url,
        "sha256": document_hash,
        "local_path": str(pdf_path.resolve()),
        "registered_at": datetime.now(UTC).isoformat(),
    }

    trace_metadata(cache_hit=False, source_id=source.source_id, pdf_sha256=document_hash)
    records.append(record)
    manifest_path.write_text(json.dumps(records, indent=2))
    return record
