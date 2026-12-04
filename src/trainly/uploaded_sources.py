"""Register local PDF sources separately from document version history."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pypdfium2 as pdfium

from trainly.config import MAX_PDF_SIZE, UPLOADED_SOURCES_DIRECTORY
from trainly.tracing import trace_operation


def _validate_pdf(pdf_path: Path) -> None:
    with pdf_path.open("rb") as file:
        if not file.read(5).startswith(b"%PDF-"):
            raise ValueError("File is not a PDF")
    if pdf_path.stat().st_size > MAX_PDF_SIZE:
        raise ValueError("PDF exceeds the configured size limit")
    try:
        with pdfium.PdfDocument(pdf_path) as document:
            if not len(document):
                raise ValueError("PDF contains no pages")
    except pdfium.PdfiumError as error:
        raise ValueError("File is not a readable PDF") from error


def _read_registrations(directory: Path) -> list[dict[str, str]]:
    registry_path = directory / "registry.json"
    if not registry_path.exists():
        return []
    records: list[dict[str, str]] = json.loads(registry_path.read_text(encoding="utf-8"))
    return records


@trace_operation("source.register")
def register_uploaded_document(
    pdf_path: Path, *, directory: Path = UPLOADED_SOURCES_DIRECTORY
) -> dict[str, str]:
    _validate_pdf(pdf_path)
    records = _read_registrations(directory)
    source_id = str(uuid4())
    stored_path = directory / f"{source_id}.pdf"
    record = {
        "source_id": source_id,
        "original_filename": pdf_path.name,
        "local_path": str(stored_path.resolve()),
        "registered_at": datetime.now(UTC).isoformat(),
    }
    records.append(record)
    directory.mkdir(parents=True, exist_ok=True)
    registry_path = directory / "registry.json"
    temporary_registry = registry_path.with_suffix(".tmp")
    try:
        shutil.copyfile(pdf_path, stored_path)
        temporary_registry.write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary_registry.replace(registry_path)
    except OSError:
        stored_path.unlink(missing_ok=True)
        temporary_registry.unlink(missing_ok=True)
        raise
    return record


@trace_operation("source.load")
def get_uploaded_document(
    source_id: str, *, directory: Path = UPLOADED_SOURCES_DIRECTORY
) -> dict[str, str]:
    for record in _read_registrations(directory):
        if record["source_id"] == source_id:
            return record
    raise ValueError("Unknown uploaded source ID")
