"""Download configured PDFs without parsing them."""

import httpx

from trainly.config import FDA_DOCUMENTS, MAX_PDF_SIZE, SourceDocument
from trainly.tracing import trace_operation


@trace_operation("source.download")
def ingest_document(source_id: str) -> tuple[SourceDocument, bytes]:
    source = FDA_DOCUMENTS[source_id]

    with httpx.stream("GET", source.url, timeout=20, follow_redirects=True) as response:
        response.raise_for_status()
        content = bytearray()
        for block in response.iter_bytes():
            if len(content) + len(block) > MAX_PDF_SIZE:
                raise ValueError("PDF exceeds the configured size limit")
            content.extend(block)

    if not content.startswith(b"%PDF-"):
        raise ValueError("Response is not a PDF")

    return source, bytes(content)
