"""Download configured PDFs without parsing them."""

import httpx

from trainly.config import FDA_DOCUMENTS, SourceDocument


def ingest_document(source_id: str) -> tuple[SourceDocument, bytes]:
    source = FDA_DOCUMENTS[source_id]

    with httpx.stream("GET", source.url, timeout=20, follow_redirects=False) as response:
        response.raise_for_status()
        content = bytearray()
        for block in response.iter_bytes():
            if len(content) + len(block) > 25 * 1024 * 1024:
                raise ValueError("PDF exceeds 25 MB")
            content.extend(block)

    if not content.startswith(b"%PDF-"):
        raise ValueError("Response is not a PDF")

    return source, bytes(content)
