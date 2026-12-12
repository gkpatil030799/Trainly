"""Shared application settings and configured source documents."""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_SEMANTIC_TOP_K = 12
DEFAULT_CONTINUATION_TOP_K = 5

MAX_PDF_SIZE = 25 * 1024 * 1024
KNOWLEDGE_BASE_CATALOG_PATH = Path(".cache/trainly/knowledge_bases.json")
KNOWLEDGE_BASE_DOCUMENTS_PATH = Path(".cache/trainly/knowledge_base_documents.json")
DOCUMENT_MANIFEST_PATH = Path(".cache/trainly/documents/manifest.json")
UPLOADED_SOURCES_DIRECTORY = Path(".cache/trainly/uploaded_sources")


@dataclass(frozen=True)
class SourceDocument:
    source_id: str
    title: str
    edition: str
    url: str


FDA_DOCUMENTS = {
    "fda-food-code-2022": SourceDocument(
        source_id="fda-food-code-2022",
        title="FDA Food Code 2022",
        edition="2022",
        url="https://www.fda.gov/media/164194/download",
    ),
    "fda-food-code-2026": SourceDocument(
        source_id="fda-food-code-2026",
        title="FDA Food Code 2026",
        edition="2026",
        url="https://www.fda.gov/media/194741/download",
    ),
}
