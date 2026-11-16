"""Convert configured source documents using Docling."""

from docling.datamodel.base_models import ConversionStatus
from docling.document_converter import DocumentConverter
from docling_core.types.doc.document import DoclingDocument

from trainly.config import FDA_DOCUMENTS, SourceDocument


def ingest_document(source_id: str) -> tuple[SourceDocument, DoclingDocument]:
    """Return the configured source metadata and its structured document."""
    source = FDA_DOCUMENTS[source_id]
    result = DocumentConverter().convert(source.url)
    if result.status != ConversionStatus.SUCCESS:
        raise RuntimeError(f"Conversion did not complete for {source.source_id}: {result.status}")
    return source, result.document
