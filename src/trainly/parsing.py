"""Parse stored PDFs in batches using Docling."""

import logging
from collections.abc import Iterator
from pathlib import Path

import pypdfium2 as pdfium
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.document import DoclingDocument

from trainly.tracing import trace_operation, update_training_trace, workflow_trace

logger = logging.getLogger(__name__)


def create_converter() -> DocumentConverter:
    options = PdfPipelineOptions(
        do_ocr=False,
        generate_page_images=False,
        generate_picture_images=True,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


@trace_operation("document.parse")
def parse_batch(
    pdf_path: Path,
    page_range: tuple[int, int],
    converter: DocumentConverter,
) -> DoclingDocument:
    result = converter.convert(pdf_path, page_range=page_range)

    if result.status != ConversionStatus.SUCCESS:
        raise RuntimeError(f"Parsing failed for PDF pages {page_range}")

    expected_pages = set(range(page_range[0], page_range[1] + 1))
    if set(result.document.pages) != expected_pages:
        raise RuntimeError("Parsed PDF page numbers do not match the batch")

    for picture in result.document.pictures:
        if picture.image is None:
            logger.warning("Image unavailable for figure %s", picture.self_ref)

    return result.document


def save_batch(document: DoclingDocument, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp")
    document.save_as_json(temporary)
    temporary.replace(output_path)


def parse_pdf(
    record: dict[str, str],
    directory: Path = Path(".cache/trainly/parsed"),
    batch_size: int = 25,
) -> Iterator[Path]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")

    pdf_path = Path(record["local_path"])
    output_directory = directory / record["sha256"]

    with pdfium.PdfDocument(pdf_path) as pdf:
        page_count = len(pdf)

    converter = None

    for start in range(1, page_count + 1, batch_size):
        end = min(start + batch_size - 1, page_count)
        output_path = output_directory / f"pages-{start:04d}-{end:04d}.json"

        with workflow_trace(
            "document.parse-batch",
            {
                "source_id": record.get("source_id"),
                "pdf_sha256": record["sha256"],
                "pages": [start, end],
            },
            metadata={"cache_hit": output_path.exists()},
        ) as (span, _):
            if not output_path.exists():
                if converter is None:
                    converter = create_converter()

                document = parse_batch(pdf_path, (start, end), converter)
                save_batch(document, output_path)
                del document
            update_training_trace(span, output={"parsed_path": str(output_path)})

        yield output_path
