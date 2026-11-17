"""Chunk cached Docling batches without downloading or parsing PDFs."""

import json
from pathlib import Path
from typing import cast

from docling_core.transforms.chunker.doc_chunk import DocChunk
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc.document import DoclingDocument

TOKENIZER = "bert-base-uncased"
MAX_TOKENS = 500


def create_chunker() -> HybridChunker:
    tokenizer = HuggingFaceTokenizer.from_pretrained(TOKENIZER, max_tokens=MAX_TOKENS)
    return HybridChunker(tokenizer=tokenizer, merge_peers=True, repeat_table_header=True)


def chunk_batch(
    record: dict[str, str], batch_path: Path, chunker: HybridChunker
) -> list[dict[str, object]]:
    document = DoclingDocument.load_from_json(batch_path)
    if batch_path.parent.name != record["sha256"]:
        raise ValueError("Batch path does not match the registered PDF hash")
    if not document.pages:
        raise ValueError("Parsed batch has no PDF page references")
    chunks: list[dict[str, object]] = []

    for native_chunk in chunker.chunk(dl_doc=document):
        chunk = cast(DocChunk, native_chunk)
        pages: set[int] = set()
        for item in chunk.meta.doc_items:
            pages.update(prov.page_no for prov in item.prov)
        text = chunker.contextualize(chunk)
        chunks.append(
            {
                "chunk_id": f"{record['source_id']}:{batch_path.stem}:{len(chunks) + 1}",
                "source_id": record["source_id"],
                "edition": record["edition"],
                "pdf_sha256": record["sha256"],
                "batch_file": f"{record['sha256']}/{batch_path.name}",
                "text": text,
                "section_headings": chunk.meta.headings or [],
                "source_pages": sorted(pages),
                "missing_page_references": any(not item.prov for item in chunk.meta.doc_items),
                "token_count": chunker.tokenizer.count_tokens(text),
            }
        )

    if not chunks:
        raise ValueError("Batch produced no text chunks; inspect the parsed JSON")
    return chunks


def save_chunks(chunks: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
