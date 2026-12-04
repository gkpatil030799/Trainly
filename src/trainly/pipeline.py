"""Process configured URL sources and registered PDFs through the same pipeline."""

import argparse
import asyncio
import json
import logging
from collections.abc import Iterable, Iterator, Sequence
from itertools import batched
from pathlib import Path
from typing import cast

from langchain_postgres import PGEngine, PGVectorStore
from openai import OpenAI

from trainly.chunking import chunk_document, create_chunker
from trainly.config import FDA_DOCUMENTS, UPLOADED_SOURCES_DIRECTORY, SourceDocument
from trainly.database import connect_database
from trainly.embeddings import MODEL, embed_chunks
from trainly.ingestion import ingest_document
from trainly.parsing import parse_pdf
from trainly.retrieval import (
    TABLE_NAME,
    create_engine,
    create_vector_store,
    import_embeddings,
    initialize_vector_table,
)
from trainly.tracing import flush_traces, trace_operation
from trainly.uploaded_sources import get_uploaded_document
from trainly.versioning import record_version

logger = logging.getLogger(__name__)


def embed_document_chunks(
    chunks: Iterable[dict[str, object]],
    record: dict[str, str],
    client: OpenAI,
    embedding_directory: Path,
) -> Iterator[dict[str, object]]:
    """Yield bounded embedding batches with their source metadata attached."""
    for batch in batched(chunks, 50):
        result = embed_chunks(list(batch), client, cache_directory=embedding_directory)
        embedded = cast(list[dict[str, object]], result["chunks"])
        for chunk in embedded:
            chunk.update(
                title=record["title"],
                url=record["url"],
                registered_at=record["registered_at"],
                local_path=record["local_path"],
                embedding_model=MODEL,
            )
        yield result


def index_document_chunks(
    embedding_batches: Iterable[dict[str, object]], store: PGVectorStore
) -> dict[str, int]:
    """Upsert batches and report processed chunks, including existing rows on reruns."""
    totals = {
        "chunks_upserted": 0,
        "api_calls": 0,
        "embedded_texts": 0,
        "cache_hits": 0,
        "total_tokens": 0,
    }
    for result in embedding_batches:
        embedded = cast(list[dict[str, object]], result["chunks"])
        totals["chunks_upserted"] += len(import_embeddings(store, embedded))
        for key in ("api_calls", "embedded_texts", "cache_hits", "total_tokens"):
            totals[key] += cast(int, result[key])
    return totals


@trace_operation("document.process-url")
def process_document(
    source_id: str,
    store: PGVectorStore,
    client: OpenAI,
    *,
    document_directory: Path = Path(".cache/trainly/documents"),
    parsed_directory: Path = Path(".cache/trainly/parsed"),
    embedding_directory: Path = Path(".cache/trainly/embeddings"),
) -> dict[str, object]:
    """Coordinate the existing processing stages for one configured document."""
    logger.info("Processing source %s", source_id)
    source, content = ingest_document(source_id)
    record = record_version(source, content, directory=document_directory)
    del content
    return process_registered_document(
        record,
        store,
        client,
        parsed_directory=parsed_directory,
        embedding_directory=embedding_directory,
    )


@trace_operation("document.process-upload")
def process_uploaded_document(
    source_id: str,
    store: PGVectorStore,
    client: OpenAI,
    *,
    uploaded_directory: Path = UPLOADED_SOURCES_DIRECTORY,
    document_directory: Path = Path(".cache/trainly/documents"),
    parsed_directory: Path = Path(".cache/trainly/parsed"),
    embedding_directory: Path = Path(".cache/trainly/embeddings"),
) -> dict[str, object]:
    """Process a registered upload without downloading or replacing its source identity."""
    registration = get_uploaded_document(source_id, directory=uploaded_directory)
    try:
        content = Path(registration["local_path"]).read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Registered PDF is missing for source {source_id}") from error
    # The upload registry does not supply an edition or original source URL.
    source = SourceDocument(source_id, registration["original_filename"], edition="", url="")
    record = record_version(source, content, directory=document_directory)
    del content
    return process_registered_document(
        record,
        store,
        client,
        parsed_directory=parsed_directory,
        embedding_directory=embedding_directory,
    )


@trace_operation("document.process")
def process_registered_document(
    record: dict[str, str],
    store: PGVectorStore,
    client: OpenAI,
    *,
    parsed_directory: Path = Path(".cache/trainly/parsed"),
    embedding_directory: Path = Path(".cache/trainly/embeddings"),
) -> dict[str, object]:
    """Reuse parsing caches and stream chunk embeddings into the selected vector store."""

    # Finish parsing before embedding so the converter is no longer retained.
    batch_paths = list(parse_pdf(record, directory=parsed_directory, batch_size=25))
    chunks = chunk_document(record, batch_paths, create_chunker())
    embeddings = embed_document_chunks(chunks, record, client, embedding_directory)
    totals = index_document_chunks(embeddings, store)

    return {
        "source_id": record["source_id"],
        "pdf_sha256": record["sha256"],
        "parsed_batches": len(batch_paths),
        **totals,
    }


def setup_vector_store(engine: PGEngine, schema_name: str) -> PGVectorStore:
    """Open the selected LangChain table, creating it only in an existing schema."""
    with connect_database() as connection:
        exists = connection.execute(
            """SELECT
               EXISTS (SELECT 1 FROM information_schema.schemata WHERE schema_name = %s),
               EXISTS (SELECT 1 FROM information_schema.tables
                       WHERE table_schema = %s AND table_name = %s)""",
            (schema_name, schema_name, TABLE_NAME),
        ).fetchone()
    if exists is None or not exists[0]:
        raise ValueError(f"PostgreSQL schema does not exist or is inaccessible: {schema_name}")
    if not exists[1]:
        initialize_vector_table(engine, schema_name)
    logger.info("Using LangChain vector table %s.%s", schema_name, TABLE_NAME)
    return create_vector_store(engine, schema_name)


@trace_operation("ingestion.pipeline")
def run_pipeline(
    source_id: str | None = None,
    *,
    schema_name: str,
    document_directory: Path = Path(".cache/trainly/documents"),
    parsed_directory: Path = Path(".cache/trainly/parsed"),
    embedding_directory: Path = Path(".cache/trainly/embeddings"),
) -> list[dict[str, object]]:
    """Run one source, or all configured sources sequentially, stopping on failure."""
    source_ids = [source_id] if source_id is not None else list(FDA_DOCUMENTS)
    if source_id is not None and source_id not in FDA_DOCUMENTS:
        raise ValueError(f"Unknown configured source: {source_id}")

    engine = create_engine()
    try:
        store = setup_vector_store(engine, schema_name)
        results = []
        with OpenAI() as client:
            for configured_id in source_ids:
                results.append(
                    process_document(
                        configured_id,
                        store,
                        client,
                        document_directory=document_directory,
                        parsed_directory=parsed_directory,
                        embedding_directory=embedding_directory,
                    )
                )
        return results
    finally:
        asyncio.run(engine.close())


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_id", nargs="?", help="Omit to process all configured documents")
    parser.add_argument("--schema", required=True, help="Explicit target PostgreSQL schema")
    parser.add_argument("--document-directory", type=Path, default=Path(".cache/trainly/documents"))
    parser.add_argument("--parsed-directory", type=Path, default=Path(".cache/trainly/parsed"))
    parser.add_argument(
        "--embedding-directory", type=Path, default=Path(".cache/trainly/embeddings")
    )
    return parser.parse_args(argv)


def main() -> None:
    arguments = parse_arguments()
    logging.basicConfig(level=logging.INFO)
    results = run_pipeline(
        arguments.source_id,
        schema_name=arguments.schema,
        document_directory=arguments.document_directory,
        parsed_directory=arguments.parsed_directory,
        embedding_directory=arguments.embedding_directory,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    try:
        main()
    finally:
        flush_traces()
