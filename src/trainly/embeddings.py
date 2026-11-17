"""Embed saved chunks and reuse vectors for identical text."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from openai import OpenAI
from openai.types import CreateEmbeddingResponse

MODEL = "text-embedding-3-small"
DIMENSIONS = 1536


def load_chunks(chunk_path: Path) -> list[dict[str, object]]:
    chunks: list[dict[str, object]] = json.loads(chunk_path.read_text(encoding="utf-8"))
    return chunks


def prepare_chunks(chunks: list[dict[str, object]]) -> list[dict[str, object]]:
    records = []
    for chunk in chunks:
        text = chunk["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Chunk text must be a nonempty string")
        pages = chunk.get("source_pages")
        records.append(
            {
                **chunk,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "missing_page_references": bool(chunk.get("missing_page_references"))
                or not isinstance(pages, list)
                or not pages
                or any(page is None for page in pages),
            }
        )
    return records


def load_cached_embeddings(
    text_hashes: Iterable[str], model_directory: Path
) -> dict[str, list[float]]:
    vectors = {}
    for text_hash in text_hashes:
        cache_path = model_directory / f"{text_hash}.json"
        if cache_path.exists():
            vector = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(vector, list) or len(vector) != DIMENSIONS:
                raise ValueError(f"Invalid cached embedding: {cache_path}")
            vectors[text_hash] = vector
    return vectors


def request_embeddings(texts: list[str], client: OpenAI) -> CreateEmbeddingResponse:
    response = client.embeddings.create(model=MODEL, input=texts, dimensions=DIMENSIONS)
    if sorted(item.index for item in response.data) != list(range(len(texts))):
        raise ValueError("Embedding response does not match the requested batch")
    if any(len(item.embedding) != DIMENSIONS for item in response.data):
        raise ValueError("Embedding response has unexpected dimensions")
    return response


def embed_batches(
    texts: dict[str, str],
    client: OpenAI,
    model_directory: Path,
    batch_size: int,
) -> tuple[dict[str, list[float]], dict[str, int]]:
    vectors = {}
    usage = {"api_calls": 0, "prompt_tokens": 0, "total_tokens": 0}
    text_hashes = list(texts)
    for start in range(0, len(text_hashes), batch_size):
        batch_hashes = text_hashes[start : start + batch_size]
        response = request_embeddings([texts[text_hash] for text_hash in batch_hashes], client)
        usage["api_calls"] += 1
        usage["prompt_tokens"] += response.usage.prompt_tokens
        usage["total_tokens"] += response.usage.total_tokens
        for item in response.data:
            text_hash = batch_hashes[item.index]
            vectors[text_hash] = item.embedding
            save_embeddings(item.embedding, model_directory / f"{text_hash}.json")
    return vectors, usage


def embed_chunks(
    chunks: list[dict[str, object]],
    client: OpenAI,
    cache_directory: Path = Path(".cache/trainly/embeddings"),
    batch_size: int = 10,
) -> dict[str, object]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    records = prepare_chunks(chunks)
    texts = {str(record["text_sha256"]): str(record["text"]) for record in records}
    model_directory = cache_directory / MODEL
    vectors = load_cached_embeddings(texts, model_directory)
    cache_hits = sum(str(record["text_sha256"]) in vectors for record in records)
    pending = {text_hash: text for text_hash, text in texts.items() if text_hash not in vectors}
    generated, usage = embed_batches(pending, client, model_directory, batch_size)
    vectors.update(generated)
    for record in records:
        record["embedding"] = vectors[str(record["text_sha256"])]
    return {
        "model": MODEL,
        "dimensions": DIMENSIONS,
        **usage,
        "cache_hits": cache_hits,
        "embedded_texts": len(pending),
        "chunks": records,
    }


def save_embeddings(data: object, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output_path)
