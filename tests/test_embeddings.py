"""Test embedding requests with technical text and mocked SDK responses."""

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APIConnectionError, OpenAI
from openai.types import CreateEmbeddingResponse

from trainly.embeddings import DIMENSIONS, MODEL, embed_chunks, load_chunks, save_embeddings


def response_for(count: int) -> CreateEmbeddingResponse:
    return CreateEmbeddingResponse(
        model=MODEL,
        object="list",
        data=[
            {"index": index, "object": "embedding", "embedding": [float(index)] * DIMENSIONS}
            for index in reversed(range(count))
        ],
        usage={"prompt_tokens": count * 5, "total_tokens": count * 5},
    )


@pytest.fixture
def chunks() -> list[dict[str, object]]:
    return [
        {
            "chunk_id": f"technical-{index}",
            "source_id": "technical-fixture",
            "edition": "test",
            "pdf_sha256": "a" * 64,
            "section_headings": ["Technical heading"],
            "source_pages": [index + 1],
            "text": f"Technical sample {index}.",
            "token_count": 5,
        }
        for index in range(3)
    ]


def test_batches_preserve_metadata_order_and_cache(
    chunks: list[dict[str, object]], tmp_path: Path
) -> None:
    client = MagicMock(spec=OpenAI)
    client.embeddings.create.side_effect = [response_for(2), response_for(1)]
    result = embed_chunks(chunks, client, tmp_path, batch_size=2)
    assert result["api_calls"] == 2
    assert result["total_tokens"] == result["prompt_tokens"] == 15
    assert result["dimensions"] == DIMENSIONS
    assert result["cache_hits"] == 0
    for original, embedded in zip(chunks, result["chunks"], strict=True):
        assert all(embedded[key] == value for key, value in original.items())
        assert len(embedded["embedding"]) == DIMENSIONS
    assert result["chunks"][0]["embedding"][0] == 0
    assert result["chunks"][1]["embedding"][0] == 1
    assert client.embeddings.create.call_args_list[0].kwargs == {
        "model": MODEL,
        "input": [chunk["text"] for chunk in chunks[:2]],
        "dimensions": DIMENSIONS,
    }
    client.reset_mock()
    repeated = embed_chunks(chunks, client, tmp_path)
    client.embeddings.create.assert_not_called()
    assert repeated["api_calls"] == repeated["total_tokens"] == 0
    assert repeated["cache_hits"] == 3
    assert repeated["chunks"] == result["chunks"]


def test_exact_text_hash_deduplicates_without_losing_chunk_identity(
    chunks: list[dict[str, object]], tmp_path: Path
) -> None:
    client = MagicMock(spec=OpenAI)
    client.embeddings.create.return_value = response_for(2)
    chunks[1]["text"] = chunks[0]["text"]
    result = embed_chunks(chunks, client, tmp_path)
    assert result["embedded_texts"] == 2
    assert len(result["chunks"]) == 3
    assert result["chunks"][0]["chunk_id"] != result["chunks"][1]["chunk_id"]
    digest = hashlib.sha256(str(chunks[0]["text"]).encode()).hexdigest()
    assert result["chunks"][0]["text_sha256"] == digest
    assert (tmp_path / MODEL / f"{digest}.json").exists()
    client.reset_mock()
    client.embeddings.create.return_value = response_for(1)
    chunks[0]["text"] = str(chunks[0]["text"]) + " "
    changed = embed_chunks(chunks, client, tmp_path)
    assert changed["embedded_texts"] == 1
    assert changed["cache_hits"] == 2


def test_missing_provenance_is_flagged(chunks: list[dict[str, object]], tmp_path: Path) -> None:
    client = MagicMock(spec=OpenAI)
    client.embeddings.create.return_value = response_for(3)
    chunks[0]["source_pages"] = []
    chunks[1]["source_pages"] = [None, 2]
    chunks[2]["missing_page_references"] = True
    result = embed_chunks(chunks, client, tmp_path)
    assert all(chunk["missing_page_references"] for chunk in result["chunks"])
    assert "section_continuity" not in result


@pytest.mark.parametrize("problem", ["dimensions", "indices"])
def test_bad_response_is_not_cached(
    chunks: list[dict[str, object]], tmp_path: Path, problem: str
) -> None:
    client = MagicMock(spec=OpenAI)
    response = response_for(3)
    if problem == "dimensions":
        response.data[0].embedding = [0.0]
    else:
        response.data[0].index = 0
    client.embeddings.create.return_value = response
    with pytest.raises(ValueError, match="Embedding response"):
        embed_chunks(chunks, client, tmp_path)
    assert not list(tmp_path.rglob("*.json"))


def test_api_error_propagates_without_caching(
    chunks: list[dict[str, object]], tmp_path: Path
) -> None:
    client = MagicMock(spec=OpenAI)
    client.embeddings.create.side_effect = APIConnectionError(
        request=httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    )
    with pytest.raises(APIConnectionError):
        embed_chunks(chunks, client, tmp_path)
    assert not list(tmp_path.rglob("*.json"))


def test_model_name_separates_caches(
    chunks: list[dict[str, object]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = MagicMock(spec=OpenAI)
    client.embeddings.create.return_value = response_for(3)
    embed_chunks(chunks, client, tmp_path)
    monkeypatch.setattr("trainly.embeddings.MODEL", "different-test-model")
    changed = embed_chunks(chunks, client, tmp_path)
    assert changed["embedded_texts"] == 3
    assert changed["cache_hits"] == 0
    assert len(list((tmp_path / "different-test-model").glob("*.json"))) == 3


def test_invalid_cache_is_reported(chunks: list[dict[str, object]], tmp_path: Path) -> None:
    digest = hashlib.sha256(str(chunks[0]["text"]).encode()).hexdigest()
    save_embeddings([0.0], tmp_path / MODEL / f"{digest}.json")
    client = MagicMock(spec=OpenAI)
    with pytest.raises(ValueError, match="Invalid cached embedding"):
        embed_chunks(chunks, client, tmp_path)
    client.embeddings.create.assert_not_called()


def test_file_roundtrip(chunks: list[dict[str, object]], tmp_path: Path) -> None:
    path = tmp_path / "nested" / "chunks.json"
    save_embeddings(chunks, path)
    assert load_chunks(path) == chunks
    assert not path.with_suffix(".tmp").exists()
    assert json.loads(path.read_text()) == chunks


def test_failed_later_batch_keeps_completed_cache(
    chunks: list[dict[str, object]], tmp_path: Path
) -> None:
    client = MagicMock(spec=OpenAI)
    error = APIConnectionError(
        request=httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    )
    client.embeddings.create.side_effect = [response_for(2), error]
    with pytest.raises(APIConnectionError):
        embed_chunks(chunks, client, tmp_path, batch_size=2)
    assert len(list(tmp_path.rglob("*.json"))) == 2

    client.embeddings.create.side_effect = None
    client.embeddings.create.return_value = response_for(1)
    result = embed_chunks(chunks, client, tmp_path)
    assert result["cache_hits"] == 2
    assert result["api_calls"] == result["embedded_texts"] == 1
