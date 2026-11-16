"""Use a blank technical PDF fixture, never fabricated FDA content."""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from trainly.config import FDA_DOCUMENTS
from trainly.ingestion import ingest_document
from trainly.versioning import record_version


@pytest.fixture
def pdf_bytes() -> bytes:
    return (Path(__file__).parent / "fixtures" / "blank.pdf").read_bytes()


@pytest.mark.parametrize("source_id", ["fda-food-code-2022", "fda-food-code-2026"])
@patch("trainly.ingestion.httpx.stream")
def test_download_preserves_metadata(stream: MagicMock, source_id: str, pdf_bytes: bytes) -> None:
    source = FDA_DOCUMENTS[source_id]
    stream.return_value.__enter__.return_value = httpx.Response(
        200, content=pdf_bytes, request=httpx.Request("GET", source.url)
    )
    metadata, content = ingest_document(source_id)
    assert metadata is source
    assert content == pdf_bytes
    stream.assert_called_once_with("GET", source.url, timeout=20, follow_redirects=True)


@pytest.mark.parametrize("status", [404, 500])
@patch("trainly.ingestion.httpx.stream")
def test_http_failures(stream: MagicMock, status: int) -> None:
    stream.return_value.__enter__.return_value = httpx.Response(
        status, request=httpx.Request("GET", FDA_DOCUMENTS["fda-food-code-2026"].url)
    )
    with pytest.raises(httpx.HTTPStatusError):
        ingest_document("fda-food-code-2026")


@patch("trainly.ingestion.httpx.stream")
def test_non_pdf_rejected(stream: MagicMock) -> None:
    stream.return_value.__enter__.return_value = httpx.Response(
        200, content=b"<html>Error</html>", request=httpx.Request("GET", "https://example.com")
    )
    with pytest.raises(ValueError, match="not a PDF"):
        ingest_document("fda-food-code-2026")


@patch("trainly.ingestion.httpx.stream")
@pytest.mark.parametrize("headroom", [-1, 0, 1])
def test_download_limit(
    stream: MagicMock, monkeypatch: pytest.MonkeyPatch, pdf_bytes: bytes, headroom: int
) -> None:
    monkeypatch.setattr("trainly.ingestion.MAX_PDF_SIZE", len(pdf_bytes) + headroom)
    stream.return_value.__enter__.return_value = httpx.Response(
        200,
        content=iter((pdf_bytes[:5], pdf_bytes[5:])),
        request=httpx.Request("GET", "https://example.com"),
    )
    if headroom < 0:
        with pytest.raises(ValueError, match="exceeds"):
            ingest_document("fda-food-code-2026")
    else:
        assert ingest_document("fda-food-code-2026")[1] == pdf_bytes


def test_follows_redirect_from_configured_source(pdf_bytes: bytes) -> None:
    source = FDA_DOCUMENTS["fda-food-code-2026"]
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if str(request.url) == source.url:
            return httpx.Response(302, headers={"Location": "/redirected.pdf"})
        return httpx.Response(200, content=pdf_bytes)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with patch("trainly.ingestion.httpx.stream", side_effect=client.stream):
            metadata, content = ingest_document(source.source_id)

    assert metadata is source
    assert content == pdf_bytes
    assert [str(request.url) for request in requests] == [
        source.url,
        "https://www.fda.gov/redirected.pdf",
    ]


@patch("trainly.ingestion.httpx.stream")
def test_unknown_source_never_downloaded(stream: MagicMock) -> None:
    with pytest.raises(KeyError):
        ingest_document("unknown")
    stream.assert_not_called()


def test_repeat_registration_preserves_record_and_timestamp(
    pdf_bytes: bytes, tmp_path: Path
) -> None:
    source = FDA_DOCUMENTS["fda-food-code-2026"]
    first = record_version(source, pdf_bytes, tmp_path)
    original_manifest = (tmp_path / "manifest.json").read_bytes()
    assert first["sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
    assert Path(first["local_path"]).read_bytes() == pdf_bytes
    assert record_version(source, pdf_bytes, tmp_path) == first
    assert (tmp_path / "manifest.json").read_bytes() == original_manifest
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_changed_content_retains_earlier_version(pdf_bytes: bytes, tmp_path: Path) -> None:
    source = FDA_DOCUMENTS["fda-food-code-2026"]
    first = record_version(source, pdf_bytes, tmp_path)
    changed = pdf_bytes + b"\n% technical fixture revision\n"
    second = record_version(source, changed, tmp_path)
    assert first["sha256"] != second["sha256"]
    assert Path(first["local_path"]).read_bytes() == pdf_bytes
    assert Path(second["local_path"]).read_bytes() == changed
    assert len(json.loads((tmp_path / "manifest.json").read_text())) == 2


def test_identical_bytes_share_storage_without_losing_source_identity(
    pdf_bytes: bytes, tmp_path: Path
) -> None:
    records = [record_version(source, pdf_bytes, tmp_path) for source in FDA_DOCUMENTS.values()]
    assert {record["source_id"] for record in records} == set(FDA_DOCUMENTS)
    assert len({record["local_path"] for record in records}) == 1
    assert len(json.loads((tmp_path / "manifest.json").read_text())) == 2


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("TRAINLY_RUN_INTEGRATION") != "1", reason="opt-in real download")
def test_official_fda_downloads_and_repeat_ingestion(tmp_path: Path) -> None:
    for source_id in FDA_DOCUMENTS:
        source, content = ingest_document(source_id)
        first = record_version(source, content, tmp_path)
        source, repeated_content = ingest_document(source_id)
        assert record_version(source, repeated_content, tmp_path) == first
    assert len(json.loads((tmp_path / "manifest.json").read_text())) == 2
    assert len(list(tmp_path.glob("*.pdf"))) == 2
