"""Use blank technical PDFs and native Docling fixtures, not FDA source content."""

import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pypdfium2 as pdfium
import pytest
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling_core.types.doc.base import BoundingBox, Size
from docling_core.types.doc.document import DoclingDocument, ProvenanceItem

from trainly import parsing


@pytest.fixture
def record(tmp_path: Path) -> dict[str, str]:
    path = tmp_path / "technical.pdf"
    with pdfium.PdfDocument.new() as pdf:
        for _ in range(52):
            pdf.new_page(100, 100).close()
        pdf.save(path)
    return {"local_path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def converter(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    factory = MagicMock()

    def convert(path: Path, page_range: tuple[int, int]) -> SimpleNamespace:
        document = DoclingDocument(name="Blank technical fixture")
        for page_no in range(page_range[0], page_range[1] + 1):
            document.add_page(page_no=page_no, size=Size(width=100, height=100))
        return SimpleNamespace(status=ConversionStatus.SUCCESS, document=document)

    factory.return_value.convert.side_effect = convert
    monkeypatch.setattr(parsing, "create_converter", factory)
    return factory


def test_batches_preserve_original_pages_and_reuse_converter(
    record: dict[str, str], converter: MagicMock, tmp_path: Path
) -> None:
    paths = list(parsing.parse_pdf(record, tmp_path / "parsed"))
    assert [c.kwargs["page_range"] for c in converter.return_value.convert.call_args_list] == [
        (1, 25),
        (26, 50),
        (51, 52),
    ]
    assert set(DoclingDocument.load_from_json(paths[1]).pages) == set(range(26, 51))
    assert len(paths) == 3
    assert not list((tmp_path / "parsed").rglob("*.tmp"))
    converter.assert_called_once()


def test_existing_cache_skips_conversion(
    record: dict[str, str], converter: MagicMock, tmp_path: Path
) -> None:
    paths = list(parsing.parse_pdf(record, tmp_path / "parsed"))
    converter.reset_mock()
    assert list(parsing.parse_pdf(record, tmp_path / "parsed")) == paths
    converter.assert_not_called()


def test_changed_hash_uses_separate_cache(
    record: dict[str, str], converter: MagicMock, tmp_path: Path
) -> None:
    original = list(parsing.parse_pdf(record, tmp_path / "parsed"))
    path = Path(record["local_path"])
    path.write_bytes(path.read_bytes() + b"\n% technical revision\n")
    changed = {**record, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    updated = list(parsing.parse_pdf(changed, tmp_path / "parsed"))
    assert set(original).isdisjoint(updated)
    assert all(path.exists() for path in original + updated)


@pytest.mark.parametrize("status", [ConversionStatus.FAILURE, ConversionStatus.PARTIAL_SUCCESS])
def test_failed_conversion_is_not_saved(
    record: dict[str, str], converter: MagicMock, tmp_path: Path, status: ConversionStatus
) -> None:
    converter.return_value.convert.side_effect = None
    converter.return_value.convert.return_value.status = status
    with pytest.raises(RuntimeError, match="Parsing failed"):
        list(parsing.parse_pdf(record, tmp_path / "parsed"))
    assert not list((tmp_path / "parsed").rglob("*.json"))


def test_wrong_page_numbers_are_rejected(
    record: dict[str, str], converter: MagicMock, tmp_path: Path
) -> None:
    converter.return_value.convert.side_effect = None
    converter.return_value.convert.return_value = SimpleNamespace(
        status=ConversionStatus.SUCCESS, document=DoclingDocument(name="Technical fixture")
    )
    with pytest.raises(RuntimeError, match="page numbers"):
        list(parsing.parse_pdf(record, tmp_path / "parsed"))


def test_missing_image_is_logged_without_discarding_figure(
    record: dict[str, str],
    converter: MagicMock,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    original_convert = converter.return_value.convert.side_effect

    def convert(path: Path, page_range: tuple[int, int]) -> SimpleNamespace:
        result = original_convert(path, page_range)
        result.document.add_picture(
            prov=ProvenanceItem(
                page_no=page_range[0], bbox=BoundingBox(l=0, t=90, r=90, b=0), charspan=(0, 0)
            )
        )
        return result

    converter.return_value.convert.side_effect = convert
    batches = parsing.parse_pdf(record, tmp_path / "parsed")
    path = next(batches)
    batches.close()
    assert len(DoclingDocument.load_from_json(path).pictures) == 1
    assert "Image unavailable" in caplog.text


def test_converter_settings() -> None:
    with patch("trainly.parsing.DocumentConverter") as factory:
        assert parsing.create_converter() is factory.return_value
    options = factory.call_args.kwargs["format_options"][InputFormat.PDF].pipeline_options
    assert options.do_ocr is False
    assert options.generate_page_images is False
    assert options.generate_picture_images is True
