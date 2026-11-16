"""Test orchestration without downloading or fabricating FDA content."""

from unittest.mock import MagicMock, patch

import pytest
from docling.datamodel.base_models import ConversionStatus
from docling_core.types.doc.document import DoclingDocument

from trainly.config import FDA_DOCUMENTS
from trainly.ingestion import ingest_document


@patch("trainly.ingestion.DocumentConverter")
def test_preserves_source_metadata_and_document(converter_class: MagicMock) -> None:
    document = MagicMock(spec=DoclingDocument)
    converter = converter_class.return_value
    converter.convert.return_value.status = ConversionStatus.SUCCESS
    converter.convert.return_value.document = document

    source, result = ingest_document("fda-food-code-2026")

    assert source == FDA_DOCUMENTS["fda-food-code-2026"]
    assert source.title == "FDA Food Code 2026"
    assert source.edition == "2026"
    assert result is document
    converter.convert.assert_called_once_with(source.url)


@patch("trainly.ingestion.DocumentConverter")
def test_unknown_source_does_not_start_conversion(converter_class: MagicMock) -> None:
    with pytest.raises(KeyError):
        ingest_document("unknown-source")
    converter_class.assert_not_called()


@patch("trainly.ingestion.DocumentConverter")
def test_conversion_error_is_not_hidden(converter_class: MagicMock) -> None:
    converter_class.return_value.convert.side_effect = RuntimeError("Conversion failed")
    with pytest.raises(RuntimeError, match="Conversion failed"):
        ingest_document("fda-food-code-2026")


@patch("trainly.ingestion.DocumentConverter")
def test_partial_conversion_is_rejected(converter_class: MagicMock) -> None:
    converter_class.return_value.convert.return_value.status = ConversionStatus.PARTIAL_SUCCESS
    with pytest.raises(RuntimeError, match="did not complete"):
        ingest_document("fda-food-code-2026")
