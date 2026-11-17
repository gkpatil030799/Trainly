"""Opt-in 25-page parsing of an existing local FDA document."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from docling_core.types.doc.document import DoclingDocument

from trainly.parsing import parse_pdf


@pytest.mark.integration
@pytest.mark.skipif("TRAINLY_PARSING_RECORD" not in os.environ, reason="local PDF record required")
def test_local_fda_sample_and_cache() -> None:
    record = json.loads(Path(os.environ["TRAINLY_PARSING_RECORD"]).read_text())
    directory = Path(os.environ.get("TRAINLY_PARSING_CACHE", ".cache/trainly/parsed"))
    batches = parse_pdf(record, directory)
    path = next(batches)
    batches.close()
    document = DoclingDocument.load_from_json(path)
    assert set(document.pages) == set(range(1, 26))
    assert document.texts and document.tables
    assert any(item.label == "section_header" for item in document.texts)
    assert all(
        prov.page_no in document.pages
        for item in [*document.texts, *document.tables, *document.pictures]
        for prov in item.prov
    )
    assert all(page.image is None for page in document.pages.values())
    with patch("trainly.parsing.create_converter", side_effect=AssertionError("Cache not reused")):
        batches = parse_pdf(record, directory)
        assert next(batches) == path
        batches.close()
