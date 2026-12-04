"""Technical fixtures test native structure without fabricating FDA requirements."""

import weakref
from pathlib import Path
from unittest.mock import patch

import pytest
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc.base import BoundingBox, Size
from docling_core.types.doc.document import DoclingDocument, ProvenanceItem
from docling_core.types.doc.labels import DocItemLabel
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from trainly.chunking import chunk_batch, chunk_document, create_chunker


@pytest.fixture(scope="module")
def chunker():
    # Exercise the real chunker with a tiny tokenizer that needs no model download.
    backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = HuggingFaceTokenizer(
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]"),
        max_tokens=500,
    )
    with patch("trainly.chunking.HuggingFaceTokenizer.from_pretrained", return_value=tokenizer):
        return create_chunker()


@pytest.fixture
def batches(tmp_path: Path):
    record = {"source_id": "technical", "edition": "test", "sha256": "a" * 64}
    directory = tmp_path / record["sha256"]
    directory.mkdir()
    paths = []
    for start in (1, 26, 51):
        document = DoclingDocument(name="Technical fixture")
        for page in range(start, start + 25):
            document.add_page(page_no=page, size=Size(width=100, height=100))
        prov = ProvenanceItem(
            page_no=start, bbox=BoundingBox(l=0, t=90, r=90, b=0), charspan=(0, 20)
        )
        if start == 1:
            document.add_heading("Technical parent", level=1, prov=prov)
            document.add_heading("Technical child", level=2, prov=prov)
        if start == 51:
            document.add_heading("Different section", level=1, prov=prov)
        document.add_text(
            label=DocItemLabel.TEXT, text=f"Technical body on page {start}.", prov=prov
        )
        path = directory / f"pages-{start:04d}-{start + 24:04d}.json"
        document.save_as_json(path)
        paths.append(path)
    return record, paths


def test_hierarchy_links_and_unverified_continuation(batches, chunker):
    record, paths = batches
    originals = [path.read_bytes() for path in paths]
    chunks = list(chunk_document(record, iter(paths), chunker))
    assert len(chunks) == 3
    assert [chunk["chunk_order"] for chunk in chunks] == [1, 2, 3]
    assert chunks[0]["previous_chunk_id"] is None
    assert chunks[-1]["next_chunk_id"] is None
    for left, right in zip(chunks, chunks[1:], strict=False):
        assert left["next_chunk_id"] == right["chunk_id"]
        assert right["previous_chunk_id"] == left["chunk_id"]
    assert chunks[0]["section_headings"] == ["Technical parent", "Technical child"]
    assert chunks[1]["section_headings"] == []
    assert chunks[1]["context_uncertain"] is True
    assert "Technical child" not in chunks[1]["text"]
    assert chunks[2]["section_headings"] == ["Different section"]
    for chunk in chunks:
        assert "heading_paths" not in chunk
        assert "preceding_heading_paths" not in chunk
        assert "boundary_uncertainties" not in chunk
    for chunk, page in zip(chunks, (1, 26, 51), strict=True):
        assert chunk["source_pages"] == [page]
        assert chunk["pdf_sha256"] == record["sha256"]
        assert chunk["source_item_refs"]
        assert chunk["text"].count(f"Technical body on page {page}.") == 1
    assert [path.read_bytes() for path in paths] == originals


@pytest.mark.parametrize("indices", [(1,), (0, 2), (0, 0), (1, 0)])
def test_nonconsecutive_or_partial_order_is_rejected(batches, chunker, indices):
    record, paths = batches
    with pytest.raises(ValueError, match="consecutive batches"):
        list(chunk_document(record, (paths[index] for index in indices), chunker))


def test_missing_parent_level_is_not_invented(batches, chunker):
    record, paths = batches
    document = DoclingDocument.load_from_json(paths[1])
    paragraph = document.texts[0]
    heading = document.add_heading("A level-two heading", level=2, prov=paragraph.prov[0])
    document.body.children.insert(0, document.body.children.pop())
    document.save_as_json(paths[1])
    chunks = list(chunk_document(record, paths[:2], chunker))
    continuation = chunks[-1]
    assert continuation["context_uncertain"] is True
    assert continuation["section_headings"] == [heading.text]


def test_only_one_docling_batch_is_alive(batches, chunker, monkeypatch):
    record, paths = batches
    original_loader = DoclingDocument.load_from_json
    references = []

    def load(path):
        assert all(reference() is None for reference in references)
        document = original_loader(path)
        references.append(weakref.ref(document))
        return document

    monkeypatch.setattr(DoclingDocument, "load_from_json", load)
    for _ in chunk_document(record, iter(paths), chunker):
        pass
    assert len(references) == 3
    assert all(reference() is None for reference in references)


def test_wrong_document_hash_rejected(batches, chunker):
    record, paths = batches
    with pytest.raises(ValueError, match="PDF hash"):
        chunk_batch({**record, "sha256": "b" * 64}, paths[0], chunker)


def test_explicit_earlier_parent_is_preserved_without_guessing(batches, chunker):
    record, paths = batches
    first = DoclingDocument.load_from_json(paths[0])
    second = DoclingDocument.load_from_json(paths[1])
    paragraph = second.texts[0]
    parent = second.add_heading("Technical parent", level=1, prov=first.texts[0].prov[0])
    child = second.add_heading("Explicit continuation heading", level=2, prov=paragraph.prov[0])
    second.body.children = [parent.get_ref(), child.get_ref(), paragraph.get_ref()]
    second.save_as_json(paths[1])
    chunks = list(chunk_document(record, paths[:2], chunker))
    continuation = chunks[-1]
    assert continuation["section_headings"] == ["Technical parent", child.text]
    assert continuation["source_pages"] == [26]
    assert continuation["context_uncertain"] is True


def test_interior_chunks_keep_native_headings_without_boundary_flags(batches, chunker):
    record, paths = batches
    document = DoclingDocument.load_from_json(paths[0])
    paragraph = document.texts[-1]
    paragraph.text = paragraph.orig = "Technical fixture text. " * 400
    document.save_as_json(paths[0])
    chunks = chunk_batch(record, paths[0], chunker)
    assert len(chunks) > 2
    assert chunks[0]["context_uncertain"] is True
    assert chunks[-1]["context_uncertain"] is True
    assert all(chunk["context_uncertain"] is False for chunk in chunks[1:-1])
    assert all(
        chunk["section_headings"] == ["Technical parent", "Technical child"] for chunk in chunks
    )
    assert sum(chunk["text"].count("Technical fixture text.") for chunk in chunks) == 400
    assert all(0 < chunk["token_count"] <= 500 for chunk in chunks)
