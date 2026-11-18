"""Verify real cached FDA structure without parsing or fabricating source content."""

import hashlib
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest
from docling_core.types.doc.common.reference import RefItem
from docling_core.types.doc.document import DoclingDocument

from trainly.chunking import chunk_batch, chunk_document, create_chunker


@pytest.mark.integration
def test_two_adjacent_real_batches_keep_independent_chunks_and_correct_links() -> None:
    root = Path(os.getenv("TRAINLY_CHUNKING_CACHE", ".cache/trainly/parsed-three-batches-l5t9_2vj"))
    paths = sorted(root.glob("*/pages-*.json"))[:2]
    if len(paths) != 2:
        pytest.skip("Requires two adjacent real FDA batches starting at page 1")
    record = {"source_id": "fda-food-code-2026", "edition": "2026", "sha256": paths[0].parent.name}
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    chunker = create_chunker()
    first = chunk_batch(record, paths[0], chunker)
    second = chunk_batch(record, paths[1], chunker)
    independent = first + second

    with patch("trainly.chunking.chunk_batch", wraps=chunk_batch) as chunk_each_batch:
        linked = list(chunk_document(record, iter(paths), chunker))
    assert chunk_each_batch.call_count == 2
    assert [call.args for call in chunk_each_batch.call_args_list] == [
        (record, path, chunker) for path in paths
    ]
    relationships = {"chunk_order", "previous_chunk_id", "next_chunk_id"}
    assert [
        {key: value for key, value in chunk.items() if key not in relationships} for chunk in linked
    ] == independent
    assert len({chunk["chunk_id"] for chunk in linked}) == len(independent)
    assert [chunk["chunk_order"] for chunk in linked] == list(range(1, len(linked) + 1))
    assert linked[0]["previous_chunk_id"] is None
    assert linked[-1]["next_chunk_id"] is None
    for left, right in zip(linked, linked[1:], strict=False):
        assert left["next_chunk_id"] == right["chunk_id"]
        assert right["previous_chunk_id"] == left["chunk_id"]
    last_first, first_second = linked[len(first) - 1], linked[len(first)]
    assert last_first["chunk_id"] == first[-1]["chunk_id"]
    assert first_second["chunk_id"] == second[0]["chunk_id"]

    for path, batch in zip(paths, (first, second), strict=True):
        document = DoclingDocument.load_from_json(path)
        assert batch[0]["context_uncertain"] is True
        assert batch[-1]["context_uncertain"] is True
        for chunk in batch:
            pages = set()
            for ref in chunk["source_item_refs"]:
                item = RefItem(cref=ref).resolve(document)
                pages.update(prov.page_no for prov in item.prov)
            assert chunk["source_pages"] == sorted(pages)
            assert pages <= set(document.pages)
            assert chunk["source_id"] == record["source_id"]
            assert chunk["edition"] == record["edition"]
            assert chunk["pdf_sha256"] == record["sha256"]
            assert chunk["batch_file"] == f"{record['sha256']}/{path.name}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before[path]
    print(f"Independent counts: {len(first)} + {len(second)} = {len(linked)} linked chunks")
    print(f"Boundary: order {last_first['chunk_order']} -> {first_second['chunk_order']}")
    print(f"Next: {last_first['next_chunk_id']}; previous: {first_second['previous_chunk_id']}")


@pytest.mark.integration
def test_real_fda_section_continues_after_controlled_cache_cut(tmp_path: Path) -> None:
    root = Path(os.getenv("TRAINLY_CHUNKING_CACHE", ".cache/trainly/parsed-three-batches-l5t9_2vj"))
    sources = sorted(root.glob("*/pages-*.json"))
    if len(sources) != 3:
        pytest.skip("Requires the existing FDA pages 1–75 cached batches")
    document = DoclingDocument.load_from_json(sources[2])
    nodes = [ref.resolve(document) for ref in document.body.children]
    split = next(
        index
        for index, node in enumerate(nodes)
        if (
            pages := [p.page_no for item, _ in document.iterate_items(root=node) for p in item.prov]
        )
        and min(pages) == 53
    )
    left = document.extract_items_range(start=nodes[0], end=nodes[split - 1])
    right = document.extract_items_range(start=nodes[split], end=nodes[-1])
    # Keep the physical page windows from the original cached document.
    left.pages = {page: value for page, value in document.pages.items() if page <= 52}
    right.pages = {page: value for page, value in document.pages.items() if page >= 53}
    assert set(left.pages).isdisjoint(right.pages)

    def body_text(doc):
        return Counter(
            (item.text, tuple(prov.page_no for prov in item.prov))
            for item, _ in doc.iterate_items()
            if hasattr(item, "text")
        )

    assert body_text(document) == body_text(left) + body_text(right)
    directory = tmp_path / sources[2].parent.name
    directory.mkdir()
    left_path = directory / "pages-0051-0052.json"
    right_path = directory / "pages-0053-0075.json"
    left.save_as_json(left_path)
    right.save_as_json(right_path)
    record = {"source_id": "fda-food-code-2026", "edition": "2026", "sha256": directory.name}
    chunks = list(chunk_document(record, [*sources[:2], left_path, right_path], create_chunker()))
    before = [chunk for chunk in chunks if chunk["batch_file"].endswith(left_path.name)][-1]
    after = next(chunk for chunk in chunks if chunk["batch_file"].endswith(right_path.name))
    assert before["section_headings"] == ["2-102.11 Demonstration."]
    assert after["section_headings"] == []
    assert after["source_pages"] == [53]
    assert before["next_chunk_id"] == after["chunk_id"]
    assert after["previous_chunk_id"] == before["chunk_id"]
    assert before["context_uncertain"] is True
    assert after["context_uncertain"] is True
    assert "2-102.11 Demonstration." not in after["text"]
    assert all(chunk["chunk_order"] == index for index, chunk in enumerate(chunks, start=1))
