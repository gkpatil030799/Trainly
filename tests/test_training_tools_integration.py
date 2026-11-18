"""Verify public LangChain metadata filtering without LLM or embedding API calls."""

import asyncio
import os
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from langchain_core.embeddings import Embeddings
from psycopg import sql

from trainly.database import connect_database
from trainly.embeddings import DIMENSIONS, MODEL
from trainly.retrieval import (
    create_engine,
    create_vector_store,
    import_embeddings,
    initialize_vector_table,
)
from trainly.training_design import SourceVersion
from trainly.training_tools import create_retrieval_tool


@pytest.mark.integration
@pytest.mark.database
def test_selected_pairs_are_filtered_before_top_k_and_keep_citations():
    if os.getenv("TRAINLY_RUN_TRAINING_DATABASE") != "1":
        pytest.skip("Set TRAINLY_RUN_TRAINING_DATABASE=1 and database credentials")
    selected = [
        SourceVersion(source_id="technical-a", edition="revision-a", pdf_sha256="a" * 64),
        SourceVersion(source_id="technical-b", edition="revision-b", pdf_sha256="b" * 64),
    ]
    identities = [
        selected[0],
        selected[1],
        SourceVersion(source_id="technical-a", edition="revision-a", pdf_sha256="b" * 64),
        SourceVersion(source_id="technical-b", edition="revision-b", pdf_sha256="a" * 64),
    ]
    records = []
    for index, identity in enumerate(identities):
        records.append(
            {
                **identity.model_dump(),
                "chunk_id": "shared-technical-chunk",
                "title": "Technical fixture, not regulatory content",
                "text": f"Technical evidence {index}.",
                "source_pages": [index + 1],
                "section_headings": ["Technical heading"],
                "source_item_refs": ["#/texts/0"],
                "batch_file": "technical/batch.json",
                "context_uncertain": True,
                "missing_page_references": False,
                "embedding_model": MODEL,
                # Unselected records are closer, exposing any incorrect post-Top-K filtering.
                "embedding": ([0.5, 0.5] if index < 2 else [1.0, 0.0]) + [0.0] * (DIMENSIONS - 2),
            }
        )
    service = MagicMock(spec=Embeddings)
    service.aembed_query.return_value = [1.0] + [0.0] * (DIMENSIONS - 1)
    service.embed_documents.side_effect = AssertionError("Reuse supplied vectors")
    service.aembed_documents.side_effect = AssertionError("Reuse supplied vectors")
    schema = "trainly_training_test_" + uuid4().hex
    with connect_database() as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    engine = create_engine()
    try:
        initialize_vector_table(engine, schema)
        store = create_vector_store(engine, schema, service)
        import_embeddings(store, records)
        search = create_retrieval_tool(store, selected)
        matches = search.invoke({"query": "Technical question?", "top_k": 2})
        assert len(matches) == 2
        assert {(row["source_id"], row["pdf_sha256"]) for row in matches} == {
            (source.source_id, source.pdf_sha256) for source in selected
        }
        originals = {(row["source_id"], row["pdf_sha256"]): row for row in records}
        for match in matches:
            original = originals[match["source_id"], match["pdf_sha256"]]
            assert all(match[key] == value for key, value in original.items() if key != "embedding")
        wrong_edition = SourceVersion(
            source_id="technical-a", edition="revision-b", pdf_sha256="a" * 64
        )
        assert (
            create_retrieval_tool(store, [wrong_edition]).invoke({"query": "Technical question?"})
            == []
        )
        both_versions = create_retrieval_tool(store, [identities[0], identities[2]])
        assert {
            row["pdf_sha256"] for row in both_versions.invoke({"query": "Technical question?"})
        } == {
            "a" * 64,
            "b" * 64,
        }
        service.embed_documents.assert_not_called()
        service.aembed_documents.assert_not_called()
        print(
            "Verified exact pairs before Top-K, multiple versions, edition isolation and citations."
        )
    finally:
        asyncio.run(engine.close())
        with connect_database() as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
