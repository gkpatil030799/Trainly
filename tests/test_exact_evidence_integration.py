"""Read-only checks against the existing FDA index; no model or embedding API calls."""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from psycopg import sql

from trainly.adaptation import check_screen_grounding
from trainly.database import connect_database
from trainly.retrieval import (
    chunk_vector_id,
    create_engine,
    create_vector_store,
    retrieve_cited_chunks,
)
from trainly.training_design import TrainingPlan
from trainly.training_validation import citation_key, source_citation

pytestmark = [pytest.mark.integration, pytest.mark.database]


def index_snapshot(schema_name):
    with connect_database() as connection:
        connection.execute("SET TRANSACTION READ ONLY")
        return connection.execute(
            sql.SQL(
                "SELECT count(*), "
                "md5(string_agg(md5(to_jsonb(t)::text), '' ORDER BY langchain_id)) "
                "FROM {}.trainly_vectors t"
            ).format(sql.Identifier(schema_name))
        ).fetchone()


@pytest.fixture(scope="module")
def fda_index():
    if os.getenv("TRAINLY_RUN_EXACT_EVIDENCE_DATABASE") != "1":
        pytest.skip("Set TRAINLY_RUN_EXACT_EVIDENCE_DATABASE=1 and existing index credentials")
    folder = Path(__file__).resolve().parents[1] / ".cache/trainly/training-feedback"
    if not (folder / "plan.json").exists() or not (folder / "audit.json").exists():
        pytest.skip("The existing local FDA draft and evidence audit are required")
    schema_name = os.environ["TRAINLY_VECTOR_SCHEMA"]
    plan = TrainingPlan.model_validate_json((folder / "plan.json").read_text())
    audit = json.loads((folder / "audit.json").read_text())
    evidence = {citation_key(source_citation(chunk)): chunk for chunk in audit["evidence"]}
    before = index_snapshot(schema_name)
    service = MagicMock(spec=Embeddings)
    service.embed_query.side_effect = AssertionError("Exact lookup must not embed a query")
    service.embed_documents.side_effect = AssertionError("Existing vectors must be preserved")
    engine = create_engine()
    try:
        store = create_vector_store(engine, schema_name, service)
        yield store, plan.modules[0].slides[1], evidence
    finally:
        asyncio.run(engine.close())
        assert index_snapshot(schema_name) == before
        service.embed_query.assert_not_called()
        service.embed_documents.assert_not_called()


def test_existing_fda_ids_return_exact_text_and_page_references(fda_index):
    store, screen, evidence = fda_index
    ids = [chunk_vector_id(citation.model_dump()) for citation in screen.citations]
    assert {document.id for document in store.get_by_ids(ids)} == set(ids)

    chunks = retrieve_cited_chunks(screen.citations, store)

    assert len(chunks) == len(screen.citations)
    for citation, chunk in zip(screen.citations, chunks, strict=True):
        assert citation_key(source_citation(chunk)) == citation_key(citation)
        assert chunk["text"] == evidence[citation_key(citation)]["text"]
        assert chunk["source_pages"] == citation.source_pages


@pytest.mark.parametrize("change", [{"edition": "2022"}, {"chunk_id": "missing-test-reference"}])
def test_wrong_edition_or_missing_chunk_cannot_substitute_evidence(fda_index, change):
    store, screen, _ = fda_index
    citation = screen.citations[0].model_copy(update=change)
    with pytest.raises(ValueError):
        retrieve_cited_chunks([citation], store)


@pytest.mark.skipif(
    os.getenv("TRAINLY_RUN_LIVE_GROUNDING") != "1", reason="Opt-in paid grounding regression"
)
@pytest.mark.parametrize("case", ["valid", "changed_limit_and_missing_condition"])
def test_grounding_applies_relevant_source_scope_without_weakening_checks(fda_index, case):
    store, original, _ = fda_index
    folder = Path(__file__).resolve().parents[1] / ".cache/trainly/automatic-adaptation-live"
    before_path = folder / "before-scope-fix.json"
    if not before_path.exists():
        pytest.skip("The saved real false-rejection example is required")
    previous = json.loads(before_path.read_text())
    points = (
        previous["proposal"]["key_teaching_points"]
        if case == "valid"
        else [
            original.key_teaching_points[0].replace("2 hours", "3 hours"),
            "TCS food shall be cooled within 4 hours to 41°F or less.",
        ]
    )
    candidate = original.model_copy(deep=True, update={"key_teaching_points": points})
    chunks = retrieve_cited_chunks(original.citations, store)
    evidence = {citation_key(source_citation(chunk)): chunk for chunk in chunks}
    model = ChatOpenAI(
        model="gpt-5.2",
        reasoning_effort=os.getenv("TRAINLY_ADAPTATION_REASONING_EFFORT") or None,
        timeout=90,
        max_retries=0,
    )
    with get_usage_metadata_callback() as usage:
        review = check_screen_grounding(candidate, evidence, model)
    (folder / f"grounding-regression-{case}.json").write_text(
        json.dumps(
            {
                "case": case,
                "review": review.model_dump(),
                "usage": usage.usage_metadata,
                "candidate_points": points,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    assert len(review.points) == 2
    if case == "valid":
        assert all(
            p.supported and p.evidence_sufficient and not p.missing_conditions
            for p in review.points
        )
    else:
        assert all(
            not p.supported or not p.evidence_sufficient or p.missing_conditions
            for p in review.points
        )
