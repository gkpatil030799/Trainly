"""Evaluate approved retrieval cases against an existing, source-restricted index."""

import argparse
import asyncio
import json
import os
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any, Literal, Self, cast

from langchain_postgres import PGVectorStore
from psycopg import sql
from pydantic import ConfigDict, Field, model_validator

from trainly.database import connect_database
from trainly.embeddings import DIMENSIONS, MODEL
from trainly.retrieval import TABLE_NAME, create_engine, create_vector_store, retrieve_chunks
from trainly.tracing import trace_operation
from trainly.training_design import SourceVersion

DEFAULT_CASES = Path("tests/fixtures/dimensional_modeling_retrieval_cases.json")
DEFAULT_REPORT = Path(".cache/trainly/dimensional-modeling-retrieval-baseline.json")


class EvaluationCase(SourceVersion):
    """Read approved labels while retaining richer review notes in the input file."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    question: str = Field(min_length=1)
    candidate_relevant_chunk_ids: list[str] = Field(min_length=1)
    essential_chunk_ids: list[str] = Field(min_length=1)
    k: int = Field(strict=True, gt=0)
    review_status: Literal["human_reviewed"]

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if not self.question.strip():
            raise ValueError("Question must not be blank")
        for ids in (self.candidate_relevant_chunk_ids, self.essential_chunk_ids):
            if len(ids) != len(set(ids)) or any(not value.strip() for value in ids):
                raise ValueError("Chunk labels must be nonempty and unique")
        if not set(self.essential_chunk_ids) <= set(self.candidate_relevant_chunk_ids):
            raise ValueError("Essential evidence must be included in relevant labels")
        return self


def load_cases(path: Path) -> list[EvaluationCase]:
    cases = [EvaluationCase.model_validate(case) for case in json.loads(path.read_text())]
    if not cases or len({case.question.casefold().strip() for case in cases}) != len(cases):
        raise ValueError("Provide nonempty cases with distinct questions")
    return cases


def top_k_ids(ranked_ids: Sequence[str], k: int) -> Sequence[str]:
    """Keep original ranks, including duplicate slots; do not refill the cutoff."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("K must be a positive integer")
    return ranked_ids[:k]


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> float:
    relevant = set(relevant_ids)
    hits = set(top_k_ids(ranked_ids, k)) & relevant
    return len(hits) / len(relevant) if relevant else 0.0


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> float:
    """Use K as denominator, including when fewer than K results are available."""
    return len(set(top_k_ids(ranked_ids, k)) & set(relevant_ids)) / k


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> float:
    relevant = set(relevant_ids)
    for rank, chunk_id in enumerate(top_k_ids(ranked_ids, k), start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(reciprocal_ranks: Sequence[float]) -> float:
    """Average query reciprocal ranks, each measured within its supplied cutoff."""
    return mean(reciprocal_ranks) if reciprocal_ranks else 0.0


def source_version(case: EvaluationCase) -> dict[str, str]:
    return {key: getattr(case, key) for key in ("source_id", "edition", "pdf_sha256")}


def verify_indexed_labels(cases: Sequence[EvaluationCase], schema: str) -> None:
    """Check all labels in their exact indexed version before paid query embeddings."""
    with connect_database() as connection:
        connection.execute("BEGIN READ ONLY")
        for case in cases:
            rows = connection.execute(
                sql.SQL("""SELECT langchain_metadata->>'chunk_id' FROM {}
                    WHERE langchain_metadata->>'source_id' = %s
                      AND langchain_metadata->>'edition' = %s
                      AND langchain_metadata->>'pdf_sha256' = %s
                      AND langchain_metadata->>'embedding_model' = %s""").format(
                    sql.Identifier(schema, TABLE_NAME)
                ),
                (case.source_id, case.edition, case.pdf_sha256, MODEL),
            ).fetchall()
            missing = set(case.candidate_relevant_chunk_ids) - {row[0] for row in rows}
            if missing:
                raise ValueError(f"Labels missing from the exact indexed source version: {missing}")


def evaluate_case(case: EvaluationCase, store: PGVectorStore) -> dict[str, Any]:
    version = source_version(case)
    result: dict[str, Any] = {
        "question": case.question,
        **version,
        "k": case.k,
        "relevant_chunk_ids": case.candidate_relevant_chunk_ids,
        "essential_chunk_ids": case.essential_chunk_ids,
    }
    try:
        chunks = retrieve_chunks(case.question, store, top_k=case.k, source_versions=[version])
        if any(any(chunk.get(key) != value for key, value in version.items()) for chunk in chunks):
            raise ValueError("Retrieved chunk belongs to another source version")
        raw_ids = [chunk["chunk_id"] for chunk in chunks]
        if any(not isinstance(chunk_id, str) or not chunk_id.strip() for chunk_id in raw_ids):
            raise ValueError("Retrieved chunk has an invalid ID")
        ranked_ids = list(top_k_ids(cast(list[str], raw_ids), case.k))
        result.update(
            status="ok",
            ranked_chunk_ids=ranked_ids,
            recall_at_k=recall_at_k(ranked_ids, case.candidate_relevant_chunk_ids, case.k),
            precision_at_k=precision_at_k(ranked_ids, case.candidate_relevant_chunk_ids, case.k),
            reciprocal_rank=reciprocal_rank(ranked_ids, case.candidate_relevant_chunk_ids, case.k),
            essential_evidence_coverage_at_k=recall_at_k(
                ranked_ids, case.essential_chunk_ids, case.k
            ),
            missing_essential_chunk_ids=[
                chunk_id for chunk_id in case.essential_chunk_ids if chunk_id not in ranked_ids
            ],
        )
    except Exception as error:
        # Failed requests are distinct from successful searches returning zero matches.
        result.update(status="error", error_type=type(error).__name__, metrics=None)
    return result


def aggregate_by_cutoff(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    aggregates = []
    for k in sorted({result["k"] for result in results}):
        group = [result for result in results if result["k"] == k]
        successful = [result for result in group if result["status"] == "ok"]
        averages = {
            key: mean(result[key] for result in successful) if successful else None
            for key in ("recall_at_k", "precision_at_k", "essential_evidence_coverage_at_k")
        }
        aggregates.append(
            {
                "k": k,
                "case_count": len(group),
                "successful_case_count": len(successful),
                "failed_case_count": len(group) - len(successful),
                "macro_average": averages,
                "mrr_at_k": mean_reciprocal_rank(
                    [result["reciprocal_rank"] for result in successful]
                )
                if successful
                else None,
            }
        )
    return aggregates


@trace_operation("evaluation.retrieval")
def build_report(
    cases: Sequence[EvaluationCase], store: PGVectorStore, schema: str
) -> dict[str, Any]:
    now = datetime.now(UTC)
    results = [evaluate_case(case, store) for case in cases]
    versions = [source_version(case) for case in cases]
    return {
        "evaluation_date": now.date().isoformat(),
        "evaluated_at_utc": now.isoformat(),
        "source_versions": [v for i, v in enumerate(versions) if v not in versions[:i]],
        "retrieval_configuration": {
            "schema": schema,
            "table": TABLE_NAME,
            "embedding_model": MODEL,
            "dimensions": DIMENSIONS,
            "distance_strategy": "cosine",
            "source_version_filter": "exact source_id, edition, pdf_sha256 before top-K",
            "cutoff": "per-case k",
        },
        "metric_conventions": {
            "relevant": "All human-labeled essential and optional candidate chunk IDs",
            "precision_denominator": "K, even for short or empty retrieval results",
            "duplicates": "Count each matching ID once; duplicate slots retain their ranks",
            "reciprocal_rank": "Truncated at each case K; grouped mean is MRR@K",
            "empty_relevance": "Recall and reciprocal rank are zero; dataset requires labels",
            "aggregation": "Macro averages grouped by K; request failures excluded and counted",
            "essential_coverage": "Approved essential IDs only; not proof of complete answers",
        },
        "cases": results,
        "aggregates_by_cutoff": aggregate_by_cutoff(results),
    }


def save_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--schema", default=os.getenv("TRAINLY_VECTOR_SCHEMA"), required=False)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    arguments = parser.parse_args()
    if not arguments.schema:
        parser.error("Provide --schema or TRAINLY_VECTOR_SCHEMA")
    cases = load_cases(arguments.cases)
    verify_indexed_labels(cases, arguments.schema)
    engine = create_engine()
    try:
        report = build_report(
            cases, create_vector_store(engine, arguments.schema), arguments.schema
        )
        save_report(report, arguments.output)
    finally:
        asyncio.run(engine.close())
    print(f"Saved retrieval baseline to {arguments.output}")
    if any(case["status"] == "error" for case in report["cases"]):
        raise SystemExit("One or more retrievals failed; inspect the report")


if __name__ == "__main__":
    main()
