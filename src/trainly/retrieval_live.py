"""Opt-in live retrieval gate; no indexing, generation, judging, or replay inputs."""

import argparse
import asyncio
import json
import math
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from langchain_openai import OpenAIEmbeddings
from psycopg import sql

from trainly import config
from trainly import retrieval_regression as shared
from trainly.database import connect_database
from trainly.embeddings import DIMENSIONS, MODEL
from trainly.knowledge_base_documents import (
    _latest_source_version,
    list_documents_for_knowledge_base,
)
from trainly.retrieval import TABLE_NAME, create_engine, create_vector_store, retrieve_chunks
from trainly.retrieval_evaluation import save_report

MAX_QUERIES = sum(shared.DATASET_COUNTS.values())
REQUIRED_CONFIG = (
    "OPENAI_API_KEY",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "TRAINLY_VECTOR_SCHEMA",
    "TRAINLY_EVAL_CATALOG_JSON",
)


class LiveEvaluationError(shared.EvaluationError):
    """Only controlled messages from this boundary are safe to publish."""


def configuration() -> tuple[str, float | None]:
    if os.getenv("TRAINLY_LIVE_RETRIEVAL_ENABLED") != "true":
        raise LiveEvaluationError("Live retrieval is required but has not been enabled")
    missing = [key for key in REQUIRED_CONFIG if not os.getenv(key, "").strip()]
    if missing:
        raise LiveEvaluationError("Missing live evaluation configuration: " + ", ".join(missing))
    price = os.getenv("TRAINLY_QUERY_EMBEDDING_USD_PER_MILLION", "").strip()
    try:
        rate = float(price) if price else None
    except ValueError as error:
        raise LiveEvaluationError("Invalid embedding price configuration") from error
    if rate is not None and (not math.isfinite(rate) or rate <= 0):
        raise LiveEvaluationError("Embedding price must be a positive finite number")
    return os.environ["TRAINLY_VECTOR_SCHEMA"], rate


def validate_catalog(benchmark: shared.Benchmark, payload: str) -> None:
    """Read an operator-provisioned snapshot using the existing membership/version rules."""
    try:
        bundle = json.loads(payload)
        keys = {"knowledge_bases", "knowledge_base_documents", "documents"}
        if (
            not isinstance(bundle, dict)
            or set(bundle) != keys
            or any(not isinstance(bundle[k], list) for k in keys)
        ):
            raise ValueError("Invalid catalog snapshot")
        with TemporaryDirectory(prefix="trainly-evaluation-") as folder:
            root = Path(folder)
            for key in keys:
                (root / f"{key}.json").write_text(json.dumps(bundle[key]), encoding="utf-8")
            for dataset in benchmark.datasets:
                documents = list_documents_for_knowledge_base(
                    dataset.knowledge_base_id,
                    catalog_path=root / "knowledge_bases.json",
                    mapping_path=root / "knowledge_base_documents.json",
                    manifest_path=root / "documents.json",
                )
                sources = {_latest_source_version(d).model_dump_json() for d in documents}
                if sources != {v.model_dump_json() for v in dataset.source_versions}:
                    raise ValueError("Membership/version mismatch")
    except Exception as error:
        raise LiveEvaluationError(
            "Catalog identity, membership, or latest source versions are incompatible"
        ) from error


def preflight_index(
    benchmark: shared.Benchmark, schema: str
) -> dict[str, dict[str, dict[str, Any]]]:
    """All corpora and evidence must validate before the first embedding request."""
    indexed: dict[str, dict[str, dict[str, Any]]] = {}
    table = sql.Identifier(schema, TABLE_NAME)
    try:
        with connect_database() as connection:
            connection.execute("BEGIN READ ONLY")
            privileges = connection.execute(
                """SELECT current_setting('default_transaction_read_only') = 'on',
                    NOT (rolsuper OR rolcreaterole OR rolcreatedb OR rolreplication),
                    has_table_privilege(current_user, %s, 'SELECT'),
                    NOT has_table_privilege(current_user, %s,
                        'INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER'),
                    NOT has_schema_privilege(current_user, %s, 'CREATE')
                    FROM pg_roles WHERE rolname = current_user""",
                (table.as_string(), table.as_string(), schema),
            ).fetchone()
            if privileges is None or not all(value is True for value in privileges):
                raise LiveEvaluationError(
                    "Evaluation PostgreSQL role must be restricted and read-only"
                )
            for dataset in benchmark.datasets:
                versions = [v.model_dump() for v in dataset.source_versions]
                rows = connection.execute(
                    sql.SQL("""SELECT v.langchain_metadata, vector_dims(v.embedding),
                        length(btrim(v.content)) > 0
                        FROM {} AS v
                        WHERE v.langchain_metadata->>'embedding_model' = %s
                        AND (v.langchain_metadata->>'source_id',
                             v.langchain_metadata->>'edition',
                             v.langchain_metadata->>'pdf_sha256') IN (
                            SELECT source_id, edition, pdf_sha256
                            FROM jsonb_to_recordset(%s::jsonb)
                                AS s(source_id text, edition text, pdf_sha256 text)
                        )""").format(table),
                    (MODEL, json.dumps(versions)),
                ).fetchall()
                corpus: dict[str, dict[str, Any]] = {}
                seen_versions = set()
                allowed = {(v.source_id, v.edition, v.pdf_sha256) for v in dataset.source_versions}
                for raw_metadata, dimensions, nonempty in rows:
                    if not isinstance(raw_metadata, dict):
                        raise LiveEvaluationError("Indexed source metadata is invalid")
                    metadata = cast(dict[str, Any], raw_metadata)
                    identity = tuple(
                        metadata.get(k) for k in ("source_id", "edition", "pdf_sha256")
                    )
                    chunk_id = metadata.get("chunk_id")
                    if (
                        dimensions != DIMENSIONS
                        or nonempty is not True
                        or identity not in allowed
                        or metadata.get("embedding_model") != MODEL
                        or not isinstance(chunk_id, str)
                        or chunk_id in corpus
                    ):
                        raise LiveEvaluationError(
                            f"Incompatible indexed evidence: {dataset.dataset}"
                        )
                    corpus[chunk_id] = metadata
                    seen_versions.add(identity)
                if len(corpus) != dataset.chunk_count or seen_versions != allowed:
                    raise LiveEvaluationError(
                        f"Missing/incompatible indexed corpus: {dataset.dataset}"
                    )
                shared.validate_ids(list(corpus), {v.source_id for v in dataset.source_versions})
                required = {i for case in dataset.cases for i in case.candidate_relevant_chunk_ids}
                if not required <= corpus.keys():
                    raise LiveEvaluationError(
                        f"Indexed evidence labels are missing: {dataset.dataset}"
                    )
                indexed[dataset.dataset] = corpus
    except LiveEvaluationError:
        raise
    except Exception as error:
        raise LiveEvaluationError(f"Database preflight failed ({type(error).__name__})") from error
    return indexed


class EmbeddingBudget:
    """Preserve the SDK create interface while counting returned usage and limiting calls."""

    def __init__(self, client: Any, rate: float | None) -> None:
        self.client = client
        self.rate = rate
        self.api_calls = 0
        self.query_calls = 0
        self.tokens: list[int | None] = []

    def create(self, **kwargs: Any) -> Any:
        inputs = kwargs.get("input")
        if (
            isinstance(inputs, list)
            and inputs
            and isinstance(inputs[0], (str, list))
            and len(inputs) != 1
        ):
            raise LiveEvaluationError("Only one query embedding is allowed per request")
        if self.api_calls >= MAX_QUERIES or self.query_calls >= 1:
            raise LiveEvaluationError("Query embedding budget exceeded")
        self.api_calls += 1
        self.query_calls += 1
        self.tokens.append(None)
        response = self.client.create(**kwargs)
        usage = (
            response.get("usage")
            if isinstance(response, dict)
            else getattr(response, "usage", None)
        )
        tokens = (
            usage.get("prompt_tokens")
            if isinstance(usage, dict)
            else getattr(usage, "prompt_tokens", None)
        )
        self.tokens[-1] = tokens if type(tokens) is int and tokens >= 0 else None
        return response

    def usage(self) -> dict[str, Any]:
        tokens = (
            sum(cast(list[int], self.tokens)) if self.tokens and None not in self.tokens else None
        )
        return {
            "api_calls": self.api_calls,
            "input_tokens": tokens,
            "estimated_cost_usd": tokens * self.rate / 1_000_000
            if tokens is not None and self.rate is not None
            else None,
            "cost_basis": "Returned tokens times operator-configured price; not an invoice",
        }


def fresh_ranking(
    dataset: shared.BenchmarkDataset,
    case: shared.BenchmarkCase,
    store: Any,
    indexed: dict[str, dict[str, Any]],
    budget: EmbeddingBudget,
) -> list[str]:
    budget.query_calls = 0
    try:
        chunks = retrieve_chunks(
            case.query,
            store,
            source_versions=[v.model_dump() for v in dataset.source_versions],
        )
    except Exception as error:
        if isinstance(error, LiveEvaluationError):
            raise
        raise LiveEvaluationError(
            f"Retrieval execution failed: {dataset.dataset} {case.id} ({type(error).__name__})"
        ) from error
    if budget.query_calls != 1:
        raise LiveEvaluationError("Every evaluated query must use exactly one fresh embedding")
    if len(chunks) != config.DEFAULT_SEMANTIC_TOP_K:
        raise LiveEvaluationError("Production retrieval returned an incomplete ranking")
    ranked = []
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")
        if chunk_id not in indexed:
            raise LiveEvaluationError("Retrieved evidence is outside the validated corpus")
        expected = indexed[chunk_id]
        if any(
            chunk.get(k) != expected[k]
            for k in ("source_id", "edition", "pdf_sha256", "embedding_model")
        ):
            raise LiveEvaluationError("Retrieved source-version metadata is incompatible")
        text = chunk.get("text")
        if not isinstance(text, str) or not text.strip():
            raise LiveEvaluationError("Retrieved evidence is empty")
        similarity = chunk.get("similarity")
        if (
            isinstance(similarity, bool)
            or not isinstance(similarity, (int, float))
            or not math.isfinite(similarity)
        ):
            raise LiveEvaluationError("Retrieved similarity scores are invalid")
        ranked.append(chunk_id)
    return ranked


def run_live(benchmark_path: Path, baseline_path: Path, trigger: str) -> dict[str, Any]:
    started = time.perf_counter()
    report: dict[str, Any] = {
        "status": "failed",
        "errors": [],
        "mode": "live",
        "trigger_reason": trigger,
    }
    budget = None
    engine = None
    sdk = None
    benchmark = None
    completed: set[tuple[str, str]] = set()
    phase = "configuration"
    try:
        schema, rate = configuration()
        benchmark = shared.load_benchmark(benchmark_path)
        baseline = shared.load_baseline(benchmark_path, baseline_path)
        phase = "catalog preflight"
        validate_catalog(benchmark, os.environ["TRAINLY_EVAL_CATALOG_JSON"])
        phase = "database preflight"
        indexed = preflight_index(benchmark, schema)
        phase = "retrieval"
        engine = create_engine()
        store = create_vector_store(engine, schema)
        embeddings = cast(OpenAIEmbeddings, store.embeddings)
        if embeddings.model != MODEL or embeddings.dimensions != DIMENSIONS:
            raise LiveEvaluationError(
                "Production query embeddings are incompatible with the corpus"
            )
        traced = embeddings.client
        sdk = traced.client._client.with_options(max_retries=0, timeout=30)
        budget = EmbeddingBudget(sdk.embeddings, rate)
        traced.client = budget

        def ranking_for(dataset: shared.BenchmarkDataset, case: shared.BenchmarkCase) -> list[str]:
            ranked = fresh_ranking(dataset, case, store, indexed[dataset.dataset], budget)
            completed.add((dataset.dataset, case.id))
            return ranked

        report.update(shared.evaluate_cases(benchmark, baseline, ranking_for))
        if budget.api_calls != MAX_QUERIES:
            raise LiveEvaluationError("All 73 query embeddings must complete")
        report["scope"] = (
            "Fresh production retrieval with indexed source restrictions; no saved candidates."
        )
    except Exception as error:
        detail = str(error) if isinstance(error, shared.EvaluationError) else type(error).__name__
        report.update(status="failed", errors=[f"{phase}: {detail}"])
    finally:
        if engine is not None:
            try:
                asyncio.run(engine.close())
            except Exception:
                report.update(
                    status="failed", errors=[*report["errors"], "Database cleanup failed"]
                )
        if sdk is not None:
            try:
                sdk.close()
            except Exception:
                report.update(
                    status="failed", errors=[*report["errors"], "API client cleanup failed"]
                )
    report.update(
        mode="live",
        trigger_reason=trigger,
        duration_seconds=time.perf_counter() - started,
        usage=budget.usage()
        if budget
        else {
            "api_calls": 0,
            "input_tokens": None,
            "estimated_cost_usd": None,
        },
    )
    if benchmark is not None and len(completed) != MAX_QUERIES:
        report["uncompleted_queries"] = {
            dataset.dataset: [
                case.id for case in dataset.cases if (dataset.dataset, case.id) not in completed
            ]
            for dataset in benchmark.datasets
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=shared.BENCHMARK)
    parser.add_argument("--baseline", type=Path, default=shared.BASELINE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    report = run_live(
        args.benchmark,
        args.baseline,
        os.getenv("TRAINLY_RETRIEVAL_TRIGGER_REASON", "Explicit live evaluation invocation"),
    )
    summary = shared.markdown_summary(report)
    print(summary)
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(summary)
    if args.output:
        save_report(report, args.output)
    for warning in report.get("warnings", []):
        print(f"::warning::{warning}")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
