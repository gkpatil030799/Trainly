"""Replay frozen candidates through production fusion, without retrieval or providers."""

import argparse
import hashlib
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean
from typing import Any, Literal

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, StrictFloat

from trainly import config, hybrid_retrieval
from trainly.embeddings import MODEL
from trainly.retrieval_evaluation import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    save_report,
)
from trainly.training_design import SourceVersion

FIXTURES = Path("tests/fixtures")
BENCHMARK = FIXTURES / "retrieval_benchmark_v2.json"
REPLAY = FIXTURES / "retrieval_replay_v2.json"
BASELINE = FIXTURES / "retrieval_baseline_v2.json"
DATASET_COUNTS = {"penguin": 20, "apple": 23, "fist": 30}
METRICS = {
    "recall_at_12": "Recall@12",
    "precision_at_12": "Precision@12",
    "essential_evidence_coverage_at_12": "Essential coverage@12",
    "complete_evidence_rate": "Complete evidence rate",
    "mrr_at_12": "MRR@12",
}
DatasetName = Literal["penguin", "apple", "fist"]


class EvaluationError(ValueError):
    """Controlled evaluation diagnostics, safe for public CI summaries."""


class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    any_of_complete_sets: list[list[str]] = Field(min_length=1)


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    candidate_relevant_chunk_ids: list[str] = Field(min_length=1)
    essential_chunk_ids: list[str] = Field(min_length=1)
    requirements: list[Requirement] = Field(min_length=1)


class BenchmarkDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: DatasetName
    knowledge_base_id: str = Field(min_length=1)
    chunk_count: int = Field(strict=True, gt=0)
    source_versions: list[SourceVersion] = Field(min_length=1)
    cases: list[BenchmarkCase] = Field(min_length=1)


class Benchmark(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal["trainly-retrieval-73-v2"]
    review_status: Literal["pending_human_review", "human_reviewed"]
    k: int = Field(strict=True, gt=0)
    embedding_model: str
    document_scope: str
    datasets: list[BenchmarkDataset] = Field(min_length=1)


class ReplayCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: DatasetName
    id: str = Field(min_length=1)
    query_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    semantic: list[str] = Field(min_length=1)
    bm25: list[str] = Field(min_length=1)


class Replay(BaseModel):
    model_config = ConfigDict(extra="forbid")
    benchmark_version: str
    benchmark_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cases: list[ReplayCase] = Field(min_length=1)


class Baseline(BaseModel):
    model_config = ConfigDict(extra="forbid")
    benchmark_version: str
    benchmark_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metrics: dict[str, dict[str, StrictFloat]]


def validate_ids(ids: Sequence[str], sources: set[str]) -> None:
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Chunk IDs must be nonempty and unique")
    if any(
        i != i.strip() or i.partition(":")[0] not in sources or not i.partition(":")[2] for i in ids
    ):
        raise ValueError("Chunk IDs must belong to their dataset source scope")


def validate_metrics(metrics: dict[str, float]) -> None:
    if set(metrics) != set(METRICS) or any(
        isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1
        for value in metrics.values()
    ):
        raise ValueError("Every metric must be a finite fraction between zero and one")


def load_benchmark(benchmark_path: Path = BENCHMARK) -> Benchmark:
    benchmark = Benchmark.model_validate_json(benchmark_path.read_bytes())
    if benchmark.k != config.DEFAULT_SEMANTIC_TOP_K or benchmark.k != 12:
        raise ValueError("The benchmark requires the production Top-12 cutoff")
    if benchmark.embedding_model != MODEL:
        raise ValueError("The benchmark embedding model differs from production")
    if len(benchmark.datasets) != len(DATASET_COUNTS) or {
        d.dataset for d in benchmark.datasets
    } != set(DATASET_COUNTS):
        raise ValueError("Expected all three distinct benchmark datasets")
    for dataset in benchmark.datasets:
        expected = {f"R{i:02d}" for i in range(1, DATASET_COUNTS[dataset.dataset] + 1)}
        if len(dataset.cases) != len(expected) or {c.id for c in dataset.cases} != expected:
            raise ValueError(f"Missing or duplicate benchmark cases: {dataset.dataset}")
        sources = {v.source_id for v in dataset.source_versions}
        if len(sources) != len(dataset.source_versions):
            raise ValueError("Source versions must be distinct")
        for case in dataset.cases:
            if not case.query.strip():
                raise ValueError("Benchmark queries must not be blank")
            validate_ids(case.candidate_relevant_chunk_ids, sources)
            validate_ids(case.essential_chunk_ids, sources)
            relevant = set(case.candidate_relevant_chunk_ids)
            if not set(case.essential_chunk_ids) <= relevant:
                raise ValueError("Essential chunk IDs must be relevant")
            for requirement in case.requirements:
                for alternative in requirement.any_of_complete_sets:
                    validate_ids(alternative, sources)
                    if not set(alternative) <= relevant:
                        raise ValueError("Alternative evidence must be relevant")
    return benchmark


def load_baseline(
    benchmark_path: Path = BENCHMARK, baseline_path: Path = BASELINE
) -> dict[str, dict[str, float]]:
    baseline = Baseline.model_validate_json(baseline_path.read_bytes())
    if (
        baseline.benchmark_version != "trainly-retrieval-73-v2"
        or baseline.benchmark_sha256 != hashlib.sha256(benchmark_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Frozen baseline identity does not match benchmark v2")
    if set(baseline.metrics) != {*DATASET_COUNTS, "overall"}:
        raise ValueError("Frozen v2 baselines are required for every dataset and overall")
    for metrics in baseline.metrics.values():
        validate_metrics(metrics)
    return baseline.metrics


def load_fixtures(benchmark_path: Path, replay_path: Path) -> tuple[Benchmark, Replay]:
    benchmark = load_benchmark(benchmark_path)
    replay = Replay.model_validate_json(replay_path.read_bytes())
    if (
        replay.benchmark_version != benchmark.version
        or replay.benchmark_sha256 != hashlib.sha256(benchmark_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Replay identity does not match benchmark v2")
    labels = {
        (dataset.dataset, case.id): (case, {v.source_id for v in dataset.source_versions})
        for dataset in benchmark.datasets
        for case in dataset.cases
    }
    keys = {(c.dataset, c.id) for c in replay.cases}
    if len(replay.cases) != sum(DATASET_COUNTS.values()) or keys != labels.keys():
        raise ValueError("Replay must contain exactly the same 73 distinct cases")
    for saved in replay.cases:
        case, sources = labels[saved.dataset, saved.id]
        if saved.query_sha256 != hashlib.sha256(case.query.encode()).hexdigest():
            raise ValueError(
                f"Saved candidates belong to another query: {saved.dataset} {saved.id}"
            )
        for ranking in (saved.semantic, saved.bm25):
            validate_ids(ranking, sources)
            if len(ranking) != config.HYBRID_CANDIDATES:
                raise ValueError("Saved candidate count differs from production")
    return benchmark, replay


def replay_candidates(query: str, saved: ReplayCase) -> list[str]:
    def documents(ids: list[str]) -> list[Document]:
        return [Document(id=i, page_content="", metadata={"chunk_id": i}) for i in ids]

    fused = hybrid_retrieval._fuse(query, documents(saved.semantic), documents(saved.bm25))
    ranked = [d.metadata["chunk_id"] for d in fused[: config.DEFAULT_SEMANTIC_TOP_K]]
    if len(ranked) != 12 or len(set(ranked)) != 12:
        raise ValueError("Production fusion did not return 12 unique chunks")
    if not set(ranked) <= set(saved.semantic + saved.bm25):
        raise ValueError("Production fusion returned evidence outside its candidates")
    return ranked


def score_case(case: BenchmarkCase, ranked: list[str]) -> dict[str, float]:
    retrieved = set(ranked[:12])
    satisfied = [
        any(set(alternative) <= retrieved for alternative in requirement.any_of_complete_sets)
        for requirement in case.requirements
    ]
    return {
        "recall_at_12": recall_at_k(ranked, case.candidate_relevant_chunk_ids, 12),
        "precision_at_12": precision_at_k(ranked, case.candidate_relevant_chunk_ids, 12),
        "essential_evidence_coverage_at_12": mean(satisfied),
        "complete_evidence_rate": float(all(satisfied)),
        "mrr_at_12": reciprocal_rank(ranked, case.candidate_relevant_chunk_ids, 12),
    }


def aggregate_cases(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    metrics = {}
    for dataset in (*DATASET_COUNTS, "overall"):
        selected = [r["metrics"] for r in rows if dataset == "overall" or r["dataset"] == dataset]
        metrics[dataset] = {
            key: mean_reciprocal_rank([r[key] for r in selected])
            if key == "mrr_at_12"
            else mean(r[key] for r in selected)
            for key in METRICS
        }
    return metrics


def threshold_failures(overall: dict[str, float]) -> list[str]:
    validate_metrics(overall)
    thresholds = config.OFFLINE_RETRIEVAL_THRESHOLDS
    required = {"recall_at_12", "essential_evidence_coverage_at_12", "complete_evidence_rate"}
    if set(thresholds) != required or any(
        isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1
        for value in thresholds.values()
    ):
        raise ValueError("All three blocking thresholds must be valid fractions")
    return [
        f"{METRICS[key]} {overall[key]:.2%} is below {minimum:.2%}"
        for key, minimum in thresholds.items()
        if overall[key] < minimum
    ]


def baseline_warnings(
    metrics: dict[str, dict[str, float]], baseline: dict[str, dict[str, float]]
) -> list[str]:
    return [
        f"{dataset} {METRICS[key]} decreased: "
        f"{baseline[dataset][key]:.2%} -> {metrics[dataset][key]:.2%}"
        for dataset in DATASET_COUNTS
        for key in METRICS
        if metrics[dataset][key] < baseline[dataset][key] - 1e-12
    ]


def evaluate_cases(
    benchmark: Benchmark,
    baseline: dict[str, dict[str, float]],
    ranking_for: Callable[[BenchmarkDataset, BenchmarkCase], list[str]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for dataset in benchmark.datasets:
        for case in dataset.cases:
            try:
                ranked = ranking_for(dataset, case)
                if len(ranked) != benchmark.k or len(set(ranked)) != benchmark.k:
                    raise ValueError("Expected exactly 12 unique retrieved chunks")
                validate_ids(ranked, {v.source_id for v in dataset.source_versions})
                case_metrics = score_case(case, ranked)
                validate_metrics(case_metrics)
            except Exception as error:
                # Provider/SQL exceptions can contain credentials or full source contents.
                detail = str(error) if isinstance(error, EvaluationError) else type(error).__name__
                raise EvaluationError(
                    f"Evaluation failed: {dataset.dataset} {case.id} ({detail})"
                ) from error
            rows.append(
                {
                    "dataset": dataset.dataset,
                    "id": case.id,
                    "metrics": case_metrics,
                    "ranked_chunk_ids": ranked,
                }
            )
    if len(rows) != sum(DATASET_COUNTS.values()):
        raise ValueError("All 73 evaluations must complete")
    metrics = aggregate_cases(rows)
    errors = threshold_failures(metrics["overall"])
    return {
        "status": "failed" if errors else "passed",
        "benchmark_version": benchmark.version,
        "review_status": benchmark.review_status,
        "production_configuration": {
            "candidate_count": config.HYBRID_CANDIDATES,
            "weights": config.HYBRID_WEIGHTS,
            "rrf_c": config.HYBRID_RRF_C,
            "top_k": config.DEFAULT_SEMANTIC_TOP_K,
        },
        "case_count": len(rows),
        "metrics": metrics,
        "thresholds": config.OFFLINE_RETRIEVAL_THRESHOLDS,
        "errors": errors,
        "baseline": baseline,
        "warnings": baseline_warnings(metrics, baseline),
        "cases": rows,
        "incomplete_cases": {
            dataset: [
                r["id"]
                for r in rows
                if r["dataset"] == dataset and not r["metrics"]["complete_evidence_rate"]
            ]
            for dataset in DATASET_COUNTS
        },
    }


def evaluate(benchmark_path: Path = BENCHMARK, replay_path: Path = REPLAY) -> dict[str, Any]:
    benchmark, replay = load_fixtures(benchmark_path, replay_path)
    saved = {(c.dataset, c.id): c for c in replay.cases}
    report = evaluate_cases(
        benchmark,
        load_baseline(benchmark_path),
        lambda dataset, case: replay_candidates(case.query, saved[dataset.dataset, case.id]),
    )
    report["scope"] = (
        "Frozen candidates replayed through production fusion; no live retrieval or AI calls."
    )
    return report


def markdown_summary(report: dict[str, Any]) -> str:
    title = (
        "Live retrieval quality gate"
        if report.get("mode") == "live"
        else "Offline retrieval regression gate"
    )
    lines = [f"## {title}", "", f"**{report['status'].upper()}**", ""]
    if "trigger_reason" in report:
        lines += [f"Trigger: {report['trigger_reason']}", ""]
    if "metrics" in report:
        lines += [
            f"{report['case_count']}/73 cases; labels: `{report['review_status']}`.",
            report["scope"],
            "Metrics include change from the frozen v2 baseline in percentage points.",
            "",
            "| Dataset | " + " | ".join(METRICS.values()) + " |",
            "|---|" + "---:|" * len(METRICS),
        ]
        for dataset, metrics in report["metrics"].items():
            lines.append(
                f"| {dataset} | "
                + " | ".join(
                    f"{metrics[k]:.2%} "
                    f"({100 * (metrics[k] - report['baseline'][dataset][k]):+.2f}pp)"
                    for k in METRICS
                )
                + " |"
            )
        lines += ["", "Blocking thresholds (overall):"]
        for key, minimum in report["thresholds"].items():
            outcome = "PASS" if report["metrics"]["overall"][key] >= minimum else "FAIL"
            lines.append(f"- {METRICS[key]} >= {minimum:.0%}: **{outcome}**")
        lines += [
            "",
            "Precision@12 and MRR@12 are monitoring only.",
            "",
            "Incomplete question IDs:",
        ]
        for dataset, ids in report["incomplete_cases"].items():
            lines.append(f"- {dataset}: {', '.join(ids) or 'none'}")
    lines.extend(f"\nError: {error}" for error in report["errors"])
    lines.extend(f"\nWarning: {warning}" for warning in report.get("warnings", []))
    if "uncompleted_queries" in report:
        lines += ["", "Queries without successful retrieval results:"]
        for dataset, ids in report["uncompleted_queries"].items():
            lines.append(f"- {dataset}: {', '.join(ids) or 'none'}")
    if "usage" in report:
        usage = report["usage"]
        cost = usage["estimated_cost_usd"]
        lines += [
            "",
            f"Embedding API attempts: {usage['api_calls']}/{sum(DATASET_COUNTS.values())}; "
            f"input tokens: {usage['input_tokens']}; "
            f"estimated cost: {'unavailable' if cost is None else f'${cost:.8f}'}.",
            f"Duration: {report['duration_seconds']:.2f}s.",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--replay", type=Path, default=REPLAY)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path, default=os.getenv("GITHUB_STEP_SUMMARY"))
    args = parser.parse_args()
    # This standalone process never exports telemetry, even when a developer has keys set.
    os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    try:
        report = evaluate(args.benchmark, args.replay)
    except Exception as error:
        report = {"status": "failed", "errors": [f"{type(error).__name__}: {error}"]}
    summary = markdown_summary(report)
    print(summary)
    if args.output:
        save_report(report, args.output)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as stream:
            stream.write(summary)
    for warning in report.get("warnings", []):
        print(f"::warning::{warning}")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
