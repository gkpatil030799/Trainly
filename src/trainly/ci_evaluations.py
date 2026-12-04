"""Run existing AI evaluators as opt-in CI gates; never supply unapproved thresholds."""

import argparse
import asyncio
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI

from trainly.retrieval import create_engine, create_vector_store
from trainly.retrieval_evaluation import (
    DEFAULT_CASES as RETRIEVAL_CASES,
)
from trainly.retrieval_evaluation import (
    build_report,
    load_cases,
    save_report,
    verify_indexed_labels,
)
from trainly.training_agent import design_training
from trainly.training_design import TrainingRequest
from trainly.training_evaluation import (
    DEFAULT_CASES as TRAINING_CASES,
)
from trainly.training_evaluation import ExecutionTrace, audit_fingerprint, evaluate_audit
from trainly.training_judge import (
    SemanticJudgments,
    judge_inputs,
    judge_training,
    validate_judgments,
)

# User-selected provisional test cutoffs; live grounding still requires human calibration.
THRESHOLDS: dict[str, float | None] = {
    "recall_at_5": 0.50,
    "essential_coverage_at_5": 0.75,
    "grounding_pass_rate": 0.95,
}
THRESHOLD_APPROVAL: str | None = "User-selected test cutoffs, 2026-12-03; provisional"
GROUNDING_CALIBRATION: str | None = None


def rate(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Missing or invalid {name}")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid {name}: expected a finite fraction between zero and one")
    return float(value)


def require_minimum(value: object, minimum: object, name: str) -> None:
    if rate(value, name) < rate(minimum, f"{name} threshold"):
        raise ValueError(f"{name} is below its approved threshold")


def approved_thresholds() -> dict[str, float]:
    if not (THRESHOLD_APPROVAL or "").strip() or not (GROUNDING_CALIBRATION or "").strip():
        raise ValueError("Human threshold approval and grounding calibration are required")
    return {name: rate(value, f"{name} threshold") for name, value in THRESHOLDS.items()}


def check_retrieval(
    report: dict[str, Any], questions: list[str], thresholds: dict[str, float]
) -> None:
    rows = report["cases"]
    if (
        not questions
        or len(rows) != len(questions)
        or sorted(r["question"] for r in rows) != sorted(questions)
    ):
        raise ValueError("Retrieval results do not cover every approved case")
    for row in rows:
        if row["status"] != "ok" or row["k"] != 5:
            raise ValueError("Every retrieval case must complete successfully at K=5")
        for key in (
            "recall_at_k",
            "precision_at_k",
            "reciprocal_rank",
            "essential_evidence_coverage_at_k",
        ):
            rate(row[key], key)
    aggregates = report["aggregates_by_cutoff"]
    if len(aggregates) != 1:
        raise ValueError("Expected exactly one retrieval cutoff")
    aggregate = aggregates[0]
    if (
        aggregate["k"] != 5
        or aggregate["case_count"] != len(questions)
        or aggregate["successful_case_count"] != len(questions)
        or aggregate["failed_case_count"] != 0
    ):
        raise ValueError("Incomplete retrieval aggregate")
    metrics = aggregate["macro_average"]
    require_minimum(metrics["recall_at_k"], thresholds["recall_at_5"], "Recall@5")
    require_minimum(
        metrics["essential_evidence_coverage_at_k"],
        thresholds["essential_coverage_at_5"],
        "Essential coverage@5",
    )
    rate(metrics["precision_at_k"], "Precision@5")
    rate(aggregate["mrr_at_k"], "MRR@5")


def check_training(report: dict[str, Any]) -> None:
    citations = report["citation_integrity"]
    if (
        citations["total_applicable_teaching_points"] <= 0
        or citations["invalid_citation_count"] != 0
        or citations["missing_citation_slide_count"] != 0
        or rate(citations["citation_level_integrity_rate"], "citation integrity") != 1
    ):
        raise ValueError("Invalid or missing training citations")
    tools = report["retrieval_tool_metrics"]
    if (
        tools["status"] != "observed"
        or tools["within_six_call_limit"] is not True
        or type(tools["retrieval_calls"]) is not int
        or not 0 <= tools["retrieval_calls"] <= 6
    ):
        raise ValueError("A complete execution trace within the six-call limit is required")
    if tools["unanswered_tool_call_ids"] or tools["unstarted_tool_call_ids"]:
        raise ValueError("Retrieval execution trace is incomplete")


def grounding_metrics(
    case: dict[str, Any], audit: dict[str, Any], report: dict[str, Any]
) -> dict[str, Any]:
    if report["case_id"] != case["case_id"] or report["audit_sha256"] != audit_fingerprint(audit):
        raise ValueError("Judge report belongs to another case or audit")
    if report["source_versions"] != audit["request"]["selected_sources"]:
        raise ValueError("Judge source versions differ from the generated audit")
    judgments = SemanticJudgments.model_validate(report["judgments"])
    validate_judgments(judgments, judge_inputs(case, audit))
    counts = Counter(p.decision for p in judgments.grounding)
    factual = len(judgments.grounding) - counts["not_applicable"]
    if factual == 0:
        raise ValueError("Grounding pass rate is unassessable without factual points")
    objectives = Counter(o.decision for o in judgments.completeness)
    return {
        "case_id": case["case_id"],
        "supported_points": counts["supported"],
        "factual_points": factual,
        "grounding_counts": dict(counts),
        "grounding_pass_rate": counts["supported"] / factual,
        "objective_completeness": {
            "counts": dict(objectives),
            "total": len(judgments.completeness),
            "fully_covered_fraction": objectives["covered"] / len(judgments.completeness),
            "decision_origin": "llm_judge; separate from human completeness and not a gate",
        },
    }


def load_training_cases() -> list[dict[str, Any]]:
    dataset = json.loads(TRAINING_CASES.read_text())
    cases: list[dict[str, Any]] = dataset["cases"]
    if dataset["review_status"] != "human_reviewed" or not cases:
        raise ValueError("Nonempty human-approved training cases are required")
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Training case IDs must be distinct")
    for case in cases:
        if case["review_status"] != "human_reviewed":
            raise ValueError("Every training case must be human-approved")
        TrainingRequest.model_validate(case["request"])
    return cases


def evaluation_model(stage: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv(f"TRAINLY_{stage}_MODEL", "gpt-5.4-mini"),
        reasoning_effort=os.getenv(f"TRAINLY_{stage}_REASONING_EFFORT", "low"),
        use_responses_api=os.getenv("TRAINLY_USE_RESPONSES_API", "true").lower() == "true",
    )


def run_gates(output: Path, thresholds: dict[str, float], summary: dict[str, Any]) -> None:
    # Preserve approved labels, but measure every case at this gate's fixed cutoff.
    cases = [case.model_copy(update={"k": 5}) for case in load_cases(RETRIEVAL_CASES)]
    training_cases = load_training_cases()
    required = (
        "OPENAI_API_KEY",
        "POSTGRES_HOST",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "TRAINLY_VECTOR_SCHEMA",
    )
    if any(not os.getenv(name) for name in required):
        raise ValueError("Evaluation API/database configuration is missing")
    schema = os.environ["TRAINLY_VECTOR_SCHEMA"]
    summary["active_gate"] = "retrieval"
    verify_indexed_labels(cases, schema)
    engine = create_engine()
    try:
        store = create_vector_store(engine, schema)
        retrieval = build_report(cases, store, schema)
        save_report(retrieval, output / "retrieval.json")
        check_retrieval(retrieval, [case.question for case in cases], thresholds)
        summary["retrieval"] = "passed"
        summary["active_gate"] = "training_validation"
        model = evaluation_model("TRAINING")
        audits = []
        for index, case in enumerate(training_cases, start=1):
            folder = output / f"case-{index}"
            audit_path, trace_path = folder / "audit.json", folder / "trace.json"
            design_training(
                TrainingRequest.model_validate(case["request"]),
                store,
                model,
                audit_path=audit_path,
                trace_path=trace_path,
            )
            audit = json.loads(audit_path.read_text())
            trace = ExecutionTrace.model_validate_json(trace_path.read_text())
            validation = evaluate_audit(case, audit, trace=trace)
            save_report(validation, folder / "validation.json")
            check_training(validation)
            audits.append((case, audit, folder))
        summary["training_validation"] = "passed"
        summary["active_gate"] = "factual_grounding"
        judge_model = evaluation_model("JUDGE")
        metrics = []
        for case, audit, folder in audits:
            report = judge_training(case, audit, judge_model, output_path=folder / "judge.json")
            metrics.append(grounding_metrics(case, audit, report))
        summary["semantic_metrics"] = metrics
        if len(metrics) != len(training_cases) or not metrics:
            raise ValueError("Missing semantic evaluation results")
        score = sum(m["supported_points"] for m in metrics) / sum(
            m["factual_points"] for m in metrics
        )
        summary["grounding_pass_rate"] = score
        require_minimum(score, thresholds["grounding_pass_rate"], "Grounding pass rate")
        summary["factual_grounding"] = "passed"
    finally:
        asyncio.run(engine.close())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/ai-evaluations"))
    args = parser.parse_args()
    summary: dict[str, Any] = {
        "status": "failed",
        "retrieval": "not_run",
        "training_validation": "not_run",
        "factual_grounding": "not_run",
        "active_gate": "configuration",
    }
    created = False
    try:
        # Reusing old output could make failed or interrupted runs look complete.
        args.output.mkdir(parents=True, exist_ok=False)
        created = True
        thresholds = approved_thresholds()
        summary.update(
            thresholds=thresholds,
            threshold_approval=THRESHOLD_APPROVAL,
            grounding_calibration=GROUNDING_CALIBRATION,
        )
        run_gates(args.output, thresholds, summary)
        if any(
            summary[gate] != "passed"
            for gate in ("retrieval", "training_validation", "factual_grounding")
        ):
            raise ValueError("All three evaluation gates must have complete passing results")
        summary["status"] = "passed"
        summary["active_gate"] = None
    except Exception as error:
        # Provider exceptions may include partial secrets: do not print their messages.
        summary["error_type"] = type(error).__name__
        active = summary.get("active_gate")
        if active in ("retrieval", "training_validation", "factual_grounding"):
            summary[active] = "failed"
        print(
            "AI evaluation failed or is unconfigured; inspect the reports and calibration settings."
        )
        raise SystemExit(1) from None
    finally:
        if created:
            save_report(summary, args.output / "summary.json")


if __name__ == "__main__":
    main()
