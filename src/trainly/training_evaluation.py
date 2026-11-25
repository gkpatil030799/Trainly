"""Offline citation checks, human completeness reviews, and retrieval trace summaries.

Evaluate one matching audit with --case-id, --audit, and --output. Optionally emit
an unfilled --review-template, then supply the human-completed file with
--human-review. Point IDs index final_plan using zero-based module:slide:point
positions; they may differ from pre-finalization verifier point IDs.
An optional --trace file contains audit_sha256, complete, and native
langchain_core.messages.messages_to_dict output in messages. The fingerprint is
SHA-256 of canonical audit JSON, as returned by audit_fingerprint().
"""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)
from langchain_core.outputs import ChatGeneration, LLMResult
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from trainly.retrieval_evaluation import save_report
from trainly.training_design import SourceCitation, Text, TrainingPlan, TrainingRequest
from trainly.training_revision import save_training_audit
from trainly.training_validation import citation_key, source_citation

DEFAULT_CASES = Path("tests/fixtures/dimensional_modeling_training_agent_cases.json")
AuditHash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
EvidenceKey = tuple[str, str, str, str]


class ObjectiveReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective_id: Text
    decision: Literal["covered", "partially_covered", "missing", "unassessable"]
    point_ids: list[Text] = Field(default_factory=list)
    citations: list[SourceCitation] = Field(default_factory=list)
    justification: Text


class HumanReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: Text
    audit_sha256: AuditHash
    reviewer: Text
    decisions: list[ObjectiveReview]


class ExecutionTrace(BaseModel):
    """Native messages_to_dict output, with explicit full/partial capture provenance."""

    model_config = ConfigDict(extra="forbid")

    audit_sha256: AuditHash
    complete: bool = Field(strict=True)
    messages: list[dict[str, Any]]
    started_tool_call_ids: list[Text] | None = None
    tool_errors: list[dict[str, str]] = Field(default_factory=list)


class RetrievalTraceCapture(BaseCallbackHandler):
    """Observe native model/tool callbacks without intercepting tool execution."""

    def __init__(self) -> None:
        self.messages: list[BaseMessage] = []
        self.started: dict[UUID, str] = {}
        self.errors: list[dict[str, str]] = []
        self.finished = False

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                if isinstance(generation, ChatGeneration) and isinstance(
                    generation.message, AIMessage
                ):
                    message = generation.message
                    if any(
                        call["name"] == "retrieve_training_evidence" for call in message.tool_calls
                    ):
                        self.messages.append(message.model_copy(deep=True))

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        call_id = kwargs.get("tool_call_id")
        if serialized and serialized.get("name") == "retrieve_training_evidence" and call_id:
            self.started[run_id] = call_id

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        if run_id in self.started and isinstance(output, ToolMessage):
            self.messages.append(output.model_copy(deep=True))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        if run_id in self.started:
            self.errors.append(
                {"tool_call_id": self.started[run_id], "error_type": type(error).__name__}
            )

    def finish(self, messages: Any) -> None:
        if isinstance(messages, list) and all(isinstance(m, BaseMessage) for m in messages):
            # Returned graph state is authoritative on successful completion.
            self.messages = [m.model_copy(deep=True) for m in messages]
            self.finished = True

    def trace(self, audit: dict[str, Any]) -> ExecutionTrace:
        requested = {
            call["id"]
            for m in self.messages
            if isinstance(m, AIMessage)
            for call in m.tool_calls
            if call["name"] == "retrieve_training_evidence"
        }
        answered = {m.tool_call_id for m in self.messages if isinstance(m, ToolMessage)}
        failed = {e["tool_call_id"] for e in self.errors}
        return ExecutionTrace(
            audit_sha256=audit_fingerprint(audit),
            complete=self.finished
            and requested == set(self.started.values())
            and requested <= answered | failed,
            messages=messages_to_dict(self.messages),
            started_tool_call_ids=list(self.started.values()),
            tool_errors=self.errors,
        )


@contextmanager
def capture_training_run(
    request: TrainingRequest,
    audit_path: Path,
    trace_path: Path,
) -> Iterator[RetrievalTraceCapture]:
    """Persist a trace against this run's final or failed audit snapshot."""
    if audit_path.resolve() == trace_path.resolve() or audit_path.exists() or trace_path.exists():
        raise ValueError("Trace capture requires distinct, unused per-run audit and trace paths")
    capture = RetrievalTraceCapture()
    try:
        yield capture
    except BaseException as error:
        audit = (
            json.loads(audit_path.read_text())
            if audit_path.exists()
            else {
                "request": request.model_dump(),
                "evidence": [
                    chunk
                    for message in capture.messages
                    if isinstance(message, ToolMessage)
                    and message.status == "success"
                    and isinstance(message.artifact, list)
                    for chunk in message.artifact
                ],
            }
        )
        audit.update(run_status="failed", error_type=type(error).__name__)
        save_training_audit(audit, audit_path)
        capture.finished = False
        save_report(capture.trace(audit).model_dump(), trace_path)
        raise
    else:
        audit = json.loads(audit_path.read_text())
        save_report(capture.trace(audit).model_dump(), trace_path)


def audit_fingerprint(audit: dict[str, Any]) -> str:
    """Identify the exact audit contents independently of JSON whitespace/key order."""
    serialized = json.dumps(audit, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def index_evidence(
    evidence: list[dict[str, Any]], request: TrainingRequest
) -> dict[EvidenceKey, dict[str, Any]]:
    allowed = {(s.source_id, s.edition, s.pdf_sha256) for s in request.selected_sources}
    indexed: dict[EvidenceKey, dict[str, Any]] = {}
    for chunk in evidence:
        citation = source_citation(chunk)
        key = citation_key(citation)
        if (
            key[:3] not in allowed
            or not isinstance(chunk.get("text"), str)
            or not chunk["text"].strip()
        ):
            raise ValueError("Run evidence requires selected source versions and nonempty text")
        if key in indexed and (
            indexed[key]["text"] != chunk["text"] or source_citation(indexed[key]) != citation
        ):
            raise ValueError("Conflicting run evidence for the same chunk identity")
        indexed[key] = chunk
    return indexed


def parse_plan(plan_data: dict[str, Any]) -> tuple[TrainingPlan, dict[str, list[Any]]]:
    """Validate plan structure separately so malformed citations can be reported individually."""
    data = deepcopy(plan_data)
    citations = {}
    if not isinstance(data.get("modules"), list):
        raise ValueError("Audit requires a structured final_plan")
    for mi, module in enumerate(data["modules"]):
        if not isinstance(module, dict) or not isinstance(module.get("slides"), list):
            raise ValueError("Plan modules require slides")
        for si, slide in enumerate(module["slides"]):
            if not isinstance(slide, dict) or not isinstance(slide.get("citations", []), list):
                raise ValueError("Slide citations must be a list")
            citations[f"{mi}:{si}"] = slide.get("citations", [])
            slide["citations"] = []
    return TrainingPlan.model_validate(data), citations


def point_locations(plan: TrainingPlan) -> dict[str, str]:
    return {
        f"{mi}:{si}:{pi}": f"{mi}:{si}"
        for mi, module in enumerate(plan.modules)
        for si, slide in enumerate(module.slides)
        for pi, _ in enumerate(slide.key_teaching_points)
    }


def citation_problem(
    raw: Any, request: TrainingRequest, evidence: dict[EvidenceKey, dict[str, Any]]
) -> tuple[SourceCitation | None, str | None]:
    try:
        citation = SourceCitation.model_validate(raw)
    except ValidationError:
        return None, "invalid_source_metadata"
    key = citation_key(citation)
    if key[:3] not in {(s.source_id, s.edition, s.pdf_sha256) for s in request.selected_sources}:
        return citation, "unselected_source_version"
    if key not in evidence:
        return citation, "chunk_not_in_run_evidence"
    canonical = source_citation(evidence[key])
    if any(
        getattr(citation, field) != getattr(canonical, field) for field in citation.model_fields_set
    ):
        return citation, "metadata_differs_from_run_evidence"
    return citation, None


def citation_integrity(
    plan: TrainingPlan,
    raw_citations: dict[str, list[Any]],
    request: TrainingRequest,
    evidence: dict[EvidenceKey, dict[str, Any]],
) -> dict[str, Any]:
    valid, invalid, duplicates = [], [], []
    occurrences = 0
    for slide_id, citations in raw_citations.items():
        seen = set()
        for position, raw in enumerate(citations):
            occurrences += 1
            citation, problem = citation_problem(raw, request, evidence)
            reference = {
                "slide_id": slide_id,
                "citation_index": position,
                "chunk_id": citation.chunk_id if citation else None,
            }
            key = json.dumps(
                citation.model_dump(exclude_unset=True) if citation else raw, sort_keys=True
            )
            if key in seen:
                duplicates.append(reference)
                continue
            seen.add(key)
            if problem:
                invalid.append({**reference, "reason": problem})
            else:
                valid.append(reference)
    points = point_locations(plan)
    missing = [slide for slide, citations in raw_citations.items() if not citations]
    denominator = len(valid) + len(invalid)
    return {
        "total_applicable_teaching_points": len(points),
        "total_citation_occurrences": occurrences,
        "unique_citation_records": denominator,
        "valid_citation_count": len(valid),
        "invalid_citation_count": len(invalid),
        "valid_citations": valid,
        "invalid_citations": invalid,
        "missing_citations": missing,
        "missing_citation_slide_count": len(missing),
        "teaching_points_on_slides_without_citations": [
            point for point, slide in points.items() if slide in missing
        ],
        "duplicate_citations": duplicates,
        "duplicate_citation_count": len(duplicates),
        "citation_level_integrity_rate": len(valid) / denominator if denominator else None,
        "convention": "Valid distinct citation records divided by all distinct citation records "
        "within each slide, aggregated across slides. Exact duplicates add no credit or penalty. "
        "Conflicting metadata records are checked separately. Missing-citation slides are reported "
        "separately. No teaching point receives a factual grounding decision from this rate.",
    }


def completeness_review(
    case: dict[str, Any],
    audit_hash: str,
    plan: TrainingPlan,
    request: TrainingRequest,
    evidence: dict[EvidenceKey, dict[str, Any]],
    review: HumanReview | None,
) -> dict[str, Any]:
    objectives = {o["objective_id"]: o["learning_objective"] for o in case["required_concepts"]}
    decisions = review.decisions if review else []
    if review and (review.case_id != case["case_id"] or review.audit_sha256 != audit_hash):
        raise ValueError("Human review belongs to another case or audit")
    if len({d.objective_id for d in decisions}) != len(decisions):
        raise ValueError("Duplicate human objective decisions")
    for decision in decisions:
        if decision.objective_id not in objectives:
            raise ValueError("Unknown objective ID in human review")
        if not set(decision.point_ids) <= point_locations(plan).keys():
            raise ValueError("Unknown teaching-point reference in human review")
        if decision.decision in {"covered", "partially_covered"} and (
            not decision.point_ids or not decision.citations
        ):
            raise ValueError("Covered/partial decisions require point and evidence references")
        for citation in decision.citations:
            if citation_problem(citation.model_dump(exclude_unset=True), request, evidence)[1]:
                raise ValueError("Human review cites invalid or unretrieved evidence")
    counts: Counter[str] = Counter(d.decision for d in decisions)
    pending = [
        objective
        for objective in objectives
        if objective not in {d.objective_id for d in decisions}
    ]
    status = (
        "pending_review" if pending else "unassessable" if counts["unassessable"] else "completed"
    )
    return {
        "status": status,
        "reviewer": review.reviewer if review else None,
        "objectives": objectives,
        "total_objectives": len(objectives),
        "counts": {
            key: counts[key] for key in ("covered", "partially_covered", "missing", "unassessable")
        },
        "pending_objective_ids": pending,
        "fully_covered_percentage": 100 * counts["covered"] / len(objectives)
        if status == "completed"
        else None,
        "decisions": [d.model_dump() for d in decisions],
        "convention": "Human decisions only. Partial coverage receives no full-coverage credit. "
        "Percentage stays unset until every objective is assessable and reviewed.",
    }


def retrieval_efficiency(
    trace: ExecutionTrace | None,
    audit_hash: str,
    request: TrainingRequest,
    evidence: dict[EvidenceKey, dict[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "unassessable",
        "retrieval_calls": None,
        "within_six_call_limit": None,
        "unique_retrieved_evidence_chunks": None,
        "duplicate_query_count": None,
        "repeated_result_occurrences": None,
        "audit_unique_evidence_chunks": len(evidence),
        "call_count_convention": "Count actual tool starts, including failed executions; "
        "model requests are reported separately. Partial counts are lower bounds. "
        "Embedding HTTP attempts are outside this count.",
        "reason": "Ordered execution trace unavailable; "
        "audit evidence does not reveal call counts.",
    }
    if trace is None:
        return result
    if trace.audit_sha256 != audit_hash:
        raise ValueError("Execution trace belongs to another audit")
    calls: dict[str, str] = {}
    queries: list[str] = []
    continuations: list[EvidenceKey] = []
    replies: dict[str, ToolMessage] = {}
    for message in messages_from_dict(trace.messages):
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call["name"] == "retrieve_training_evidence":
                    call_id, query = call.get("id"), call["args"].get("query")
                    if not call_id or call_id in calls:
                        raise ValueError("Malformed or duplicated retrieval tool-call identity")
                    anchor = call["args"].get("continue_from")
                    if anchor is not None:
                        citation = SourceCitation.model_validate(anchor)
                        if citation_key(citation)[:3] not in {
                            (s.source_id, s.edition, s.pdf_sha256) for s in request.selected_sources
                        }:
                            raise ValueError("Continuation trace uses an unselected source version")
                        continuations.append(citation_key(citation))
                        calls[call_id] = json.dumps(citation_key(citation))
                    else:
                        if not isinstance(query, str) or not query.strip():
                            raise ValueError("Malformed or duplicated retrieval tool-call identity")
                        calls[call_id] = " ".join(query.split())
                        queries.append(calls[call_id])
        if isinstance(message, ToolMessage) and message.tool_call_id in calls:
            if message.tool_call_id in replies:
                raise ValueError("Duplicate tool response")
            replies[message.tool_call_id] = message
        elif isinstance(message, ToolMessage) and message.name == "retrieve_training_evidence":
            raise ValueError("Retrieval response precedes or lacks its tool call")
    started = trace.started_tool_call_ids
    if started is not None and (
        len(started) != len(set(started)) or not set(started) <= calls.keys()
    ):
        raise ValueError("Invalid or duplicated executed retrieval identity")
    errors: dict[str, str] = {}
    for error in trace.tool_errors:
        call_id, error_type = error.get("tool_call_id"), error.get("error_type")
        if (
            not call_id
            or call_id in errors
            or not error_type
            or call_id not in (started if started is not None else calls)
        ):
            raise ValueError("Invalid retrieval execution error identity")
        errors[call_id] = error_type
    if started is not None and not replies.keys() <= set(started):
        raise ValueError("Tool response lacks an execution start")
    failed = set(errors) | {key for key, reply in replies.items() if reply.status == "error"}
    unanswered = calls.keys() - replies.keys() - errors.keys()
    result.update(
        retrieval_call_requests=len(calls),
        search_call_requests=len(queries),
        continuation_call_requests=len(continuations),
        observed_retrieval_calls=len(started) if started is not None else None,
        failed_tool_call_ids=sorted(failed),
        unanswered_tool_call_ids=sorted(unanswered),
        unstarted_tool_call_ids=sorted(calls.keys() - set(started))
        if started is not None
        else None,
    )
    if not trace.complete:
        result["reason"] = "Trace is partial; observed calls are a lower bound."
        return result
    result.update(
        status="observed" if started is not None else "partially_observed",
        retrieval_calls=len(started) if started is not None else None,
        within_six_call_limit=len(started) <= 6 if started is not None else None,
        duplicate_query_count=len(queries) - len(set(queries)),
        duplicate_continuation_count=len(continuations) - len(set(continuations)),
        reason=None
        if started is not None
        else "Legacy trace has requests but no tool-start metadata.",
    )
    keys: list[EvidenceKey] = []
    for call_id in calls:
        response = replies.get(call_id)
        if call_id in errors and response is None:
            continue
        if response is None or (
            response.status == "success" and not isinstance(response.artifact, list)
        ):
            result.update(
                status="partially_observed",
                reason="Call count observed; one or more result artifacts are unavailable.",
            )
            return result
        if response.status == "success":
            observed = index_evidence(response.artifact, request)
            for key, chunk in observed.items():
                if (
                    key not in evidence
                    or chunk["text"] != evidence[key]["text"]
                    or source_citation(chunk) != source_citation(evidence[key])
                ):
                    raise ValueError("Trace result content differs from audit evidence")
            keys.extend(citation_key(source_citation(chunk)) for chunk in response.artifact)
    if set(keys) != set(evidence):
        raise ValueError("Complete execution trace evidence differs from audit evidence")
    result.update(
        unique_retrieved_evidence_chunks=len(set(keys)),
        repeated_result_occurrences=len(keys) - len(set(keys)),
    )
    return result


def evaluate_audit(
    case: dict[str, Any],
    audit: dict[str, Any],
    human_review: HumanReview | None = None,
    trace: ExecutionTrace | None = None,
) -> dict[str, Any]:
    if case.get("review_status") != "human_reviewed":
        raise ValueError("Evaluation requires an approved case")
    request = TrainingRequest.model_validate(audit.get("request"))
    if request != TrainingRequest.model_validate(case.get("request")):
        raise ValueError("Audit request differs from the approved evaluation request")
    objectives = case.get("required_concepts")
    if (
        not isinstance(objectives, list)
        or not objectives
        or any(
            not isinstance(o, dict)
            or not isinstance(o.get("objective_id"), str)
            or not o["objective_id"].strip()
            or not isinstance(o.get("learning_objective"), str)
            or not o["learning_objective"].strip()
            or o.get("review_status") != "human_reviewed"
            for o in objectives
        )
        or len({o["objective_id"] for o in objectives}) != len(objectives)
    ):
        raise ValueError("Case requires nonempty, uniquely identified objectives")
    raw_evidence = audit.get("evidence")
    if not isinstance(raw_evidence, list) or any(not isinstance(c, dict) for c in raw_evidence):
        raise ValueError("Audit evidence must be a list of chunk records")
    evidence = index_evidence(raw_evidence, request)
    raw_plan = audit.get("final_plan")
    if not isinstance(raw_plan, dict):
        raise ValueError("Audit requires final_plan")
    plan, citations = parse_plan(raw_plan)
    audit_hash = audit_fingerprint(audit)
    completeness = completeness_review(case, audit_hash, plan, request, evidence, human_review)
    efficiency = retrieval_efficiency(trace, audit_hash, request, evidence)
    return {
        "case_id": case["case_id"],
        "source_versions": [s.model_dump() for s in request.selected_sources],
        "audit_sha256": audit_hash,
        "point_reference_snapshot": "final_plan",
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "citation_integrity": citation_integrity(plan, citations, request, evidence),
        "human_completeness": completeness,
        "retrieval_tool_metrics": efficiency,
        "unassessable_criteria": [
            {
                "criterion": "semantic_grounding_and_factual_conditions",
                "reason": "Requires human assessment; citation linkage is not semantic support.",
            },
            {
                "criterion": "necessity_of_retrieval_calls",
                "reason": "Counts and repeated results alone do not establish tool efficiency.",
            },
            *(
                [{"criterion": "human_completeness", "reason": completeness["status"]}]
                if completeness["status"] != "completed"
                else []
            ),
            *(
                [{"criterion": "retrieval_trace_metrics", "reason": efficiency["reason"]}]
                if efficiency["reason"]
                else []
            ),
        ],
        "limitations": [
            "No semantic grounding/completeness judge or combined quality score is applied.",
            "Citation integrity checks slide citation records, not individual claim grounding.",
            "Audit contents are trusted inputs; "
            "this does not independently verify database records.",
            "Rubric scoring rules remain pending human review.",
        ],
    }


def review_template(case: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    """Empty decisions deliberately require human input before they validate as a review."""
    return {
        "case_id": case["case_id"],
        "audit_sha256": audit_fingerprint(audit),
        "reviewer": None,
        "decisions": [
            {
                "objective_id": o["objective_id"],
                "decision": None,
                "point_ids": [],
                "citations": [],
                "justification": "",
            }
            for o in case["required_concepts"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--human-review", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--review-template", type=Path)
    args = parser.parse_args()
    protected = {p.resolve() for p in (args.cases, args.audit, args.human_review, args.trace) if p}
    outputs = [p.resolve() for p in (args.output, args.review_template) if p]
    if protected.intersection(outputs) or len(outputs) != len(set(outputs)):
        parser.error("Report/template paths must differ from inputs and each other")
    dataset = json.loads(args.cases.read_text())
    matches = [c for c in dataset["cases"] if c["case_id"] == args.case_id]
    if len(matches) != 1:
        parser.error("Select one existing evaluation case ID")
    case, audit = matches[0], json.loads(args.audit.read_text())
    review = (
        HumanReview.model_validate_json(args.human_review.read_text())
        if args.human_review
        else None
    )
    trace = ExecutionTrace.model_validate_json(args.trace.read_text()) if args.trace else None
    report = evaluate_audit(case, audit, review, trace)
    save_report(report, args.output)
    if args.review_template:
        save_report(review_template(case, audit), args.review_template)
    print(f"Saved deterministic training evaluation to {args.output}")


if __name__ == "__main__":
    main()
