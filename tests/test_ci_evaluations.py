"""Gate contracts tested offline; synthetic cutoffs are not approved CI thresholds."""

import json
import os
import re
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage, messages_to_dict

from trainly import ci_evaluations as gates
from trainly.retrieval_evaluation import aggregate_by_cutoff
from trainly.training_evaluation import ExecutionTrace, audit_fingerprint, evaluate_audit


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr("httpx.Client.send", MagicMock(side_effect=AssertionError("No network")))


@pytest.fixture
def thresholds():
    return {"recall_at_5": 0.5, "essential_coverage_at_5": 0.75, "grounding_pass_rate": 0.95}


@pytest.fixture
def retrieval():
    rows = [
        {
            "question": "Approved question",
            "k": 5,
            "status": "ok",
            "recall_at_k": 0.5,
            "precision_at_k": 0.4,
            "reciprocal_rank": 1.0,
            "essential_evidence_coverage_at_k": 0.75,
        }
    ]
    return {"cases": rows, "aggregates_by_cutoff": aggregate_by_cutoff(rows)}


@pytest.fixture
def inputs():
    source = {"source_id": "technical", "edition": "", "pdf_sha256": "a" * 64}
    citation = {**source, "chunk_id": "chunk-a", "source_pages": [3]}
    request = {
        "topic": "Inspection",
        "target_audience": "Technicians",
        "duration_minutes": 10,
        "selected_sources": [source],
    }
    case = {
        "case_id": "technical-case",
        "review_status": "human_reviewed",
        "request": request,
        "required_concepts": [
            {
                "objective_id": "inspect",
                "learning_objective": "Explain inspection.",
                "review_status": "human_reviewed",
            }
        ],
        "expected_factual_conditions": [
            {
                "expectation": "Inspect only after preparation.",
                "review_status": "human_reviewed",
            }
        ],
    }
    audit = {
        "request": deepcopy(request),
        "evidence": [{**citation, "text": "Inspect only after preparation."}],
        "final_plan": {
            "title": "Technical draft",
            "overview": "For review",
            "learning_objectives": ["Explain inspection"],
            "evidence_gaps": [],
            "modules": [
                {
                    "title": "Inspection",
                    "estimated_duration_minutes": 10,
                    "slides": [
                        {
                            "title": "Inspect",
                            "key_teaching_points": ["Inspect only after preparation."],
                            "citations": [citation],
                        }
                    ],
                }
            ],
        },
    }
    trace = ExecutionTrace(
        audit_sha256=audit_fingerprint(audit),
        complete=True,
        messages=messages_to_dict(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "retrieve_training_evidence",
                            "args": {"query": "inspection"},
                            "id": "call-1",
                        }
                    ],
                ),
                ToolMessage(
                    content="Inspection evidence",
                    tool_call_id="call-1",
                    artifact=deepcopy(audit["evidence"]),
                ),
            ]
        ),
        started_tool_call_ids=["call-1"],
        tool_errors=[],
    )
    report = {
        "case_id": case["case_id"],
        "audit_sha256": audit_fingerprint(audit),
        "source_versions": [source],
        "judgments": {
            "grounding": [
                {
                    "point_id": "0:0:0",
                    "decision": "supported",
                    "explanation": "All qualifications preserved.",
                    "citations": [citation],
                }
            ],
            "completeness": [
                {
                    "objective_id": "inspect",
                    "decision": "covered",
                    "point_ids": ["0:0:0"],
                    "citations": [citation],
                    "justification": "Explains inspection.",
                }
            ],
        },
    }
    return case, audit, trace, report


@pytest.mark.parametrize("value", [None, True, "0.8", -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_or_missing_rates_fail(value):
    with pytest.raises(ValueError):
        gates.require_minimum(value, 0.8, "metric")
    with pytest.raises(ValueError):
        gates.require_minimum(1.0, value, "metric")


def test_approved_thresholds_require_human_approval_and_calibration(monkeypatch, thresholds):
    with pytest.raises(ValueError, match="calibration"):
        gates.approved_thresholds()
    monkeypatch.setattr(gates, "THRESHOLD_APPROVAL", "Synthetic test approval")
    monkeypatch.setattr(gates, "GROUNDING_CALIBRATION", "Synthetic test calibration")
    monkeypatch.setattr(gates, "THRESHOLDS", dict.fromkeys(thresholds))
    with pytest.raises(ValueError, match="threshold"):
        gates.approved_thresholds()
    monkeypatch.setattr(gates, "THRESHOLDS", thresholds)
    assert gates.approved_thresholds() == thresholds


def test_retrieval_accepts_threshold_boundary_and_reports_secondary_metrics(retrieval, thresholds):
    gates.check_retrieval(retrieval, ["Approved question"], thresholds)
    assert retrieval["aggregates_by_cutoff"][0]["mrr_at_k"] == 1
    assert retrieval["aggregates_by_cutoff"][0]["macro_average"]["precision_at_k"] == 0.4


@pytest.mark.parametrize("metric", ["recall_at_k", "essential_evidence_coverage_at_k"])
def test_retrieval_below_threshold_fails(retrieval, thresholds, metric):
    retrieval["aggregates_by_cutoff"][0]["macro_average"][metric] = 0.1
    with pytest.raises(ValueError, match="below"):
        gates.check_retrieval(retrieval, ["Approved question"], thresholds)


@pytest.mark.parametrize(
    "problem", ["empty", "failed", "missing_metric", "wrong_k", "missing_case"]
)
def test_incomplete_retrieval_never_passes(retrieval, thresholds, problem):
    if problem == "empty":
        retrieval["cases"] = []
    elif problem == "failed":
        # Even an otherwise good aggregate cannot hide failed cases.
        retrieval["cases"][0]["status"] = "error"
    elif problem == "missing_metric":
        del retrieval["cases"][0]["precision_at_k"]
    elif problem == "wrong_k":
        retrieval["cases"][0]["k"] = 10
    else:
        retrieval["cases"][0]["question"] = "Different question"
    with pytest.raises((ValueError, KeyError)):
        gates.check_retrieval(retrieval, ["Approved question"], thresholds)


def test_existing_evaluator_valid_citations_and_complete_trace_pass(inputs):
    case, audit, trace, _ = inputs
    gates.check_training(evaluate_audit(case, audit, trace=trace))


@pytest.mark.parametrize(
    "problem", ["missing_citation", "wrong_source", "partial", "missing_trace"]
)
def test_existing_evaluator_invalid_citations_and_incomplete_traces_fail(inputs, problem):
    case, audit, trace, _ = inputs
    if problem == "missing_citation":
        audit["final_plan"]["modules"][0]["slides"][0]["citations"] = []
    elif problem == "wrong_source":
        audit["final_plan"]["modules"][0]["slides"][0]["citations"][0]["edition"] = "other"
    elif problem == "partial":
        trace.complete = False
    else:
        trace = None
    if trace is not None:
        trace.audit_sha256 = audit_fingerprint(audit)
    with pytest.raises(ValueError):
        gates.check_training(evaluate_audit(case, audit, trace=trace))


@pytest.mark.parametrize("calls", [7, None, True])
def test_invalid_or_excessive_retrieval_count_fails(inputs, calls):
    case, audit, trace, _ = inputs
    report = evaluate_audit(case, audit, trace=trace)
    report["retrieval_tool_metrics"]["retrieval_calls"] = calls
    with pytest.raises(ValueError):
        gates.check_training(report)


@pytest.mark.parametrize(
    "decision,score",
    [
        ("supported", 1),
        ("partially_supported", 0),
        ("unsupported", 0),
        ("insufficient_evidence", 0),
    ],
)
def test_grounding_counts_entire_factual_denominator(inputs, decision, score):
    case, audit, _, report = inputs
    report["judgments"]["grounding"][0]["decision"] = decision
    result = gates.grounding_metrics(case, audit, report)
    assert result["grounding_pass_rate"] == score
    assert result["factual_points"] == 1
    assert result["objective_completeness"]["fully_covered_fraction"] == 1
    if score == 0:
        with pytest.raises(ValueError, match="below"):
            gates.require_minimum(result["grounding_pass_rate"], 0.8, "grounding")
    else:
        gates.require_minimum(result["grounding_pass_rate"], 0.8, "grounding")


@pytest.mark.parametrize("problem", ["no_points", "all_nonfactual", "wrong_audit", "wrong_source"])
def test_missing_or_unassessable_judge_results_fail(inputs, problem):
    case, audit, _, report = inputs
    if problem == "no_points":
        report["judgments"]["grounding"] = []
    elif problem == "all_nonfactual":
        report["judgments"]["grounding"][0]["decision"] = "not_applicable"
    elif problem == "wrong_audit":
        report["audit_sha256"] = "b" * 64
    else:
        report["source_versions"] = []
    with pytest.raises(ValueError):
        gates.grounding_metrics(case, audit, report)


@pytest.mark.parametrize("failure", [None, "generation", "missing_audit", "judge"])
def test_orchestration_reuses_audits_and_fails_on_provider_or_missing_results(
    inputs, retrieval, thresholds, tmp_path, monkeypatch, failure
):
    case, audit, trace, judge_report = inputs
    for key in (
        "OPENAI_API_KEY",
        "POSTGRES_HOST",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "TRAINLY_VECTOR_SCHEMA",
    ):
        monkeypatch.setenv(key, "isolated-test-value")
    monkeypatch.setattr(gates, "load_training_cases", lambda: [case])
    monkeypatch.setattr(gates, "verify_indexed_labels", MagicMock())
    engine = MagicMock(close=AsyncMock())
    monkeypatch.setattr(gates, "create_engine", lambda: engine)
    monkeypatch.setattr(gates, "create_vector_store", MagicMock())
    retrieval["cases"][0]["question"] = "Approved question"
    loaded_case = gates.load_cases(gates.RETRIEVAL_CASES)[-1]
    monkeypatch.setattr(
        gates,
        "load_cases",
        lambda path: [loaded_case.model_copy(update={"question": "Approved question", "k": 10})],
    )
    build = MagicMock(return_value=retrieval)
    monkeypatch.setattr(gates, "build_report", build)
    monkeypatch.setattr(gates, "ChatOpenAI", MagicMock())

    def generate(request, store, model, *, audit_path, trace_path):
        if failure == "generation":
            raise RuntimeError("Simulated provider failure")
        if failure != "missing_audit":
            gates.save_report(audit, audit_path)
            gates.save_report(trace.model_dump(), trace_path)

    design = MagicMock(side_effect=generate)
    judge = MagicMock(return_value=judge_report)
    if failure == "judge":
        judge.side_effect = RuntimeError("Simulated judge failure")
    monkeypatch.setattr(gates, "design_training", design)
    monkeypatch.setattr(gates, "judge_training", judge)
    summary = {}
    if failure:
        with pytest.raises((RuntimeError, FileNotFoundError)):
            gates.run_gates(tmp_path, thresholds, summary)
        assert summary.get("factual_grounding") != "passed"
    else:
        gates.run_gates(tmp_path, thresholds, summary)
        assert summary["factual_grounding"] == "passed"
        judge.assert_called_once()
        assert judge.call_args.args[1] == audit
        assert judge.call_args.kwargs["output_path"] == tmp_path / "case-1/judge.json"
        assert (tmp_path / "case-1/validation.json").exists()
    design.assert_called_once()
    assert build.call_args.args[0][0].k == 5
    engine.close.assert_awaited_once()


def test_unapproved_configuration_stops_before_external_work(tmp_path, monkeypatch):
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["ci_evaluations", "--output", str(output)])
    run = MagicMock()
    monkeypatch.setattr(gates, "run_gates", run)
    with pytest.raises(SystemExit) as error:
        gates.main()
    assert error.value.code == 1
    run.assert_not_called()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["factual_grounding"] == "not_run"


def test_stale_output_is_never_reused_or_overwritten(tmp_path, monkeypatch):
    path = tmp_path / "summary.json"
    path.write_text("Preserve previous run")
    monkeypatch.setattr(sys, "argv", ["ci_evaluations", "--output", str(tmp_path)])
    with pytest.raises(SystemExit):
        gates.main()
    assert path.read_text() == "Preserve previous run"


def test_grounding_rate_does_not_drop_partial_or_insufficient_points(inputs):
    case, audit, _, report = inputs
    decisions = [
        "supported",
        "partially_supported",
        "unsupported",
        "insufficient_evidence",
        "not_applicable",
    ]
    slide = audit["final_plan"]["modules"][0]["slides"][0]
    slide["key_teaching_points"] *= len(decisions)
    template = report["judgments"]["grounding"][0]
    report["judgments"]["grounding"] = [
        {**template, "point_id": f"0:0:{index}", "decision": decision}
        for index, decision in enumerate(decisions)
    ]
    report["audit_sha256"] = audit_fingerprint(audit)
    metrics = gates.grounding_metrics(case, audit, report)
    assert metrics["supported_points"] == 1
    assert metrics["factual_points"] == 4
    assert metrics["grounding_pass_rate"] == 0.25


@pytest.mark.parametrize("problem", ["empty", "unapproved", "duplicate", "invalid_request"])
def test_training_case_preflight_fails_without_approved_valid_cases(
    inputs, tmp_path, monkeypatch, problem
):
    case, _, _, _ = inputs
    cases = [case]
    if problem == "empty":
        cases = []
    elif problem == "unapproved":
        case["review_status"] = "pending_human_review"
    elif problem == "duplicate":
        cases.append(deepcopy(case))
    else:
        case["request"]["selected_sources"] = []
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"review_status": "human_reviewed", "cases": cases}))
    monkeypatch.setattr(gates, "TRAINING_CASES", path)
    with pytest.raises(ValueError):
        gates.load_training_cases()


def test_partial_failed_run_saves_failed_summary_without_provider_error_text(
    tmp_path, monkeypatch, thresholds, capsys
):
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["ci_evaluations", "--output", str(output)])
    monkeypatch.setattr(gates, "approved_thresholds", lambda: thresholds)

    def fail(output, thresholds, summary):
        summary["retrieval"] = "passed"
        raise RuntimeError("Provider error might contain a secret")

    monkeypatch.setattr(gates, "run_gates", fail)
    with pytest.raises(SystemExit) as error:
        gates.main()
    assert error.value.code == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["retrieval"] == "passed"
    assert summary["training_validation"] == summary["factual_grounding"] == "not_run"
    assert "secret" not in capsys.readouterr().out
    assert "secret" not in (output / "summary.json").read_text()


@pytest.mark.parametrize(
    "metric,cutoff",
    [
        ("recall_at_5", 0.50),
        ("essential_coverage_at_5", 0.75),
        ("grounding_pass_rate", 0.95),
    ],
)
def test_provisional_cutoffs_accept_boundary_and_reject_below(metric, cutoff):
    assert gates.THRESHOLDS[metric] == cutoff
    gates.require_minimum(cutoff, gates.THRESHOLDS[metric], metric)
    with pytest.raises(ValueError, match="below"):
        gates.require_minimum(cutoff - 0.001, gates.THRESHOLDS[metric], metric)


@pytest.mark.parametrize("supported,passes", [(19, True), (18, False)])
def test_grounding_at_95_percent_boundary(inputs, thresholds, supported, passes):
    case, audit, _, report = inputs
    audit["final_plan"]["modules"][0]["slides"][0]["key_teaching_points"] *= 20
    template = report["judgments"]["grounding"][0]
    report["judgments"]["grounding"] = [
        {
            **template,
            "point_id": f"0:0:{index}",
            "decision": "supported" if index < supported else "unsupported",
        }
        for index in range(20)
    ]
    report["audit_sha256"] = audit_fingerprint(audit)
    metrics = gates.grounding_metrics(case, audit, report)
    assert metrics["grounding_pass_rate"] == supported / 20
    if passes:
        gates.require_minimum(
            metrics["grounding_pass_rate"], thresholds["grounding_pass_rate"], "grounding"
        )
    else:
        with pytest.raises(ValueError, match="below"):
            gates.require_minimum(
                metrics["grounding_pass_rate"], thresholds["grounding_pass_rate"], "grounding"
            )


@pytest.mark.parametrize("stage", ["TRAINING", "JUDGE"])
def test_evaluation_models_default_to_mini_low_with_responses_api(monkeypatch, stage):
    for key in (
        f"TRAINLY_{stage}_MODEL",
        f"TRAINLY_{stage}_REASONING_EFFORT",
        "TRAINLY_USE_RESPONSES_API",
    ):
        monkeypatch.delenv(key, raising=False)
    constructor = MagicMock()
    monkeypatch.setattr(gates, "ChatOpenAI", constructor)
    assert gates.evaluation_model(stage) is constructor.return_value
    constructor.assert_called_once_with(
        model="gpt-5.4-mini", reasoning_effort="low", use_responses_api=True
    )


def test_explicit_model_configuration_is_preserved(monkeypatch):
    monkeypatch.setenv("TRAINLY_JUDGE_MODEL", "configured-model")
    monkeypatch.setenv("TRAINLY_JUDGE_REASONING_EFFORT", "medium")
    monkeypatch.setenv("TRAINLY_USE_RESPONSES_API", "false")
    constructor = MagicMock()
    monkeypatch.setattr(gates, "ChatOpenAI", constructor)
    gates.evaluation_model("JUDGE")
    constructor.assert_called_once_with(
        model="configured-model", reasoning_effort="medium", use_responses_api=False
    )


@pytest.mark.parametrize("calibration", [None, "", "   "])
def test_missing_calibration_blocks_external_work(monkeypatch, calibration):
    monkeypatch.setattr(gates, "GROUNDING_CALIBRATION", calibration)
    with pytest.raises(ValueError, match="calibration"):
        gates.approved_thresholds()


@pytest.mark.parametrize("missing", ["retrieval", "training_validation", "factual_grounding"])
def test_incomplete_orchestration_never_gets_a_passing_summary(
    tmp_path, monkeypatch, thresholds, missing
):
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["ci_evaluations", "--output", str(output)])
    monkeypatch.setattr(gates, "approved_thresholds", lambda: thresholds)

    def partial(output, thresholds, summary):
        for gate in ("retrieval", "training_validation", "factual_grounding"):
            if gate != missing:
                summary[gate] = "passed"

    monkeypatch.setattr(gates, "run_gates", partial)
    with pytest.raises(SystemExit) as caught:
        gates.main()
    assert caught.value.code == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "failed" and summary[missing] == "not_run"


@pytest.mark.parametrize("failure", ["missing_config", "missing_index"])
def test_preflight_failure_makes_no_paid_calls(monkeypatch, thresholds, tmp_path, failure):
    for key in (
        "OPENAI_API_KEY",
        "POSTGRES_HOST",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "TRAINLY_VECTOR_SCHEMA",
    ):
        monkeypatch.setenv(key, "test-value")
    if failure == "missing_config":
        monkeypatch.delenv("POSTGRES_PASSWORD")
    verify = MagicMock(side_effect=ValueError("Missing exact indexed source labels"))
    model = MagicMock()
    retrieval = MagicMock()
    monkeypatch.setattr(gates, "verify_indexed_labels", verify)
    monkeypatch.setattr(gates, "ChatOpenAI", model)
    monkeypatch.setattr(gates, "build_report", retrieval)
    with pytest.raises(ValueError):
        gates.run_gates(tmp_path, thresholds, {})
    retrieval.assert_not_called()
    model.assert_not_called()
    if failure == "missing_config":
        verify.assert_not_called()
    else:
        verify.assert_called_once()


@pytest.mark.parametrize(
    "path,expected",
    [
        ("src/trainly/training_agent.py", True),
        ("src/trainly/uploaded_sources.py", True),
        ("src/trainly/retrieval_evaluation.py", True),
        ("src/trainly/ci_evaluations.py", True),
        ("tests/test_training_validation.py", True),
        ("tests/fixtures/dimensional_modeling_retrieval_cases.json", True),
        ("tests/fixtures/dimensional_modeling_training_agent_cases.json", True),
        (".github/workflows/ci.yml", True),
        ("pyproject.toml", True),
        ("uv.lock", True),
        ("src/trainly/home_ui.py", False),
        ("src/trainly/learner_ui.py", False),
        ("src/trainly/chatbot.py", False),
        ("src/trainly/generation.py", False),
        ("src/trainly/lesson_viewer.py", False),
        ("tests/test_chatbot.py", False),
        ("tests/test_generation.py", False),
        ("tests/test_lesson_viewer.py", False),
        ("README.md", False),
        ("docs/langfuse.md", False),
    ],
)
def test_workflow_changed_file_scope(path, expected):
    workflow = Path(".github/workflows/ci.yml").read_text()
    pattern = re.search(r"pattern='([^']+)'", workflow).group(1)
    matched = subprocess.run(["grep", "-Eq", pattern], input=path, text=True, check=False)
    assert (matched.returncode == 0) is expected


def test_changed_file_check_ignores_ai_changes_only_on_base_branch(tmp_path):
    workflow = Path(".github/workflows/ci.yml").read_text()
    start = workflow.index("          git diff --name-only")
    stop = workflow.index("\n\n      - name:", start)
    script = "\n".join(line[10:] for line in workflow[start:stop].splitlines())

    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=tmp_path, text=True).strip()

    git("init", "-b", "main")
    git("config", "user.name", "Isolated CI test")
    git("config", "user.email", "test@example.invalid")
    (tmp_path / "README.md").write_text("Base")
    git("add", ".")
    git("commit", "-m", "base")
    git("checkout", "-b", "ui")
    (tmp_path / "README.md").write_text("UI docs")
    git("add", ".")
    git("commit", "-m", "docs only")
    head = git("rev-parse", "HEAD")
    git("checkout", "main")
    source = tmp_path / "src/trainly"
    source.mkdir(parents=True)
    (source / "training_agent.py").write_text("# Change on main only")
    git("add", ".")
    git("commit", "-m", "main advances")
    output = tmp_path / "github-output"
    subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=tmp_path,
        env={
            **os.environ,
            "BASE_SHA": git("rev-parse", "HEAD"),
            "HEAD_SHA": head,
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
    )
    assert output.read_text().strip() == "ai_changed=false"


def test_complete_orchestration_writes_passing_summary(tmp_path, monkeypatch, thresholds):
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["ci_evaluations", "--output", str(output)])
    monkeypatch.setattr(gates, "approved_thresholds", lambda: thresholds)

    def complete(output, thresholds, summary):
        for gate in ("retrieval", "training_validation", "factual_grounding"):
            summary[gate] = "passed"

    monkeypatch.setattr(gates, "run_gates", complete)
    gates.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "passed" and summary["active_gate"] is None


@pytest.mark.parametrize("stage", ["retrieval", "training_validation", "factual_grounding"])
def test_failed_gate_is_named_without_exposing_provider_errors(
    tmp_path, monkeypatch, thresholds, stage
):
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["ci_evaluations", "--output", str(output)])
    monkeypatch.setattr(gates, "approved_thresholds", lambda: thresholds)

    def fail(output, thresholds, summary):
        summary["active_gate"] = stage
        raise RuntimeError("Sensitive provider exception")

    monkeypatch.setattr(gates, "run_gates", fail)
    with pytest.raises(SystemExit):
        gates.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary[stage] == "failed"
    assert summary["status"] == "failed"
    assert "Sensitive" not in (output / "summary.json").read_text()


def test_paid_ai_job_is_explicitly_disabled_regardless_of_repository_variables():
    workflow = Path(".github/workflows/ci.yml").read_text()
    job = workflow.split("  ai-evaluations:\n", 1)[1]
    condition = job.split("    if: >-\n", 1)[1].split("    runs-on:", 1)[0]
    assert condition.strip().startswith("false &&")
    assert "vars.TRAINLY_AI_EVAL_ENABLED" in condition
    assert "github.event.pull_request.head.repo.full_name == github.repository" in condition
