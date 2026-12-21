"""The offline CI gate uses production fusion and fails closed without services."""

import hashlib
import json
import socket
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGEngine

from trainly import config
from trainly import retrieval_regression as gate


@pytest.fixture(autouse=True)
def no_services(monkeypatch):
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    forbidden = MagicMock(
        side_effect=AssertionError("Offline gate attempted an external operation")
    )
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(PGEngine, "from_connection_string", forbidden)
    monkeypatch.setattr(OpenAIEmbeddings, "embed_query", forbidden)
    yield forbidden
    forbidden.assert_not_called()


@pytest.fixture
def fixture_data():
    return json.loads(gate.BENCHMARK.read_text()), json.loads(gate.REPLAY.read_text())


def write_fixtures(tmp_path, benchmark, replay):
    benchmark_path, replay_path = tmp_path / "benchmark.json", tmp_path / "replay.json"
    benchmark_path.write_text(json.dumps(benchmark))
    replay["benchmark_sha256"] = hashlib.sha256(benchmark_path.read_bytes()).hexdigest()
    replay_path.write_text(json.dumps(replay))
    return benchmark_path, replay_path


def test_reproduces_all_73_v2_cases_through_production_fusion(monkeypatch):
    fuse = MagicMock(wraps=gate.hybrid_retrieval._fuse)
    monkeypatch.setattr(gate.hybrid_retrieval, "_fuse", fuse)
    report = gate.evaluate()
    assert report["status"] == "passed" and report["case_count"] == 73
    assert report["review_status"] == "pending_human_review"
    assert fuse.call_count == 73
    for metrics in report["metrics"].values():
        gate.validate_metrics(metrics)
    baseline = gate.load_baseline()
    assert report["warnings"] == gate.baseline_warnings(report["metrics"], baseline)
    assert report["errors"] == gate.threshold_failures(report["metrics"]["overall"])
    assert sum(len(ids) for ids in report["incomplete_cases"].values()) == sum(
        not row["metrics"]["complete_evidence_rate"] for row in report["cases"]
    )


def test_fixtures_keep_candidates_and_labels_without_saved_answers(fixture_data):
    benchmark, replay = fixture_data
    assert benchmark["review_status"] == "pending_human_review"
    assert set(replay["cases"][0]) == {"dataset", "id", "query_sha256", "semantic", "bm25"}
    assert sum(len(d["cases"]) for d in benchmark["datasets"]) == 73
    content = gate.REPLAY.read_text()
    for excluded in ["expected_top_12", "ranking", "local_path", "execution_log", "source_text"]:
        assert excluded not in content


@pytest.mark.parametrize("key", list(config.OFFLINE_RETRIEVAL_THRESHOLDS))
def test_blocking_threshold_boundaries_are_inclusive(key):
    metrics = dict.fromkeys(gate.METRICS, 1.0)
    minimum = config.OFFLINE_RETRIEVAL_THRESHOLDS[key]
    metrics[key] = minimum
    assert gate.threshold_failures(metrics) == []
    metrics[key] = minimum - 1e-9
    assert len(gate.threshold_failures(metrics)) == 1
    metrics[key] = minimum + 1e-9
    assert gate.threshold_failures(metrics) == []


def test_precision_and_mrr_do_not_block():
    metrics = dict.fromkeys(gate.METRICS, 1.0)
    metrics.update(precision_at_12=0.0, mrr_at_12=0.0)
    assert gate.threshold_failures(metrics) == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.01, 1.01, True])
def test_missing_or_invalid_metrics_cannot_pass(value):
    metrics = dict.fromkeys(gate.METRICS, 1.0)
    metrics["recall_at_12"] = value
    with pytest.raises(ValueError, match="finite fraction"):
        gate.threshold_failures(metrics)
    metrics.pop("recall_at_12")
    with pytest.raises(ValueError, match="finite fraction"):
        gate.threshold_failures(metrics)


def test_missing_thresholds_cannot_silently_disable_gate(monkeypatch):
    monkeypatch.setattr(config, "OFFLINE_RETRIEVAL_THRESHOLDS", {})
    with pytest.raises(ValueError, match="three blocking thresholds"):
        gate.threshold_failures(dict.fromkeys(gate.METRICS, 1.0))


def test_dataset_declines_are_warnings_when_overall_still_passes(fixture_data):
    baseline = gate.load_baseline()
    metrics = json.loads(json.dumps(baseline))
    metrics["penguin"]["recall_at_12"] -= 0.01
    warnings = gate.baseline_warnings(metrics, baseline)
    assert len(warnings) == 1 and "penguin Recall@12 decreased" in warnings[0]
    assert gate.threshold_failures(metrics["overall"]) == []


@pytest.mark.parametrize(
    "failure",
    [
        "missing_benchmark_case",
        "duplicate_benchmark_case",
        "missing_dataset",
        "wrong_query",
        "missing_replay_case",
        "duplicate_replay_case",
        "unknown_dataset",
        "missing_candidates",
        "duplicate_candidates",
        "foreign_source",
        "empty_alternative",
        "irrelevant_alternative",
        "saved_final_ranking",
    ],
)
def test_invalid_or_incomplete_fixtures_fail_closed(tmp_path, fixture_data, failure):
    benchmark, replay = fixture_data
    dataset, saved = benchmark["datasets"][0], replay["cases"][0]
    case = dataset["cases"][0]
    if failure == "missing_benchmark_case":
        dataset["cases"].pop()
    elif failure == "duplicate_benchmark_case":
        dataset["cases"][-1] = case
    elif failure == "missing_dataset":
        benchmark["datasets"].pop()
    elif failure == "wrong_query":
        case["query"] += " changed"
    elif failure == "missing_replay_case":
        replay["cases"].pop()
    elif failure == "duplicate_replay_case":
        replay["cases"][-1] = saved
    elif failure == "unknown_dataset":
        saved["dataset"] = "unknown"
    elif failure == "missing_candidates":
        saved["semantic"].pop()
    elif failure == "duplicate_candidates":
        saved["bm25"][1] = saved["bm25"][0]
    elif failure == "foreign_source":
        saved["semantic"][0] = "other-source:chunk"
    elif failure == "empty_alternative":
        case["requirements"][0]["any_of_complete_sets"] = [[]]
    elif failure == "irrelevant_alternative":
        case["requirements"][0]["any_of_complete_sets"][0] = [saved["semantic"][0]]
    elif failure == "saved_final_ranking":
        saved["expected_top_12"] = saved["semantic"][:12]
    paths = write_fixtures(tmp_path, benchmark, replay)
    with pytest.raises(ValueError):
        gate.evaluate(*paths)


def test_fixture_hash_mismatch_and_malformed_json_fail(tmp_path, fixture_data):
    paths = write_fixtures(tmp_path, *fixture_data)
    paths[0].write_text(paths[0].read_text() + " ")
    with pytest.raises(ValueError, match="identity"):
        gate.load_fixtures(*paths)
    paths[1].write_text("not json")
    with pytest.raises(ValueError):
        gate.load_fixtures(*paths)
    paths[1].unlink()
    with pytest.raises(FileNotFoundError):
        gate.load_fixtures(*paths)


@pytest.mark.parametrize(
    "ranked,coverage,complete",
    [
        (["a", "b"], 0.5, 0),
        (["a", "b", "c"], 1, 1),
        (["a", "d"], 1, 1),
        (["d"], 0.5, 0),
        ([], 0, 0),
    ],
)
def test_alternatives_require_all_chunks_in_one_valid_set(ranked, coverage, complete):
    case = gate.BenchmarkCase(
        id="R01",
        query="Question",
        candidate_relevant_chunk_ids=["a", "b", "c", "d"],
        essential_chunk_ids=["a", "b", "c"],
        requirements=[
            gate.Requirement(any_of_complete_sets=[["a"]]),
            gate.Requirement(any_of_complete_sets=[["b", "c"], ["d"]]),
        ],
    )
    scores = gate.score_case(case, ranked)
    assert scores["essential_evidence_coverage_at_12"] == coverage
    assert scores["complete_evidence_rate"] == complete


def test_overall_average_weights_each_of_73_questions_equally():
    rows = [
        {"dataset": dataset, "metrics": dict.fromkeys(gate.METRICS, float(dataset == "penguin"))}
        for dataset, count in gate.DATASET_COUNTS.items()
        for _ in range(count)
    ]
    assert gate.aggregate_cases(rows)["overall"]["recall_at_12"] == pytest.approx(20 / 73)


def test_production_weight_changes_are_replayed_not_hidden_by_saved_outputs(monkeypatch):
    monkeypatch.setattr(config, "HYBRID_WEIGHTS", (0.2, 0.8))
    monkeypatch.setattr(gate.hybrid_retrieval, "HYBRID_WEIGHTS", (0.2, 0.8))
    report = gate.evaluate()
    assert report["production_configuration"]["weights"] == (0.2, 0.8)
    assert report["metrics"]["overall"]["recall_at_12"] != pytest.approx(0.8573385518590998)


def test_regression_produces_failed_report(monkeypatch):
    monkeypatch.setattr(gate, "score_case", lambda *args: dict.fromkeys(gate.METRICS, 0.0))
    report = gate.evaluate()
    assert report["status"] == "failed" and len(report["errors"]) == 3
    assert len(report["warnings"]) == 15


def test_a_failed_case_cannot_be_excluded_from_the_denominator(monkeypatch):
    fuse = MagicMock(side_effect=RuntimeError("fusion failed"))
    monkeypatch.setattr(gate.hybrid_retrieval, "_fuse", fuse)
    with pytest.raises(ValueError, match=r"penguin R01 \(RuntimeError\)"):
        gate.evaluate()


def test_short_or_duplicate_production_results_fail(monkeypatch):
    benchmark, replay = gate.load_fixtures(gate.BENCHMARK, gate.REPLAY)
    saved = replay.cases[0]
    original = gate.hybrid_retrieval._fuse(
        "q", [gate.Document(page_content="", metadata={"chunk_id": i}) for i in saved.semantic], []
    )
    for broken in [original[:11], [original[0]] * 12]:
        monkeypatch.setattr(gate.hybrid_retrieval, "_fuse", MagicMock(return_value=broken))
        with pytest.raises(ValueError, match="12 unique"):
            gate.replay_candidates(benchmark.datasets[0].cases[0].query, saved)


def test_cli_publishes_summary_and_report_without_credentials(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    summary, output = tmp_path / "summary.md", tmp_path / "report.json"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(sys, "argv", ["retrieval_regression", "--output", str(output)])
    gate.main()
    text = summary.read_text()
    assert "PASSED" in text and "73/73" in text
    assert "Precision@12 and MRR@12 are monitoring only" in text
    assert "penguin: R03, R04, R10, R18" in text
    assert json.loads(output.read_text())["status"] == "passed"
    assert "PASSED" in capsys.readouterr().out


def test_cli_fails_with_summary_when_fixtures_are_missing(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "retrieval_regression",
            "--benchmark",
            str(tmp_path / "missing"),
            "--summary",
            str(summary),
        ],
    )
    with pytest.raises(SystemExit) as error:
        gate.main()
    assert error.value.code == 1
    assert "FAILED" in summary.read_text() and "FileNotFoundError" in summary.read_text()


def test_ci_gate_is_required_by_ci_status_and_paid_gates_stay_disabled():
    content = Path(".github/workflows/ci.yml").read_text()
    standard, paid = content.split("  ai-evaluations:")
    assert "uv run python -m trainly.retrieval_regression" in standard
    assert "  ci-status:" in standard and "    needs: checks" in standard
    assert "    needs: [checks, live-retrieval]" in standard
    assert "python src/trainly/retrieval_ci.py status" in standard
    assert "false &&" in paid


@pytest.mark.parametrize("failure", ["missing", "nonfinite", "boolean", "identity"])
def test_invalid_frozen_baseline_fails(tmp_path, failure):
    data = json.loads(gate.BASELINE.read_text())
    if failure == "missing":
        data["metrics"].pop("apple")
    elif failure == "nonfinite":
        data["metrics"]["fist"]["mrr_at_12"] = float("nan")
    elif failure == "boolean":
        data["metrics"]["fist"]["mrr_at_12"] = True
    else:
        data["benchmark_sha256"] = "0" * 64
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        gate.load_baseline(gate.BENCHMARK, path)


def test_monitoring_changes_warn_without_blocking_evaluation(monkeypatch):
    original = gate.score_case

    def monitoring_decline(case, ranked):
        return {**original(case, ranked), "precision_at_12": 0.0, "mrr_at_12": 0.0}

    monkeypatch.setattr(gate, "score_case", monitoring_decline)
    report = gate.evaluate()
    assert report["status"] == "passed" and report["errors"] == []
    assert len(report["warnings"]) == 6
