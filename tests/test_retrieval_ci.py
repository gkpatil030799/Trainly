"""Retrieval trigger paths and final CI status are pure and fail closed."""

import json
import sys
from unittest.mock import MagicMock

import pytest

from trainly import retrieval_ci as ci


@pytest.mark.parametrize(
    "path",
    [
        "src/trainly/retrieval.py",
        "src/trainly/hybrid_retrieval.py",
        "src/trainly/embeddings.py",
        "src/trainly/parsing.py",
        "src/trainly/chunking.py",
        "src/trainly/ingestion.py",
        "src/trainly/versioning.py",
        "src/trainly/database.py",
        "src/trainly/pipeline.py",
        "src/trainly/document_upload.py",
        "src/trainly/uploaded_sources.py",
        "src/trainly/knowledge_bases.py",
        "src/trainly/knowledge_base_documents.py",
        "src/trainly/training_tools.py",
        "src/trainly/training_design.py",
        "src/trainly/retrieval_regression.py",
        "src/trainly/retrieval_live.py",
        "src/trainly/retrieval_evaluation.py",
        "src/trainly/retrieval_ci.py",
        "src/trainly/config.py",
        "src/trainly/schema.sql",
        "src/trainly/tracing.py",
        "migrations/new.sql",
        "pyproject.toml",
        "uv.lock",
        "docker-compose.yml",
        "tests/fixtures/retrieval_benchmark_v2.json",
        "tests/fixtures/retrieval_replay_v2.json",
        "tests/fixtures/retrieval_baseline_v2.json",
        "tests/test_retrieval_live.py",
        ".github/workflows/ci.yml",
    ],
)
def test_relevant_paths_trigger(path):
    assert ci.retrieval_paths([path]) == [path]


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/live-retrieval-ci.md",
        "src/trainly/home_ui.py",
        "src/trainly/learner_ui.py",
        "src/trainly/upload_ui.py",
        "src/trainly/api_client.py",
        "src/trainly/training_agent.py",
        "src/trainly/training_workflow.py",
        "src/trainly/training_judge.py",
        "src/trainly/presentation.py",
        "src/trainly/adaptation.py",
        "tests/test_home_ui.py",
        "tests/test_training_agent.py",
        ".github/workflows/ui-preview.yml",
    ],
)
def test_unrelated_ui_docs_and_training_only_changes_do_not_trigger(path):
    assert ci.retrieval_paths([path]) == []


def test_diff_handles_deleted_and_both_sides_of_renames_without_reading_files(monkeypatch):
    output = b"src/trainly/retrieval.py\0docs/renamed.py\0src/trainly/embeddings.py\0"
    diff = MagicMock(return_value=output)
    monkeypatch.setattr(ci.subprocess, "check_output", diff)
    paths = ci.changed_paths("base", "head")
    assert ci.retrieval_paths(paths) == ["src/trainly/embeddings.py", "src/trainly/retrieval.py"]
    diff.assert_called_once_with(
        [
            "git",
            "diff",
            "--name-only",
            "--no-renames",
            "-z",
            "base...head",
        ]
    )


@pytest.mark.parametrize(
    "event,changed,checks,live,passed",
    [
        ("pull_request", "true", "success", "success", True),
        ("pull_request", "false", "success", "skipped", True),
        ("push", "", "success", "skipped", True),
        ("pull_request", "true", "success", "skipped", False),
        ("pull_request", "true", "success", "cancelled", False),
        ("pull_request", "true", "success", "failure", False),
        ("pull_request", "true", "success", "", False),
        ("pull_request", "true", "failure", "skipped", False),
        ("pull_request", "false", "cancelled", "skipped", False),
        ("pull_request", "false", "skipped", "skipped", False),
        ("pull_request", "", "success", "skipped", False),
        ("pull_request", "unknown", "success", "success", False),
        ("pull_request", "false", "success", "success", False),
        ("unknown", "", "success", "skipped", False),
    ],
)
def test_final_status_requires_applicable_success(event, changed, checks, live, passed):
    assert (not ci.status_errors(event, changed, checks, live)) == passed


def test_detect_outputs_and_summary_are_safe_and_include_trigger_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["retrieval_ci", "detect"])
    output, summary = tmp_path / "outputs", tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("CI_EVENT", "pull_request")
    monkeypatch.setenv("BASE_SHA", "base")
    monkeypatch.setenv("HEAD_SHA", "head")
    monkeypatch.setattr(ci, "changed_paths", lambda *args: ["src/trainly/retrieval.py"])
    ci.main()
    assert "retrieval_changed=true" in output.read_text()
    assert "Retrieval-related PR (1 changed paths)" in summary.read_text()
    assert "src/trainly/retrieval.py" in summary.read_text()


def test_push_preserves_offline_checks_without_live_diff(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["retrieval_ci", "detect"])
    monkeypatch.setenv("CI_EVENT", "push")
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    diff = MagicMock(side_effect=AssertionError("Push must not require a PR diff"))
    monkeypatch.setattr(ci, "changed_paths", diff)
    ci.main()
    assert "retrieval_changed=false" in output.read_text()
    diff.assert_not_called()


def test_status_cli_fails_when_required_job_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["retrieval_ci", "status"])
    for key, value in {
        "CI_EVENT": "pull_request",
        "RETRIEVAL_CHANGED": "true",
        "CHECKS_RESULT": "success",
        "LIVE_RESULT": "skipped",
    }.items():
        monkeypatch.setenv(key, value)
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    with pytest.raises(SystemExit) as error:
        ci.main()
    assert error.value.code == 1
    assert (
        "FAILED" in summary.read_text() and "expected success, got skipped" in summary.read_text()
    )


def test_baseline_is_separate_from_replay_and_has_no_candidate_data():
    from trainly import retrieval_regression as shared

    data = json.loads(shared.BASELINE.read_text())
    assert set(data) == {"benchmark_version", "benchmark_sha256", "metrics"}
    assert shared.load_baseline()["overall"]["complete_evidence_rate"] == pytest.approx(59 / 73)
