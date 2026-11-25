"""Deterministic metric and report checks with mocked retrieval/provider boundaries."""

import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from trainly import retrieval_evaluation as evaluation


@pytest.fixture
def case():
    return evaluation.EvaluationCase(
        question="Which fields describe an event?",
        source_id="technical",
        edition="",
        pdf_sha256="a" * 64,
        candidate_relevant_chunk_ids=["chunk-1", "chunk-2", "chunk-3"],
        essential_chunk_ids=["chunk-1", "chunk-2"],
        k=5,
        review_status="human_reviewed",
    )


def test_metrics_respect_original_ranks_cutoff_and_duplicate_slots():
    ranked = ["other", "chunk-1", "chunk-1", "chunk-2", "chunk-3"]
    relevant = ["chunk-1", "chunk-1", "chunk-2", "chunk-3"]
    assert evaluation.recall_at_k(ranked, relevant, 3) == pytest.approx(1 / 3)
    assert evaluation.precision_at_k(ranked, relevant, 3) == pytest.approx(1 / 3)
    assert evaluation.reciprocal_rank(ranked, relevant, 3) == 0.5
    assert evaluation.recall_at_k(ranked, relevant, 5) == 1.0
    assert evaluation.precision_at_k(ranked, relevant, 5) == 0.6
    assert evaluation.reciprocal_rank(ranked, relevant, 1) == 0.0


@pytest.mark.parametrize("ranked", [[], ["chunk-10"], ["CHUNK-1"]])
def test_empty_or_nonmatching_results(ranked):
    assert evaluation.recall_at_k(ranked, ["chunk-1"], 5) == 0.0
    assert evaluation.precision_at_k(ranked, ["chunk-1"], 5) == 0.0
    assert evaluation.reciprocal_rank(ranked, ["chunk-1"], 5) == 0.0


def test_short_results_use_k_for_precision_and_zero_for_empty_relevance():
    assert evaluation.precision_at_k(["a"], ["a", "b"], 5) == 0.2
    assert evaluation.recall_at_k(["a"], ["a", "b"], 5) == 0.5
    assert evaluation.recall_at_k(["a"], [], 5) == 0.0
    assert evaluation.precision_at_k(["a"], [], 5) == 0.0
    assert evaluation.reciprocal_rank(["a"], [], 5) == 0.0
    assert evaluation.mean_reciprocal_rank([1.0, 0.5, 0.0]) == 0.5
    assert evaluation.mean_reciprocal_rank([]) == 0.0


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_cutoffs(k):
    for metric in (evaluation.recall_at_k, evaluation.precision_at_k, evaluation.reciprocal_rank):
        with pytest.raises(ValueError, match="positive integer"):
            metric(["a"], ["a"], k)


def test_case_reuses_retrieval_with_exact_source_version_filter(case):
    store = MagicMock()
    version = evaluation.source_version(case)
    store.similarity_search_with_relevance_scores.return_value = [
        (Document(page_content="Evidence", metadata={**version, "chunk_id": chunk_id}), 0.9)
        for chunk_id in ("other", "chunk-3", "chunk-1", "chunk-1")
    ]
    result = evaluation.evaluate_case(case, store)

    assert result["ranked_chunk_ids"] == ["other", "chunk-3", "chunk-1", "chunk-1"]
    assert result["recall_at_k"] == pytest.approx(2 / 3)
    assert result["precision_at_k"] == 0.4
    assert result["reciprocal_rank"] == 0.5
    assert result["essential_evidence_coverage_at_k"] == 0.5
    assert result["missing_essential_chunk_ids"] == ["chunk-2"]
    arguments = store.similarity_search_with_relevance_scores.call_args
    assert arguments.args == (case.question,)
    assert arguments.kwargs["k"] == 5
    assert arguments.kwargs["filter"]["$and"][1] == {"$or": [version]}


@pytest.mark.parametrize("field", ["source_id", "edition", "pdf_sha256"])
def test_wrong_source_version_cannot_receive_credit(case, field):
    chunk = {**evaluation.source_version(case), "chunk_id": "chunk-1", field: "different"}
    with patch.object(evaluation, "retrieve_chunks", return_value=[chunk]):
        result = evaluation.evaluate_case(case, MagicMock())
    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert result["metrics"] is None
    assert "recall_at_k" not in result


def test_successful_empty_retrieval_is_scored_but_request_failure_is_not(case):
    with patch.object(evaluation, "retrieve_chunks", return_value=[]):
        empty = evaluation.evaluate_case(case, MagicMock())
    assert empty["status"] == "ok"
    assert empty["recall_at_k"] == empty["precision_at_k"] == 0.0
    assert empty["essential_evidence_coverage_at_k"] == empty["reciprocal_rank"] == 0.0
    assert empty["missing_essential_chunk_ids"] == case.essential_chunk_ids
    with patch.object(evaluation, "retrieve_chunks", side_effect=TimeoutError("private detail")):
        failure = evaluation.evaluate_case(case, MagicMock())
    group = evaluation.aggregate_by_cutoff([empty, failure])[0]
    assert group["successful_case_count"] == group["failed_case_count"] == 1
    assert group["macro_average"]["recall_at_k"] == group["mrr_at_k"] == 0.0
    assert "private detail" not in json.dumps(failure)
    assert evaluation.aggregate_by_cutoff([failure])[0]["mrr_at_k"] is None
    assert evaluation.aggregate_by_cutoff([]) == []


def test_report_serialization_and_mixed_k_aggregation(case, tmp_path):
    second = case.model_copy(update={"question": "A second query", "k": 10})
    version = evaluation.source_version(case)
    rankings = [
        [{**version, "chunk_id": "chunk-1"}],
        [{**version, "chunk_id": "other"}, {**version, "chunk_id": "chunk-2"}],
    ]
    with patch.object(evaluation, "retrieve_chunks", side_effect=rankings) as retrieve:
        report = evaluation.build_report([case, second], MagicMock(), "chosen_schema")
    assert [call.kwargs["top_k"] for call in retrieve.call_args_list] == [5, 10]
    assert report["source_versions"] == [version]
    assert report["retrieval_configuration"]["schema"] == "chosen_schema"
    assert report["evaluation_date"] == report["evaluated_at_utc"][:10]
    groups = report["aggregates_by_cutoff"]
    assert [group["k"] for group in groups] == [5, 10]
    assert [group["mrr_at_k"] for group in groups] == [1.0, 0.5]
    assert [group["macro_average"]["precision_at_k"] for group in groups] == [0.2, 0.1]
    assert groups[0]["macro_average"]["recall_at_k"] == pytest.approx(1 / 3)
    assert report["cases"][1]["missing_essential_chunk_ids"] == ["chunk-1"]
    output = tmp_path / "nested" / "report.json"
    evaluation.save_report(report, output)
    assert json.loads(output.read_text()) == report


def test_missing_indexed_label_blocks_live_run_before_queries(case):
    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = [("chunk-1",)]
    with patch.object(evaluation, "connect_database") as connect:
        connect.return_value.__enter__.return_value = connection
        with pytest.raises(ValueError, match="Labels missing"):
            evaluation.verify_indexed_labels([case], "existing")
    assert connection.execute.call_args_list[0].args == ("BEGIN READ ONLY",)
    query, parameters = connection.execute.call_args_list[1].args
    assert '"existing"."trainly_vectors"' in query.as_string()
    assert parameters == (case.source_id, "", case.pdf_sha256, evaluation.MODEL)


@pytest.mark.parametrize(
    "update",
    [
        {"review_status": "pending_human_review"},
        {"essential_chunk_ids": ["unknown"]},
        {"candidate_relevant_chunk_ids": ["chunk-1", "chunk-1"]},
        {"essential_chunk_ids": []},
        {"question": " "},
        {"k": True},
    ],
)
def test_invalid_or_unapproved_cases_are_rejected(case, update):
    with pytest.raises(ValidationError):
        evaluation.EvaluationCase.model_validate({**case.model_dump(), **update})


def test_case_loading_rejects_empty_or_duplicate_questions(case, tmp_path):
    path = tmp_path / "cases.json"
    for records in ([], [case.model_dump(), case.model_dump()]):
        path.write_text(json.dumps(records))
        with pytest.raises(ValueError, match="distinct questions"):
            evaluation.load_cases(path)


def test_human_approved_dataset_keeps_optional_evidence_and_timeline_cutoff():
    cases = evaluation.load_cases(evaluation.DEFAULT_CASES)
    assert [case.k for case in cases] == [5, 5, 5, 5, 10]
    expected = [
        [7, 8],
        [13, 15],
        [17, 18, 19, 21],
        [25, 26, 29, 31],
        [34, 35, 36, 37, 39, 40, 41, 42],
    ]
    for case, suffixes in zip(cases, expected, strict=True):
        assert [int(value.rsplit(":", 1)[1]) for value in case.essential_chunk_ids] == suffixes
    assert [len(case.candidate_relevant_chunk_ids) for case in cases] == [8, 9, 8, 7, 10]
    assert len(cases[-1].essential_chunk_ids) == 8
