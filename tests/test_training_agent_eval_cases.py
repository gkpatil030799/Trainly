"""Check evaluation data contracts and links without running a model or retrieval."""

import json
from pathlib import Path

import pytest

from trainly.training_design import SourceCitation, TrainingRequest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def dataset():
    return json.loads((FIXTURES / "dimensional_modeling_training_agent_cases.json").read_text())


def test_five_approved_cases_reuse_training_request_contract(dataset):
    cases = dataset["cases"]
    assert len(cases) == len({case["case_id"] for case in cases}) == 5
    assert len({case["request"]["topic"] for case in cases}) == 5
    assert dataset["review_status"] == "human_reviewed"
    assert dataset["scenario_assumptions"]["review_status"] == "human_reviewed"
    for case in cases:
        request = TrainingRequest.model_validate(case["request"])
        assert request.model_dump(exclude_unset=True) == case["request"]
        assert case["review_status"] == "human_reviewed"
        assert case["limitations"]
        assert set(case["review_rubric_categories"]) == set(dataset["review_rubric"])


def test_evidence_preserves_approved_retrieval_ids_and_exact_source_versions(dataset):
    approved = json.loads((FIXTURES / "dimensional_modeling_retrieval_cases.json").read_text())
    for case, original in zip(dataset["cases"], approved, strict=True):
        source = case["request"]["selected_sources"][0]
        assert source == {key: original[key] for key in ("source_id", "edition", "pdf_sha256")}
        assert original["review_status"] == "human_reviewed"
        assert case["essential_chunk_ids"] == original["essential_chunk_ids"]
        assert case["retrieval_reference_question"] == original["question"]
        assert case["supporting_chunk_ids"] == [
            entry["chunk_id"]
            for entry in original["evidence_excerpt"]
            if entry["classification"] == "supporting_optional_context"
        ]
        ids = [entry["citation"]["chunk_id"] for entry in case["evidence"]]
        assert ids == original["candidate_relevant_chunk_ids"]
        assert len(ids) == len(set(ids))
        assert set(case["essential_chunk_ids"]).isdisjoint(case["supporting_chunk_ids"])
        for entry, old in zip(case["evidence"], original["evidence_excerpt"], strict=True):
            citation = SourceCitation.model_validate(entry["citation"])
            assert all(getattr(citation, key) == value for key, value in source.items())
            assert citation.source_pages == old["source_pages"]
            assert entry["evidence_role"] == old["classification"]
            assert entry["excerpts"] == [old["text"], *old.get("additional_excerpts", [])]
            assert entry["review_status"] == "human_reviewed"


def test_objectives_and_conditions_point_to_existing_case_evidence(dataset):
    for case in dataset["cases"]:
        evidence_ids = {entry["citation"]["chunk_id"] for entry in case["evidence"]}
        concept_ids = set()
        for number, concept in enumerate(case["required_concepts"], start=1):
            assert concept["objective_id"] == f"{case['case_id']}:objective-{number}"
            assert concept["learning_objective"].strip()
            assert concept["evidence_chunk_ids"]
            assert set(concept["evidence_chunk_ids"]) <= evidence_ids
            assert concept["review_status"] == "human_reviewed"
            concept_ids.update(concept["evidence_chunk_ids"])
        assert set(case["essential_chunk_ids"]) <= concept_ids
        for condition in case["expected_factual_conditions"]:
            assert condition["expectation"].strip()
            assert condition["evidence_chunk_ids"]
            assert set(condition["evidence_chunk_ids"]) <= evidence_ids
            assert condition["review_status"] == "human_reviewed"


def test_rubric_is_unscored_and_records_audit_observability_limits(dataset):
    assert set(dataset["review_rubric"]) == {"grounding", "completeness", "tool_efficiency"}
    criteria = [criterion for group in dataset["review_rubric"].values() for criterion in group]
    assert len({criterion["criterion_id"] for criterion in criteria}) == len(criteria)
    for criterion in criteria:
        assert criterion["review_question"].strip()
        assert criterion["audit_fields"]
        assert criterion["review_status"] == "pending_human_review"
    assert dataset["observability_limitations"]
    assert dataset["audit_reference"]["optional_fields"] == ["proposed_plan", "revised_plan"]
    assert dataset["retrieval_label_provenance"]["review_status"] == "human_reviewed"

    def check_no_outcomes(value):
        if isinstance(value, dict):
            assert (
                not {"score", "scores", "expected_answer", "expected_plan", "final_plan"}
                & value.keys()
            )
            for child in value.values():
                check_no_outcomes(child)
        elif isinstance(value, list):
            for child in value:
                check_no_outcomes(child)

    check_no_outcomes(dataset)
