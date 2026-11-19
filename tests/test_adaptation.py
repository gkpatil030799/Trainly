"""Test meaning checks and original-screen fallback with technical fixtures."""

import json
from unittest.mock import MagicMock

import pytest
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from trainly.adaptation import (
    AdaptedContent,
    MeaningReview,
    check_meaning_preservation,
    propose_screen_adaptation,
    verify_adapted_screen,
)
from trainly.training_design import SlideOutline, SourceCitation
from trainly.training_validation import GroundingReview, PointReview, citation_key


@pytest.fixture
def screen():
    return SlideOutline(
        title="Technical preparation",
        key_teaching_points=[
            "If labeled, inspect the fixture within 2 hours, except sealed units.",
            "A tray or a rack may be used.",
        ],
        citations=[
            SourceCitation(
                source_id="technical-fixture",
                edition="revision-a",
                pdf_sha256="a" * 64,
                chunk_id="technical-fixture:1",
                title="Technical guide",
                source_pages=[2],
                source_item_refs=["#/texts/1"],
                url="https://example.com/fixture.pdf",
            )
        ],
    )


@pytest.fixture
def evidence(screen):
    citation = screen.citations[0]
    return {
        citation_key(citation): {
            **citation.model_dump(),
            "text": " ".join(screen.key_teaching_points),
        }
    }


@pytest.fixture
def adapted_points():
    return [
        "Inspect a labeled fixture within 2 hours. Sealed units are exempt.",
        "You may use either a tray or a rack.",
    ]


@pytest.fixture
def meaning():
    return MeaningReview(
        meaning_preserved=True,
        omitted_facts=[],
        altered_facts=[],
        added_claims=[],
        reason="Both points preserve the original facts and qualifications.",
    )


@pytest.fixture
def grounding():
    return GroundingReview(
        points=[
            PointReview(
                point_id=str(index),
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                supported=True,
                reason="Supported by the technical fixture.",
            )
            for index in range(2)
        ]
    )


@pytest.fixture
def model(meaning, grounding):
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.side_effect = [meaning, grounding]
    return model


def test_valid_simplification_uses_separate_checks_and_preserves_sources(
    screen, evidence, adapted_points, model
):
    before = screen.model_dump()
    result = verify_adapted_screen(screen, adapted_points, evidence, model)

    assert result.key_teaching_points == adapted_points
    assert result.title == screen.title
    assert result.citations == screen.citations
    assert screen.model_dump() == before
    calls = model.with_structured_output.call_args_list
    assert [call.args[0] for call in calls] == [MeaningReview, GroundingReview]
    assert all(call.kwargs == {"method": "json_schema", "strict": True} for call in calls)
    messages = model.with_structured_output.return_value.invoke.call_args_list
    pairs = json.loads(messages[0].args[0][1][1])["points"]
    assert pairs == [
        {"point_number": i + 1, "original": before, "adapted": after}
        for i, (before, after) in enumerate(
            zip(screen.key_teaching_points, adapted_points, strict=True)
        )
    ]
    source_checks = json.loads(messages[1].args[0][1][1])
    assert all(entry["evidence"] == list(evidence.values()) for entry in source_checks)
    result.citations.clear()
    result.key_teaching_points.append("Local edit.")
    assert screen.model_dump() == before


@pytest.mark.parametrize("issue", ["omitted_facts", "altered_facts", "added_claims", "negative"])
def test_failed_meaning_check_returns_original_and_skips_grounding(
    screen, evidence, adapted_points, model, meaning, issue
):
    if issue == "negative":
        meaning.meaning_preserved = False
    else:
        setattr(meaning, issue, ["The adaptation changes a fact or qualification."])
    result = verify_adapted_screen(screen, adapted_points, evidence, model)
    assert result.model_dump() == screen.model_dump()
    assert result is not screen
    assert model.with_structured_output.return_value.invoke.call_count == 1


@pytest.mark.parametrize(
    "change",
    [
        {"supported": False},
        {"evidence_sufficient": False},
        {"missing_conditions": ["Exception omitted"]},
    ],
)
def test_source_failure_returns_whole_original_despite_positive_meaning_review(
    screen, evidence, adapted_points, model, grounding, change
):
    for field, value in change.items():
        setattr(grounding.points[1], field, value)
    assert verify_adapted_screen(screen, adapted_points, evidence, model) == screen
    assert model.with_structured_output.return_value.invoke.call_count == 2


@pytest.mark.parametrize("points", [[], ["Only one point."], [" ", "An option."]])
def test_empty_blank_or_dropped_points_fall_back_before_any_call(screen, evidence, model, points):
    assert verify_adapted_screen(screen, points, evidence, model) == screen
    model.with_structured_output.assert_not_called()


@pytest.mark.parametrize("problem", ["missing", "blank", "wrong_version", "no_citations"])
def test_missing_cited_evidence_skips_both_checks(screen, evidence, adapted_points, model, problem):
    if problem == "missing":
        evidence.clear()
    elif problem == "blank":
        next(iter(evidence.values()))["text"] = " "
    elif problem == "wrong_version":
        screen.citations[0] = screen.citations[0].model_copy(update={"pdf_sha256": "b" * 64})
    else:
        screen.citations = []
    assert verify_adapted_screen(screen, adapted_points, evidence, model) == screen
    model.with_structured_output.assert_not_called()


@pytest.mark.parametrize("response", [None, {}, OpenAIError("Provider unavailable")])
def test_invalid_meaning_output_or_provider_error_falls_back(
    screen, evidence, adapted_points, model, response
):
    model.with_structured_output.return_value.invoke.side_effect = [response]
    assert verify_adapted_screen(screen, adapted_points, evidence, model) == screen
    assert model.with_structured_output.return_value.invoke.call_count == 1


@pytest.mark.parametrize("response", [None, GroundingReview(points=[]), OpenAIError("Unavailable")])
def test_invalid_grounding_or_provider_error_falls_back(
    screen, evidence, adapted_points, model, meaning, response
):
    model.with_structured_output.return_value.invoke.side_effect = [meaning, response]
    assert verify_adapted_screen(screen, adapted_points, evidence, model) == screen
    assert model.with_structured_output.return_value.invoke.call_count == 2


def test_meaning_review_only_makes_one_call(screen, adapted_points, meaning):
    adapted = screen.model_copy(update={"key_teaching_points": adapted_points})
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.return_value = meaning
    assert check_meaning_preservation(screen, adapted, model) == meaning
    model.with_structured_output.return_value.invoke.assert_called_once()


def test_proposal_is_one_structured_call_for_the_target_audience(screen, adapted_points):
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.return_value = AdaptedContent(
        key_teaching_points=adapted_points
    )
    before = screen.model_dump()
    result = propose_screen_adaptation(screen, "New technicians", model)
    assert result.key_teaching_points == adapted_points
    model.with_structured_output.assert_called_once_with(
        AdaptedContent, method="json_schema", strict=True
    )
    model.with_structured_output.return_value.invoke.assert_called_once()
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    assert json.loads(messages[1][1])["target_audience"] == "New technicians"
    assert json.loads(messages[1][1])["teaching_points"] == screen.key_teaching_points
    assert screen.model_dump() == before


@pytest.mark.parametrize(
    "response", [None, AdaptedContent(key_teaching_points=["Dropped a point."])]
)
def test_invalid_proposal_or_changed_point_count_is_rejected(screen, response):
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.return_value = response
    with pytest.raises(ValueError):
        propose_screen_adaptation(screen, "New technicians", model)
