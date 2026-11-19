"""Test presentation planning with technical lesson content and mocked model calls."""

import json
from unittest.mock import MagicMock

import pytest
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from trainly.lesson import Lesson
from trainly.presentation import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    PresentationPlan,
    ScreenPresentation,
    plan_presentation,
)
from trainly.training_design import SlideOutline, SourceCitation


@pytest.fixture
def lesson():
    citation = SourceCitation(
        source_id="technical-fixture",
        edition="revision-a",
        pdf_sha256="a" * 64,
        chunk_id="technical-fixture:1",
        source_pages=[2],
        section_headings=["Orientation"],
        source_item_refs=["#/texts/1"],
    )
    return Lesson(
        title="Technical fixture orientation",
        target_audience="Technical staff",
        learning_objectives=["Recognize the supplied fixture guidance."],
        screens=[
            SlideOutline(title=title, key_teaching_points=[text], citations=[citation])
            for title, text in [
                ("Overview", "The fixture has a labeled connector."),
                ("Schedule", "Inspect at 09:00 and again at 12:00."),
                ("Sequence", "First inspect the label; then locate the connector."),
                ("Comparison", "Connector A is round; connector B is square."),
            ]
        ],
        status="incomplete",
        evidence_gaps=["No maintenance procedure supplied."],
    )


@pytest.fixture
def model():
    return MagicMock(spec=ChatOpenAI)


def test_one_structured_call_references_screens_without_changing_lesson(lesson, model):
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=index, presentation_type=presentation_type)
            for index, presentation_type in enumerate(
                ["explanation", "timeline", "step_by_step_process", "comparison"], start=1
            )
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = expected
    before = lesson.model_dump()

    result = plan_presentation(lesson, model)

    assert result == expected
    model.with_structured_output.assert_called_once_with(
        PresentationPlan, method="json_schema", strict=True
    )
    model.with_structured_output.return_value.invoke.assert_called_once()
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    assert messages[0] == ("system", SYSTEM_PROMPT)
    assert json.loads(messages[1][1]) == {"prompt_version": PROMPT_VERSION, "lesson": before}
    assert lesson.model_dump() == before
    assert PresentationPlan.model_validate_json(result.model_dump_json()) == result
    for reference, screen in zip(result.screens, lesson.screens, strict=True):
        assert lesson.screens[reference.screen_number - 1] is screen
        assert set(reference.model_dump()) == {"screen_number", "presentation_type"}


@pytest.mark.parametrize("references", [[1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 2, 4], [2, 1, 3, 4]])
def test_missing_extra_duplicate_or_reordered_screens_are_rejected(lesson, model, references):
    model.with_structured_output.return_value.invoke.return_value = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=number, presentation_type="explanation")
            for number in references
        ]
    )

    with pytest.raises(ValueError, match="every lesson screen once, in order"):
        plan_presentation(lesson, model)
    model.with_structured_output.return_value.invoke.assert_called_once()


@pytest.mark.parametrize(
    "change",
    [
        {"screen_number": 0},
        {"screen_number": True},
        {"screen_number": "1"},
        {"presentation_type": "quiz"},
        {"teaching_content": "Unapproved rewrite"},
        {"citations": []},
    ],
)
def test_screen_schema_rejects_invalid_types_and_content_fields(change):
    with pytest.raises(ValidationError):
        ScreenPresentation.model_validate(
            {"screen_number": 1, "presentation_type": "explanation", **change}
        )


def test_empty_presentation_plan_is_rejected():
    with pytest.raises(ValidationError):
        PresentationPlan(screens=[])


@pytest.mark.parametrize("response", [None, {}, "not structured output"])
def test_unvalidated_model_output_is_rejected(lesson, model, response):
    model.with_structured_output.return_value.invoke.return_value = response
    with pytest.raises(ValueError, match="validated PresentationPlan"):
        plan_presentation(lesson, model)
    model.with_structured_output.return_value.invoke.assert_called_once()


def test_provider_failure_propagates_without_custom_retry(lesson, model):
    model.with_structured_output.return_value.invoke.side_effect = RuntimeError("Provider failure")
    with pytest.raises(RuntimeError, match="Provider failure"):
        plan_presentation(lesson, model)
    model.with_structured_output.return_value.invoke.assert_called_once()
