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
    resolve_screen_presentation,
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
            for index, presentation_type in enumerate(["explanation"] * 4, start=1)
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
        assert set(reference.model_dump()) == {
            "screen_number",
            "presentation_type",
            "point_indices",
            "comparison_groups",
            "shared_point_indices",
        }


@pytest.mark.parametrize(
    "title,points",
    [
        (
            "Steps 7–8 — Inspect and validate the fixture",
            [
                "Step 7: Connect the fixture to its labeled port.",
                "Inspect the connection; use settings supported by the fixture model.",
                "Step 8: Investigate failed checks before declaring the fixture ready.",
            ],
        ),
        (
            "Fixture validation guidance",
            [
                "Check the label matches the connector.",
                "The sample readings are illustrative, not universal acceptance limits.",
                "Review discrepancies before presenting the fixture as ready.",
            ],
        ),
    ],
)
def test_process_guardrails_reach_planner_without_rewriting_risky_screens(
    lesson, model, title, points
):
    """Check prompt delivery and preservation, not a mocked model's semantic judgment."""
    lesson.screens = [lesson.screens[0].model_copy(deep=True)]
    lesson.screens[0].title = title
    lesson.screens[0].key_teaching_points = points
    before = lesson.model_dump()
    model.with_structured_output.return_value.invoke.return_value = PresentationPlan(
        screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
    )

    plan_presentation(lesson, model)

    model.with_structured_output.return_value.invoke.assert_called_once()
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    prompt = messages[0][1]
    assert "each complete point must represent one distinct action" in prompt
    assert "meaningful sequence" in prompt
    assert "renderer automatically labels points Step 1–N" in prompt
    assert "conflict with instructional step numbers already in the title or points" in prompt
    assert "Prefer explanation for mixed procedural guidance, validation checks" in prompt
    assert json.loads(messages[1][1])["lesson"] == before
    assert lesson.model_dump() == before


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


@pytest.mark.parametrize(
    "kind,indices,groups,shared,count,valid",
    [
        ("timeline", [1, 2], [], [], 2, True),
        ("step_by_step_process", [1, 2], [], [], 2, True),
        ("comparison", [], [[1], [2]], [], 2, True),
        ("comparison", [], [[1], [3]], [2], 3, True),
        ("timeline", [], [], [], 2, False),
        ("timeline", [2, 1], [], [], 2, False),
        ("timeline", [1, 1], [], [], 2, False),
        ("timeline", [1, 3], [], [], 2, False),
        ("timeline", [1], [], [], 1, False),
        ("step_by_step_process", [1], [], [], 2, False),
        ("step_by_step_process", [2, 1], [], [], 2, False),
        ("comparison", [], [[1], [2]], [2], 3, False),
        ("comparison", [], [[1]], [2], 2, False),
        ("comparison", [], [[1], []], [2], 2, False),
        ("comparison", [], [[1], [3]], [], 3, False),
        ("comparison", [], [[1], [2]], [4, 3], 4, False),
        ("comparison", [], [[2, 1], [3]], [], 3, False),
        ("comparison", [1, 2], [[1], [2]], [], 2, False),
    ],
)
def test_complete_structures_or_explanation_fallback(kind, indices, groups, shared, count, valid):
    reference = ScreenPresentation(
        screen_number=1,
        presentation_type=kind,
        point_indices=indices,
        comparison_groups=groups,
        shared_point_indices=shared,
    )
    before = reference.model_dump()
    result = resolve_screen_presentation(reference, 1, count)
    assert result.presentation_type == (kind if valid else "explanation")
    if valid:
        assert result == reference
    else:
        assert result.point_indices == result.comparison_groups == result.shared_point_indices == []
    assert reference.model_dump() == before


def test_existing_plans_load_but_do_not_invent_specialized_structures():
    plan = PresentationPlan.model_validate_json(
        '{"screens":[{"screen_number":1,"presentation_type":"timeline"}]}'
    )
    assert resolve_screen_presentation(plan.screens[0], 1, 2).presentation_type == "explanation"
    assert resolve_screen_presentation(None, 1, 2).presentation_type == "explanation"


def test_same_planning_call_returns_valid_groups_and_order_without_content_changes(lesson, model):
    lesson.screens = [lesson.screens[0].model_copy(deep=True) for _ in range(3)]
    lesson.screens[0].key_teaching_points = [
        "At 09:00 inspect the label.",
        "At 12:00 inspect the connector.",
    ]
    lesson.screens[1].key_teaching_points = [
        "First disconnect the fixture.",
        "Then inspect its label.",
    ]
    lesson.screens[2].key_teaching_points = [
        "Connector A is round.",
        "Connector B is square.",
        "Keep both dry.",
    ]
    before = lesson.model_dump()
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type="timeline", point_indices=[1, 2]),
            ScreenPresentation(
                screen_number=2, presentation_type="step_by_step_process", point_indices=[1, 2]
            ),
            ScreenPresentation(
                screen_number=3,
                presentation_type="comparison",
                comparison_groups=[[1], [2]],
                shared_point_indices=[3],
            ),
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = expected
    assert plan_presentation(lesson, model) == expected
    model.with_structured_output.return_value.invoke.assert_called_once()
    assert lesson.model_dump() == before


def test_incomplete_ai_layout_falls_back_without_retry_or_content_loss(lesson, model):
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=i, presentation_type="timeline", point_indices=[2])
            for i in range(1, 5)
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = expected
    before = lesson.model_dump()
    result = plan_presentation(lesson, model)
    assert all(screen.presentation_type == "explanation" for screen in result.screens)
    model.with_structured_output.return_value.invoke.assert_called_once()
    assert lesson.model_dump() == before
