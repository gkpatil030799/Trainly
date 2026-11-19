"""Test deterministic conversion with technical content, not regulatory fixtures."""

import pytest
from pydantic import ValidationError

from trainly.lesson import training_plan_to_lesson
from trainly.training_design import SlideOutline, TrainingModule, TrainingPlan


@pytest.fixture
def plan():
    return TrainingPlan(
        title="Technical fixture orientation",
        overview="Review the supplied technical diagram.",
        learning_objectives=["Identify the labeled components."],
        modules=[
            TrainingModule(
                title=title,
                estimated_duration_minutes=duration,
                slides=[SlideOutline(title=title, key_teaching_points=[point])],
            )
            for title, duration, point in [
                ("Introduction", 2, "Review the fixture diagram."),
                ("Components", 3, "Locate the labeled connector."),
            ]
        ],
    )


def test_conversion_preserves_order_and_sums_known_durations(plan):
    lesson = training_plan_to_lesson(plan, "Technical staff")

    assert lesson.title == plan.title
    assert lesson.target_audience == "Technical staff"
    assert lesson.learning_objectives == plan.learning_objectives
    assert [screen.model_dump() for screen in lesson.screens] == [
        slide.model_dump() for module in plan.modules for slide in module.slides
    ]
    assert lesson.status == "draft"
    assert lesson.estimated_duration_minutes == 5
    assert lesson.evidence_gaps == []


@pytest.mark.parametrize("durations", [(None, None), (2, None), (None, 3)])
def test_unknown_module_duration_never_becomes_a_partial_total(plan, durations):
    for module, duration in zip(plan.modules, durations, strict=True):
        module.estimated_duration_minutes = duration

    lesson = training_plan_to_lesson(plan, "Technical staff")

    assert lesson.estimated_duration_minutes is None
    assert lesson.status == "incomplete"
    assert lesson.evidence_gaps == plan.evidence_gaps


def test_gaps_keep_lesson_incomplete_even_with_known_duration(plan):
    plan.evidence_gaps = ["No inspection procedure was supplied."]

    lesson = training_plan_to_lesson(plan, "Technical staff")

    assert lesson.status == "incomplete"
    assert lesson.evidence_gaps == plan.evidence_gaps
    assert lesson.estimated_duration_minutes == 5


def test_conversion_does_not_share_mutable_content_with_original_plan(plan):
    before = plan.model_dump()
    lesson = training_plan_to_lesson(plan, "Technical staff")
    assert plan.model_dump() == before

    lesson.screens[0].key_teaching_points.append("Local edit to lesson only.")
    lesson.learning_objectives.clear()
    lesson.evidence_gaps.append("Local review gap.")

    assert plan.model_dump() == before


def test_audience_must_be_supplied_and_nonempty(plan):
    with pytest.raises(ValidationError):
        training_plan_to_lesson(plan, " ")
