"""Check conversion against the existing local FDA draft without generating content."""

import json
from pathlib import Path

import pytest

from trainly.lesson import Lesson, training_plan_to_lesson
from trainly.training_design import TrainingPlan, TrainingRequest


@pytest.mark.integration
def test_existing_fda_draft_preserves_all_points_citations_and_unknown_timing():
    directory = Path(__file__).resolve().parents[1] / ".cache/trainly/training-feedback"
    if not (directory / "plan.json").exists() or not (directory / "audit.json").exists():
        pytest.skip("Existing local FDA training draft and request are required")
    plan = TrainingPlan.model_validate_json((directory / "plan.json").read_text())
    audit = json.loads((directory / "audit.json").read_text())
    request = TrainingRequest.model_validate(audit["request"])
    before = plan.model_dump()

    lesson = training_plan_to_lesson(plan, request.target_audience)

    expected_screens = [slide.model_dump() for module in plan.modules for slide in module.slides]
    assert [screen.model_dump() for screen in lesson.screens] == expected_screens
    assert lesson.title == plan.title
    assert lesson.target_audience == request.target_audience
    assert lesson.learning_objectives == plan.learning_objectives
    assert lesson.evidence_gaps == plan.evidence_gaps
    assert lesson.status == "incomplete"
    assert lesson.estimated_duration_minutes is None
    assert Lesson.model_validate_json(lesson.model_dump_json()) == lesson
    assert plan.model_dump() == before
