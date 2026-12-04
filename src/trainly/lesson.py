"""Reusable lesson content, independent of rendering or generation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from trainly.tracing import trace_operation
from trainly.training_design import PositiveInteger, SlideOutline, Text, TrainingPlan


class Lesson(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Text
    target_audience: Text
    learning_objectives: list[Text] = Field(min_length=1)
    # List position defines screen order; the existing outline holds content and citations.
    screens: list[SlideOutline] = Field(min_length=1)
    status: Literal["draft", "incomplete"] = "draft"
    evidence_gaps: list[Text] = Field(default_factory=list)
    estimated_duration_minutes: PositiveInteger | None = None


@trace_operation("lesson.prepare")
def training_plan_to_lesson(plan: TrainingPlan, target_audience: str) -> Lesson:
    """Flatten modules in order; never infer a total from partly unknown timing."""
    durations = [module.estimated_duration_minutes for module in plan.modules]
    duration = None if None in durations else sum(value for value in durations if value is not None)

    return Lesson(
        title=plan.title,
        target_audience=target_audience,
        learning_objectives=list(plan.learning_objectives),
        screens=[slide.model_copy(deep=True) for module in plan.modules for slide in module.slides],
        status="incomplete" if plan.evidence_gaps or duration is None else "draft",
        evidence_gaps=list(plan.evidence_gaps),
        estimated_duration_minutes=duration,
    )
