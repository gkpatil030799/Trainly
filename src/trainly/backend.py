"""Backend orchestration shared by HTTP routes; independent of NiceGUI."""

import asyncio
import os
from collections.abc import Callable
from typing import Any, cast

from langchain_openai import ChatOpenAI

from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan
from trainly.retrieval import create_engine, create_vector_store
from trainly.tracing import trace_config, trace_operation
from trainly.training_design import TrainingPlan, TrainingRequest
from trainly.training_drafts import TrainingDraft
from trainly.training_feedback import (
    TrainingFeedback,
    interpret_feedback,
    propose_visual_revision,
    propose_wording_revision,
)
from trainly.training_workflow import TrainingContext, TrainlyState, build_training_workflow


@trace_operation("training.generation")
def generate_training_plan(
    knowledge_base_id: str,
    topic: str,
    target_audience: str,
    duration_minutes: int,
    on_progress: Callable[[dict[str, str | None]], None] | None = None,
    *,
    additional_instructions: str | None = None,
) -> tuple[TrainingPlan, Lesson, PresentationPlan | None, TrainingRequest]:
    schema_name = os.getenv("TRAINLY_VECTOR_SCHEMA")
    if not schema_name:
        raise ValueError("Set TRAINLY_VECTOR_SCHEMA before generating training")
    engine = create_engine()
    try:
        store = create_vector_store(engine, schema_name)
        api_options: dict[str, Any] = (
            {"use_responses_api": True}
            if os.getenv("TRAINLY_USE_RESPONSES_API", "false").lower() == "true"
            else {}
        )
        model = ChatOpenAI(
            model=os.getenv("TRAINLY_TRAINING_MODEL", "gpt-5.2"),
            reasoning_effort=os.getenv("TRAINLY_TRAINING_REASONING_EFFORT", "medium"),
            **api_options,
        )
        result: dict[str, object] = {}
        inputs: TrainlyState = {
            "knowledge_base_id": knowledge_base_id,
            "topic": topic,
            "target_audience": target_audience,
            "duration_minutes": duration_minutes,
        }
        if additional_instructions and additional_instructions.strip():
            inputs["additional_instructions"] = additional_instructions
        for streamed in build_training_workflow().stream(
            inputs,
            context=TrainingContext(store=store, model=model, schema_name=schema_name),
            stream_mode=["custom", "updates"],
            config=trace_config(),
        ):
            # Multiple stream modes yield (mode, payload) pairs in LangGraph's v1 API.
            mode, event = cast(tuple[str, dict[str, Any]], streamed)
            if mode == "custom" and on_progress is not None:
                on_progress(event)
            elif mode == "updates":
                for values in event.values():
                    result.update(values)
        plan = result.get("training_plan")
        if not isinstance(plan, TrainingPlan):
            raise ValueError("The workflow did not return a validated TrainingPlan")
        lesson = result.get("adapted_lesson")
        if not isinstance(lesson, Lesson):
            raise ValueError("The workflow did not return a validated adapted Lesson")
        presentation = result.get("presentation_plan")
        request = result.get("training_request")
        if not isinstance(request, TrainingRequest):
            raise ValueError("The workflow did not return the original validated TrainingRequest")
        return (
            plan,
            lesson,
            presentation if isinstance(presentation, PresentationPlan) else None,
            request,
        )
    finally:
        asyncio.run(engine.close())


@trace_operation("feedback.proposal")
def generate_feedback_proposal(
    draft: TrainingDraft, feedback: TrainingFeedback
) -> tuple[Lesson, PresentationPlan]:
    """Dispatch supported feedback without saving or regenerating training."""
    api_options: dict[str, Any] = (
        {"use_responses_api": True}
        if os.getenv("TRAINLY_USE_RESPONSES_API", "false").lower() == "true"
        else {}
    )
    model = ChatOpenAI(
        model=os.getenv("TRAINLY_TRAINING_MODEL", "gpt-5.2"),
        reasoning_effort=os.getenv("TRAINLY_TRAINING_REASONING_EFFORT", "medium"),
        **api_options,
    )
    interpretation = interpret_feedback(feedback, draft, model)
    if interpretation.classification == "unclear_or_unsupported":
        raise ValueError(interpretation.clarification_question)
    if interpretation.classification == "visual_presentation_improvement":
        return draft.lesson.model_copy(deep=True), propose_visual_revision(
            draft, feedback, interpretation, model
        )
    if interpretation.classification != "wording_improvement":
        raise ValueError("Request only wording or visual improvements for one screen at a time.")
    schema_name = os.getenv("TRAINLY_VECTOR_SCHEMA")
    if not schema_name:
        raise ValueError("Set TRAINLY_VECTOR_SCHEMA to verify wording against original evidence")
    engine = create_engine()
    try:
        store = create_vector_store(engine, schema_name)
        return propose_wording_revision(draft, feedback, interpretation, store, model)
    finally:
        asyncio.run(engine.close())
