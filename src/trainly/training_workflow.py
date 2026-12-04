"""Connect Training Design to existing lesson conversion and presentation planning."""

import logging
from dataclasses import dataclass
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langchain_postgres import PGVectorStore
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from openai import OpenAIError

from trainly.adaptation import propose_screen_adaptation, verify_adapted_screen
from trainly.knowledge_base_documents import resolve_knowledge_base_sources
from trainly.lesson import Lesson, training_plan_to_lesson
from trainly.presentation import PresentationPlan, plan_presentation
from trainly.retrieval import retrieve_cited_chunks
from trainly.tracing import create_trace_callback, current_callback, trace_operation
from trainly.training_agent import design_training
from trainly.training_design import SlideOutline, TrainingPlan, TrainingRequest
from trainly.training_validation import citation_key, source_citation

logger = logging.getLogger(__name__)


class TrainlyState(TypedDict, total=False):
    knowledge_base_id: str
    topic: str
    target_audience: str
    duration_minutes: int
    additional_instructions: str | None
    training_request: TrainingRequest
    training_plan: TrainingPlan
    lesson: Lesson
    presentation_plan: PresentationPlan
    adapted_lesson: Lesson


@dataclass(frozen=True)
class TrainingContext:
    store: PGVectorStore
    model: ChatOpenAI
    schema_name: str | None = None


@trace_operation("training.resolve-request")
def resolve_training_request(
    state: TrainlyState, *, schema_name: str | None = None
) -> TrainingRequest:
    if "knowledge_base_id" not in state:
        return TrainingRequest.model_validate(state.get("training_request"))
    knowledge_base_id = state["knowledge_base_id"]
    if not isinstance(knowledge_base_id, str) or not knowledge_base_id.strip():
        raise ValueError("Provide a nonempty knowledge_base_id")
    sources = resolve_knowledge_base_sources(knowledge_base_id, schema_name=schema_name)
    if not sources:
        raise ValueError("The selected knowledge base has no resolved source versions")
    return TrainingRequest.model_validate(
        {
            "topic": state.get("topic"),
            "target_audience": state.get("target_audience"),
            "duration_minutes": state.get("duration_minutes"),
            "selected_sources": sources,
            "additional_instructions": state.get("additional_instructions"),
        }
    )


def training_design_node(state: TrainlyState, runtime: Runtime[TrainingContext]) -> TrainlyState:
    if runtime.context is None:
        raise ValueError("Provide TrainingContext with an existing vector store and model")
    runtime.stream_writer({"stage": "training_design", "status": "Running"})
    request = resolve_training_request(state, schema_name=runtime.context.schema_name)
    plan = design_training(request, runtime.context.store, runtime.context.model)
    runtime.stream_writer({"stage": "training_design", "status": "Completed"})
    return {"training_request": request, "training_plan": plan}


def prepare_lesson_node(state: TrainlyState) -> TrainlyState:
    """Prepare the original lesson without changing training content or making model calls."""
    if "training_request" not in state or "training_plan" not in state:
        raise ValueError("Lesson preparation requires a training_request and training_plan")
    return {
        "lesson": training_plan_to_lesson(
            state["training_plan"], state["training_request"].target_audience
        )
    }


def learning_experience_node(
    state: TrainlyState, runtime: Runtime[TrainingContext]
) -> TrainlyState:
    if runtime.context is None:
        raise ValueError("Provide TrainingContext with an existing vector store and model")
    runtime.stream_writer({"stage": "learning_experience", "status": "Running"})
    if "training_request" not in state or "adapted_lesson" not in state:
        raise ValueError("Visual planning requires a training_request and adapted_lesson")
    presentation = plan_presentation(
        state["adapted_lesson"], runtime.context.model, training_request=state["training_request"]
    )
    runtime.stream_writer({"stage": "learning_experience", "status": "Completed"})
    return {"presentation_plan": presentation}


@trace_operation("adaptation.screen")
def adapt_learning_screen(
    screen: SlideOutline, target_audience: str, context: TrainingContext
) -> SlideOutline:
    """Use exact cited evidence; keep original wording when adaptation is unavailable."""
    if not screen.citations:
        return screen.model_copy(deep=True)
    try:
        chunks = retrieve_cited_chunks(screen.citations, context.store)
        evidence = {citation_key(source_citation(chunk)): chunk for chunk in chunks}
        if not evidence:
            return screen.model_copy(deep=True)
        proposal = propose_screen_adaptation(screen, target_audience, context.model)
        return verify_adapted_screen(screen, proposal.key_teaching_points, evidence, context.model)
    except (ValueError, OpenAIError) as error:
        logger.warning("Keeping original screen: adaptation unavailable (%s)", type(error).__name__)
        return screen.model_copy(deep=True)


def content_adaptation_node(state: TrainlyState, runtime: Runtime[TrainingContext]) -> TrainlyState:
    if runtime.context is None:
        raise ValueError("Provide TrainingContext with an existing vector store and model")
    runtime.stream_writer({"stage": "content_adaptation", "status": "Running"})
    if "lesson" not in state:
        raise ValueError("Content adaptation requires a lesson")
    lesson = state["lesson"].model_copy(deep=True)
    lesson.screens = [
        adapt_learning_screen(screen, lesson.target_audience, runtime.context)
        for screen in lesson.screens
    ]
    runtime.stream_writer({"stage": "content_adaptation", "status": "Completed"})
    return {"adapted_lesson": lesson}


def build_training_workflow() -> CompiledStateGraph[
    TrainlyState, TrainingContext, TrainlyState, TrainlyState
]:
    workflow = StateGraph(TrainlyState, context_schema=TrainingContext)
    workflow.add_node("training_design", training_design_node)
    workflow.add_node("lesson_preparation", prepare_lesson_node)
    workflow.add_node("learning_experience", learning_experience_node)
    workflow.add_node("content_adaptation", content_adaptation_node)
    workflow.add_edge(START, "training_design")
    workflow.add_edge("training_design", "lesson_preparation")
    workflow.add_edge("lesson_preparation", "content_adaptation")
    workflow.add_edge("content_adaptation", "learning_experience")
    workflow.add_edge("learning_experience", END)
    compiled = workflow.compile()
    handler = current_callback() or create_trace_callback()
    return compiled if handler is None else compiled.with_config(callbacks=[handler])
