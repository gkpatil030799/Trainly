"""The first Trainly workflow: run the existing Training Design Agent once."""

from dataclasses import dataclass
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langchain_postgres import PGVectorStore
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from trainly.knowledge_base_documents import resolve_knowledge_base_sources
from trainly.training_agent import design_training
from trainly.training_design import TrainingPlan, TrainingRequest


class TrainlyState(TypedDict, total=False):
    knowledge_base_id: str
    topic: str
    target_audience: str
    duration_minutes: int
    training_request: TrainingRequest
    training_plan: TrainingPlan


@dataclass(frozen=True)
class TrainingContext:
    store: PGVectorStore
    model: ChatOpenAI
    schema_name: str | None = None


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
        }
    )


def training_design_node(state: TrainlyState, runtime: Runtime[TrainingContext]) -> TrainlyState:
    if runtime.context is None:
        raise ValueError("Provide TrainingContext with an existing vector store and model")
    request = resolve_training_request(state, schema_name=runtime.context.schema_name)
    plan = design_training(request, runtime.context.store, runtime.context.model)
    return {"training_request": request, "training_plan": plan}


def build_training_workflow() -> CompiledStateGraph[
    TrainlyState, TrainingContext, TrainlyState, TrainlyState
]:
    workflow = StateGraph(TrainlyState, context_schema=TrainingContext)
    workflow.add_node("training_design", training_design_node)
    workflow.add_edge(START, "training_design")
    workflow.add_edge("training_design", END)
    return workflow.compile()
