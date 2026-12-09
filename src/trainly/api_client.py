"""NiceGUI's HTTP boundary. Polling only reads previously started backend work."""

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx

from trainly.api_models import (
    AssociatedDocument,
    DraftList,
    FeedbackInput,
    GenerationInput,
    KnowledgeBase,
    KnowledgeBaseCreate,
    OperationRun,
    RevisionProposal,
    TrainingResult,
)
from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan
from trainly.training_design import TrainingPlan, TrainingRequest
from trainly.training_drafts import TrainingDraft
from trainly.training_feedback import TrainingFeedback


def _send(method: str, path: str, **kwargs: Any) -> httpx.Response:
    with httpx.Client(
        base_url=os.getenv("TRAINLY_API_URL", "http://127.0.0.1:8504"),
        timeout=httpx.Timeout(30, connect=5),
    ) as client:
        return client.request(method, path, **kwargs)


def _request(method: str, path: str, **kwargs: Any) -> httpx.Response:
    try:
        response = _send(method, path, **kwargs)
    except httpx.HTTPError as error:
        raise ValueError(
            "Trainly API is unavailable. Check TRAINLY_API_URL and the backend."
        ) from error
    if response.is_error:
        try:
            detail = response.json().get("detail", "Backend request failed")
            if isinstance(detail, list):
                detail = "; ".join(item.get("msg", "Invalid input") for item in detail)
        except (ValueError, AttributeError):
            detail = "Backend request failed"
        raise ValueError(str(detail))
    return response


def list_knowledge_bases() -> list[dict[str, Any]]:
    return [
        KnowledgeBase.model_validate(r).model_dump(mode="json")
        for r in _request("GET", "/knowledge-bases").json()
    ]


def create_knowledge_base(name: str, description: str | None = None) -> dict[str, Any]:
    inputs = KnowledgeBaseCreate(name=name, description=description)
    return KnowledgeBase.model_validate(
        _request("POST", "/knowledge-bases", json=inputs.model_dump()).json()
    ).model_dump(mode="json")


def list_documents_for_knowledge_base(knowledge_base_id: str) -> list[dict[str, Any]]:
    rows = _request("GET", f"/knowledge-bases/{knowledge_base_id}/documents").json()
    return [AssociatedDocument.model_validate(row).model_dump(mode="json") for row in rows]


def get_run(run_id: str) -> OperationRun:
    return OperationRun.model_validate(_request("GET", f"/runs/{run_id}").json())


def wait_for_run(
    run_id: str,
    on_progress: Callable[[dict[str, str | None]], None] | None = None,
) -> OperationRun:
    previous: dict[str, str | None] = {}
    event_index = 0
    while True:
        record = get_run(run_id)
        if on_progress is not None:
            for event in record.events[event_index:]:
                on_progress(event.copy())
            event_index = len(record.events)
            if not record.events and record.progress != previous:
                on_progress(record.progress.copy())
            previous = record.progress.copy()
        if record.status == "failed":
            raise ValueError(record.error or "Backend operation failed")
        if record.status == "completed":
            return record
        time.sleep(0.2)


def generate_training_plan(
    knowledge_base_id: str,
    topic: str,
    target_audience: str,
    duration_minutes: int,
    on_progress: Callable[[dict[str, str | None]], None] | None = None,
    *,
    additional_instructions: str | None = None,
    run_id: str | None = None,
) -> tuple[TrainingPlan, Lesson, PresentationPlan | None, TrainingRequest]:
    inputs = GenerationInput(
        run_id=UUID(run_id) if run_id else uuid4(),
        knowledge_base_id=UUID(knowledge_base_id),
        topic=topic,
        target_audience=target_audience,
        duration_minutes=duration_minutes,
        additional_instructions=additional_instructions,
    )
    started = OperationRun.model_validate(
        _request("POST", "/training-runs", json=inputs.model_dump(mode="json")).json()
    )
    stages: dict[str, str | None] = {}

    def progress(event: dict[str, str | None]) -> None:
        if on_progress:
            for name, value in event.items():
                if stages.get(name) != value:
                    on_progress({"stage": name, "status": value})
                    stages[name] = value

    result = wait_for_run(str(started.run_id), progress).result
    if not isinstance(result, TrainingResult):
        raise ValueError("Backend did not return a training result")
    return result.training_plan, result.lesson, result.presentation_plan, result.training_request


def save_generated_training(run_id: str) -> TrainingDraft:
    return TrainingDraft.model_validate(_request("POST", f"/training-runs/{run_id}/draft").json())


def list_training_drafts() -> tuple[list[TrainingDraft], list[str]]:
    result = DraftList.model_validate(_request("GET", "/drafts").json())
    return result.drafts, result.unreadable


def load_training_draft(draft_id: str) -> TrainingDraft:
    return TrainingDraft.model_validate(_request("GET", f"/drafts/{draft_id}").json())


def generate_feedback_proposal(feedback: TrainingFeedback) -> RevisionProposal:
    inputs = FeedbackInput(feedback=feedback)
    started = OperationRun.model_validate(
        _request("POST", "/feedback-runs", json=inputs.model_dump(mode="json")).json()
    )
    result = wait_for_run(str(started.run_id)).result
    if not isinstance(result, RevisionProposal):
        raise ValueError("Backend did not return a revision proposal")
    return result


def accept_revision(proposal_id: str) -> TrainingDraft:
    return TrainingDraft.model_validate(_request("POST", f"/proposals/{proposal_id}/accept").json())


def discard_revision(proposal_id: str) -> RevisionProposal:
    return RevisionProposal.model_validate(_request("DELETE", f"/proposals/{proposal_id}").json())


def upload_document(
    path: Path,
    knowledge_base_id: str,
    run_id: str,
    on_progress: Callable[[dict[str, str | None]], None],
) -> OperationRun:
    with path.open("rb") as file:
        started = OperationRun.model_validate(
            _request(
                "POST",
                f"/knowledge-bases/{knowledge_base_id}/uploads",
                data={"run_id": run_id},
                files={"file": (path.name, file, "application/pdf")},
            ).json()
        )
    return wait_for_run(str(started.run_id), on_progress)
