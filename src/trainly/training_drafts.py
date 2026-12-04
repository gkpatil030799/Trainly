"""Save validated training snapshots separately from source and ingestion metadata."""

import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, model_validator

from trainly.lesson import Lesson
from trainly.presentation import (
    PresentationPlan,
    resolve_screen_presentation,
    validate_screen_order,
)
from trainly.tracing import trace_metadata, trace_operation
from trainly.training_design import PositiveInteger, Text, TrainingRequest

DRAFTS_DIRECTORY = Path(".cache/trainly/training_drafts")


class TrainingDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    draft_id: UUID
    created_at: AwareDatetime
    knowledge_base_id: UUID
    knowledge_base_name: Text | None = None
    training_request: TrainingRequest
    lesson: Lesson
    presentation_plan: PresentationPlan
    parent_draft_id: UUID | None = None
    version_number: PositiveInteger = 1
    accepted_feedback: Text | None = None
    revised_screen_number: PositiveInteger | None = None

    @model_validator(mode="after")
    def validate_snapshot(self) -> Self:
        if self.parent_draft_id is None:
            if (
                self.version_number != 1
                or self.accepted_feedback is not None
                or (self.revised_screen_number is not None)
            ):
                raise ValueError("Original drafts require version 1 and no revision metadata")
        elif (
            self.parent_draft_id == self.draft_id
            or self.version_number < 2
            or self.accepted_feedback is None
            or self.revised_screen_number is None
            or self.revised_screen_number > len(self.lesson.screens)
        ):
            raise ValueError("Revisions require a distinct parent, version, feedback and screen")
        validate_screen_order(self.presentation_plan, len(self.lesson.screens))
        selected = {
            (s.source_id, s.edition, s.pdf_sha256) for s in self.training_request.selected_sources
        }
        for index, (screen, presentation) in enumerate(
            zip(self.lesson.screens, self.presentation_plan.screens, strict=True), start=1
        ):
            if (
                resolve_screen_presentation(
                    presentation, index, len(screen.key_teaching_points), screen.key_teaching_points
                )
                != presentation
            ):
                raise ValueError("Draft requires a validated presentation plan matching the lesson")
            if any(
                (c.source_id, c.edition, c.pdf_sha256) not in selected for c in screen.citations
            ):
                raise ValueError("Lesson citations must belong to the original selected versions")
        return self


@trace_operation("draft.load")
def load_training_draft(draft_id: str, *, directory: Path = DRAFTS_DIRECTORY) -> TrainingDraft:
    identifier = UUID(draft_id)
    draft = TrainingDraft.model_validate_json(
        (directory / f"{identifier}.json").read_text(encoding="utf-8")
    )
    if draft.draft_id != identifier:
        raise ValueError("Saved draft ID does not match its filename")
    return draft


@trace_operation("draft.write")
def write_training_draft(draft: TrainingDraft, path: Path) -> None:
    """Publish a complete file atomically; failed writes leave the previous file intact."""
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as file:
            temporary = Path(file.name)
            file.write(draft.model_dump_json(indent=2))
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@trace_operation("draft.save")
def save_training_draft(
    lesson: Lesson,
    presentation_plan: PresentationPlan,
    training_request: TrainingRequest,
    knowledge_base_id: str,
    *,
    draft_id: str | None = None,
    knowledge_base_name: str | None = None,
    parent_draft_id: str | None = None,
    version_number: int = 1,
    accepted_feedback: str | None = None,
    revised_screen_number: int | None = None,
    directory: Path = DRAFTS_DIRECTORY,
) -> TrainingDraft:
    draft = TrainingDraft.model_validate(
        {
            "draft_id": draft_id or uuid4(),
            "created_at": datetime.now(UTC),
            "knowledge_base_id": knowledge_base_id,
            "knowledge_base_name": knowledge_base_name,
            "training_request": training_request.model_dump(),
            "lesson": lesson.model_dump(),
            "presentation_plan": presentation_plan.model_dump(),
            "parent_draft_id": parent_draft_id,
            "version_number": version_number,
            "accepted_feedback": accepted_feedback,
            "revised_screen_number": revised_screen_number,
        }
    )
    path = directory / f"{draft.draft_id}.json"
    if path.exists():
        existing = load_training_draft(str(draft.draft_id), directory=directory)
        if existing.model_dump(exclude={"created_at"}) != draft.model_dump(exclude={"created_at"}):
            raise ValueError("This draft ID is already saved with different content")
        trace_metadata(cache_hit=True, draft_id=str(existing.draft_id))
        return existing
    directory.mkdir(parents=True, exist_ok=True)
    write_training_draft(draft, path)
    return draft


def validate_training_revision(
    parent: TrainingDraft, lesson: Lesson, plan: PresentationPlan, screen_number: int
) -> None:
    """Acceptance may persist only the selected screen's previously proposed revision."""
    count = len(parent.lesson.screens)
    if type(screen_number) is not int or not 1 <= screen_number <= count:
        raise ValueError("Select one existing screen for acceptance")
    if (
        len(lesson.screens) != count
        or len(plan.screens) != count
        or lesson.model_dump(exclude={"screens"}) != parent.lesson.model_dump(exclude={"screens"})
    ):
        raise ValueError(
            "Revision must preserve lesson metadata, objectives, gaps and screen count"
        )
    for number, (before, after) in enumerate(
        zip(parent.lesson.screens, lesson.screens, strict=True), start=1
    ):
        if before.model_dump(exclude={"key_teaching_points"}) != after.model_dump(
            exclude={"key_teaching_points"}
        ) or len(before.key_teaching_points) != len(after.key_teaching_points):
            raise ValueError("Revision must preserve screen titles, citations and point counts")
        if number != screen_number and (
            before != after
            or parent.presentation_plan.screens[number - 1] != plan.screens[number - 1]
        ):
            raise ValueError("Revision must preserve unrelated screens and presentations")
    if lesson == parent.lesson and plan == parent.presentation_plan:
        raise ValueError("There is no changed revision to accept")


@trace_operation("draft.accept-revision")
def save_training_revision(
    parent_draft_id: str,
    lesson: Lesson,
    presentation_plan: PresentationPlan,
    feedback_text: str,
    screen_number: int,
    *,
    draft_id: str,
    directory: Path = DRAFTS_DIRECTORY,
) -> TrainingDraft:
    """Save a new child using a stable proposal ID so retries reuse the same version."""
    parent = load_training_draft(parent_draft_id, directory=directory)
    if UUID(draft_id) == parent.draft_id:
        raise ValueError("A revision cannot overwrite its parent draft")
    validate_training_revision(parent, lesson, presentation_plan, screen_number)
    return save_training_draft(
        lesson,
        presentation_plan,
        parent.training_request,
        str(parent.knowledge_base_id),
        draft_id=draft_id,
        knowledge_base_name=parent.knowledge_base_name,
        parent_draft_id=str(parent.draft_id),
        version_number=parent.version_number + 1,
        accepted_feedback=feedback_text,
        revised_screen_number=screen_number,
        directory=directory,
    )


@trace_operation("draft.list")
def list_training_drafts(
    *,
    directory: Path = DRAFTS_DIRECTORY,
) -> tuple[list[TrainingDraft], list[str]]:
    """Return readable snapshots and the filenames that could not be loaded."""
    drafts = []
    unreadable = []
    for path in directory.glob("*.json"):
        try:
            drafts.append(load_training_draft(path.stem, directory=directory))
        except (OSError, ValueError):
            unreadable.append(path.name)
    return sorted(drafts, key=lambda draft: draft.created_at, reverse=True), unreadable
