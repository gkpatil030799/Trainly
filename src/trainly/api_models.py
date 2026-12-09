"""HTTP contracts reuse Trainly's validated content and source models."""

from typing import Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan
from trainly.training_design import (
    PositiveInteger,
    SourceVersion,
    Text,
    TrainingPlan,
    TrainingRequest,
)
from trainly.training_drafts import TrainingDraft
from trainly.training_feedback import TrainingFeedback


class KnowledgeBaseCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Text
    description: str | None = None


class KnowledgeBase(KnowledgeBaseCreate):
    knowledge_base_id: UUID
    created_at: AwareDatetime


class DocumentVersion(SourceVersion):
    title: str
    url: str
    registered_at: AwareDatetime


class AssociatedDocument(BaseModel):
    document_id: str
    versions: list[DocumentVersion]


class GenerationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: UUID = Field(default_factory=uuid4)
    knowledge_base_id: UUID
    topic: Text
    target_audience: Text
    duration_minutes: PositiveInteger
    additional_instructions: str | None = None


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: UUID = Field(default_factory=uuid4)
    feedback: TrainingFeedback


class TrainingResult(BaseModel):
    training_plan: TrainingPlan
    lesson: Lesson
    presentation_plan: PresentationPlan | None
    training_request: TrainingRequest


class UploadResult(BaseModel):
    source_id: str
    pdf_sha256: str
    chunks_upserted: int
    parsed_batches: int


class RevisionProposal(BaseModel):
    proposal_id: UUID
    feedback: TrainingFeedback
    lesson: Lesson
    presentation_plan: PresentationPlan
    status: Literal["proposed", "accepted", "discarded"] = "proposed"
    accepted_draft_id: UUID | None = None


class OperationRun(BaseModel):
    run_id: UUID
    operation: Literal["upload", "generation", "feedback"]
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    progress: dict[str, str | None] = Field(default_factory=dict)
    events: list[dict[str, str | None]] = Field(default_factory=list)
    result: UploadResult | TrainingResult | RevisionProposal | None = None
    error: str | None = None


class DraftList(BaseModel):
    drafts: list[TrainingDraft]
    unreadable: list[str]
