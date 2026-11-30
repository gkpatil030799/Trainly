"""Input and output contracts for a future training-design agent."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PositiveInteger = Annotated[int, Field(strict=True, gt=0)]


class SourceVersion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: Text
    # An empty edition is explicitly unknown; exact-match metadata must not be normalized.
    edition: Annotated[str, StringConstraints(strict=True, pattern=r"^(?:\S(?:.*\S)?)?$")]
    pdf_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class TrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: Text
    target_audience: Text
    duration_minutes: PositiveInteger
    selected_sources: list[SourceVersion] = Field(min_length=1)
    additional_instructions: str | None = None

    @field_validator("additional_instructions")
    @classmethod
    def normalize_additional_instructions(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None


class SourceCitation(SourceVersion):
    chunk_id: Text
    title: Text | None = None
    source_pages: list[PositiveInteger] | None = None
    section_headings: list[Text] = Field(default_factory=list)
    url: Text | None = None
    context_uncertain: bool | None = None
    missing_page_references: bool | None = None
    source_item_refs: list[Text] = Field(default_factory=list)
    batch_file: Text | None = None

    @field_validator("url", mode="before")
    @classmethod
    def normalize_missing_url(cls, value: object) -> object:
        # Existing locally uploaded PDFs store an empty URL in their index metadata.
        if isinstance(value, str) and not value.strip():
            return None
        return value


class SlideOutline(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Text
    key_teaching_points: list[Text] = Field(min_length=1)
    citations: list[SourceCitation] = Field(default_factory=list)


class TrainingModule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Text
    estimated_duration_minutes: PositiveInteger | None
    slides: list[SlideOutline] = Field(min_length=1)


class TrainingPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Text
    overview: Text
    learning_objectives: list[Text] = Field(min_length=1)
    modules: list[TrainingModule] = Field(min_length=1)
    evidence_gaps: list[Text] = Field(default_factory=list)
