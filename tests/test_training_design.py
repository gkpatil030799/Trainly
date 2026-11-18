"""Validate draft training contracts with technical fixtures, not FDA requirements."""

import pytest
from pydantic import ValidationError

from trainly.training_design import (
    SlideOutline,
    SourceCitation,
    SourceVersion,
    TrainingModule,
    TrainingPlan,
    TrainingRequest,
)


@pytest.fixture
def source():
    return SourceVersion(source_id="technical", edition="revision-a", pdf_sha256="a" * 64)


def test_request_captures_topic_audience_duration_and_exact_sources(source):
    request = TrainingRequest(
        topic=" Fixture cleaning ",
        target_audience="Technical staff",
        duration_minutes=10,
        selected_sources=[source],
    )
    assert request.topic == "Fixture cleaning"
    assert request.selected_sources == [source]
    assert TrainingRequest.model_validate_json(request.model_dump_json()) == request


@pytest.mark.parametrize(
    "change",
    [
        {"topic": " "},
        {"target_audience": ""},
        {"duration_minutes": 0},
        {"duration_minutes": True},
        {"duration_minutes": "10"},
        {"selected_sources": []},
        {"extra_setting": "not-supported"},
    ],
)
def test_invalid_training_requests_are_rejected(source, change):
    data = {
        "topic": "Technical topic",
        "target_audience": "Staff",
        "duration_minutes": 10,
        "selected_sources": [source],
        **change,
    }
    with pytest.raises(ValidationError):
        TrainingRequest.model_validate(data)


def test_source_identity_requires_a_real_hash_shape_and_cannot_be_reassigned(source):
    with pytest.raises(ValidationError):
        SourceVersion(source_id="technical", edition="revision-a", pdf_sha256="not-a-sha256")
    with pytest.raises(ValidationError):
        source.edition = "revision-b"


def test_plan_preserves_module_order_slide_content_citations_and_gaps(source):
    citation = SourceCitation(
        **source.model_dump(),
        chunk_id="technical:1",
        title="Technical fixture",
        source_pages=[2],
        section_headings=["Cleaning"],
        source_item_refs=["#/texts/0"],
        batch_file="technical/pages-0001-0025.json",
        context_uncertain=True,
    )
    slide = SlideOutline(
        title="Preparation", key_teaching_points=["Disconnect the fixture."], citations=[citation]
    )
    modules = [
        TrainingModule(title=title, estimated_duration_minutes=5, slides=[slide])
        for title in ["Preparation", "Practice"]
    ]
    plan = TrainingPlan(
        title="Technical training",
        overview="Technical fixture workflow.",
        learning_objectives=["Prepare the fixture."],
        modules=modules,
        evidence_gaps=["No inspection procedure was supplied."],
    )
    restored = TrainingPlan.model_validate_json(plan.model_dump_json())
    assert [module.title for module in restored.modules] == ["Preparation", "Practice"]
    assert restored.modules[0].slides[0].citations[0] == citation
    assert restored.evidence_gaps == plan.evidence_gaps


def test_missing_provenance_is_unknown_instead_of_invented(source):
    citation = SourceCitation(**source.model_dump(), chunk_id="technical:1")
    assert citation.source_pages is citation.context_uncertain is None
    assert citation.missing_page_references is None
    with pytest.raises(ValidationError):
        SourceCitation(**source.model_dump(), chunk_id="technical:1", source_pages=[0])


def test_empty_teaching_points_modules_and_invalid_module_duration_are_rejected():
    with pytest.raises(ValidationError):
        SlideOutline(title="Technical", key_teaching_points=[" "])
    with pytest.raises(ValidationError):
        TrainingModule(title="Technical", estimated_duration_minutes=0, slides=[])
    with pytest.raises(ValidationError):
        TrainingPlan(
            title="Technical", overview="Overview", learning_objectives=["Learn"], modules=[]
        )


def test_unknown_duration_is_explicitly_representable():
    module = TrainingModule(
        title="Technical topic",
        estimated_duration_minutes=None,
        slides=[SlideOutline(title="Preparation", key_teaching_points=["Review the fixture."])],
    )
    assert module.model_dump()["estimated_duration_minutes"] is None
