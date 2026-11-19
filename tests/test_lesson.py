"""Validate lesson contracts using technical fixtures, not regulatory content."""

import pytest
from pydantic import ValidationError

from trainly.lesson import Lesson
from trainly.training_design import SlideOutline, SourceCitation


@pytest.fixture
def lesson_data():
    return {
        "title": " Technical fixture orientation ",
        "target_audience": "Technical staff",
        "learning_objectives": ["Identify the fixture components."],
        "screens": [
            {"title": "Introduction", "key_teaching_points": ["Review the fixture diagram."]},
            {"title": "Components", "key_teaching_points": ["Locate the labeled connector."]},
        ],
    }


def test_lesson_preserves_screen_order_and_existing_citation_metadata(lesson_data):
    citation = SourceCitation(
        source_id="technical-fixture",
        edition="revision-a",
        pdf_sha256="a" * 64,
        chunk_id="technical-fixture:1",
        title="Technical fixture guide",
        url="https://example.com/fixture.pdf",
        source_pages=[2],
        section_headings=["Components"],
        source_item_refs=["#/texts/3"],
        batch_file="technical/pages-0001-0025.json",
        context_uncertain=True,
    )
    lesson_data["screens"][1]["citations"] = [citation]
    lesson = Lesson.model_validate(lesson_data)

    restored = Lesson.model_validate_json(lesson.model_dump_json())

    assert restored == lesson
    assert restored.title == "Technical fixture orientation"
    assert restored.target_audience == "Technical staff"
    assert restored.learning_objectives == lesson_data["learning_objectives"]
    assert [screen.title for screen in restored.screens] == ["Introduction", "Components"]
    assert isinstance(restored.screens[1], SlideOutline)
    assert restored.screens[1].citations[0].model_dump() == citation.model_dump()


def test_draft_defaults_do_not_invent_duration_or_citations(lesson_data):
    lesson = Lesson.model_validate(lesson_data)

    assert lesson.status == "draft"
    assert lesson.estimated_duration_minutes is None
    assert lesson.evidence_gaps == []
    assert lesson.screens[0].citations == []


def test_incomplete_lesson_records_gaps_and_optional_duration(lesson_data):
    lesson = Lesson.model_validate(
        {
            **lesson_data,
            "status": "incomplete",
            "evidence_gaps": ["No maintenance procedure supplied."],
            "estimated_duration_minutes": 5,
        }
    )

    assert lesson.status == "incomplete"
    assert lesson.evidence_gaps == ["No maintenance procedure supplied."]
    assert lesson.estimated_duration_minutes == 5


@pytest.mark.parametrize(
    "change",
    [
        {"title": " "},
        {"target_audience": ""},
        {"learning_objectives": []},
        {"learning_objectives": [" "]},
        {"screens": []},
        {"screens": [{"title": "Introduction", "key_teaching_points": []}]},
        {"screens": [{"title": "Introduction", "key_teaching_points": [" "]}]},
        {"estimated_duration_minutes": 0},
        {"estimated_duration_minutes": -1},
        {"estimated_duration_minutes": True},
        {"estimated_duration_minutes": "5"},
        {"status": "published"},
        {"unsupported_field": "value"},
    ],
)
def test_invalid_lesson_values_are_rejected(lesson_data, change):
    with pytest.raises(ValidationError):
        Lesson.model_validate({**lesson_data, **change})


def test_invalid_nested_citation_is_rejected(lesson_data):
    lesson_data["screens"][0]["citations"] = [
        {
            "source_id": "technical-fixture",
            "edition": "revision-a",
            "pdf_sha256": "not-a-sha256",
            "chunk_id": "technical-fixture:1",
        }
    ]

    with pytest.raises(ValidationError):
        Lesson.model_validate(lesson_data)
