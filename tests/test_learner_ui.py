"""Validate read-only loading and per-client navigation with NiceGUI's native test user."""

import asyncio

import pytest
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from trainly.learner_ui import learner_page, load_lesson
from trainly.lesson import Lesson
from trainly.training_design import SlideOutline, SourceCitation


@pytest.fixture
def lesson_file(tmp_path, monkeypatch):
    citation = SourceCitation(
        source_id="technical",
        edition="a",
        pdf_sha256="a" * 64,
        chunk_id="technical:1",
        title="Technical guide",
        source_pages=[2, 3],
        source_item_refs=["#/texts/0"],
    )
    lesson = Lesson(
        title="Technical orientation",
        target_audience="Technical staff",
        learning_objectives=["Identify the fixture."],
        status="incomplete",
        evidence_gaps=["No maintenance guidance supplied."],
        screens=[
            SlideOutline(
                title="Preparation",
                key_teaching_points=["Inspect only labeled fixtures."],
                citations=[citation],
            ),
            SlideOutline(
                title="Inspection",
                key_teaching_points=["Keep the original <literal> qualification."],
                citations=[citation],
            ),
        ],
    )
    path = tmp_path / "lesson.json"
    path.write_text(lesson.model_dump_json())
    monkeypatch.setenv("TRAINLY_LESSON_PATH", str(path))
    return path, lesson


def test_load_preserves_all_lesson_content_and_citations(lesson_file):
    path, lesson = lesson_file
    assert load_lesson(path).model_dump() == lesson.model_dump()


@pytest.mark.parametrize("content", ["not json", '{"title":"Incomplete schema"}'])
def test_invalid_lesson_json_is_rejected(tmp_path, content):
    path = tmp_path / "invalid.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_lesson(path)


def test_navigation_sidebar_and_separate_clients_preserve_content(lesson_file):
    _, lesson = lesson_file
    before = lesson.model_dump()

    async def scenario():
        async with user_simulation(root=learner_page) as first:
            await first.open("/")
            await first.should_see("DRAFT")
            await first.should_see("Screen 1 of 2")
            await first.should_see(lesson.screens[0].key_teaching_points[0])
            await first.should_see("Source: Technical guide · PDF pages 2, 3")
            first.find(marker="next").click()
            await first.should_see("Screen 2 of 2")
            await first.should_see("100%")
            await first.should_see(lesson.screens[1].key_teaching_points[0])
            second = User(first.http_client)
            await second.open("/")
            await second.should_see("Screen 1 of 2")
            await first.should_see("Screen 2 of 2")
            first.find(marker="screen-1").click()
            await first.should_see("Screen 1 of 2")
            first.find(marker="screen-2").click()
            await first.should_see("Screen 2 of 2")
            first.find(marker="previous").click()
            await first.should_see("Screen 1 of 2")

    asyncio.run(scenario())
    assert lesson.model_dump() == before


def test_missing_file_shows_clear_configuration_message(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAINLY_LESSON_PATH", str(tmp_path / "missing.json"))

    async def scenario():
        async with user_simulation(root=learner_page) as user:
            await user.open("/")
            await user.should_see(
                "Lesson unavailable. Set TRAINLY_LESSON_PATH to a valid Lesson JSON file."
            )

    asyncio.run(scenario())
