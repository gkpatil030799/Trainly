"""Dashboard capabilities stay accurate when backend services are unavailable."""

import asyncio

import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

from trainly.home_ui import NAVIGATION, show_homepage, show_service_page
from trainly.learner_ui import training_modules_page
from trainly.lesson import Lesson
from trainly.training_design import SlideOutline


def test_home_has_three_unavailable_counts_and_disabled_actions():
    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            assert len(user.find(marker="unavailable-count").elements) == 3
            for marker in ["knowledge-base-selector", "upload-documents", "generate-training"]:
                element = next(iter(user.find(marker=marker).elements))
                assert not element.enabled
            search = next(iter(user.find(ui.input).elements))
            assert not search.enabled
            await user.should_see("Knowledge-base services are not available yet.")
            await user.should_see("Run status unavailable")
            await user.should_not_see("indexed and ready")
            await user.should_not_see("In Progress")
            links = {link.props["href"] for link in user.find(ui.link).elements}
            assert {entry[2] for entry in NAVIGATION.values()} <= links

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "section", ["knowledge-bases", "jobs", "approvals", "updates", "settings", "help"]
)
def test_service_pages_have_active_navigation_and_explicit_unavailable_state(section):
    def page():
        show_service_page(section)

    async def scenario():
        async with user_simulation(root=page) as user:
            await user.open("/")
            title, _, route = NAVIGATION[section]
            await user.should_see(f"{title} is not available in this interface yet.")
            active = [link for link in user.find(ui.link).elements if "active" in link.classes]
            assert len(active) == 1
            assert active[0].props["href"] == route

    asyncio.run(scenario())


def test_training_modules_shows_real_configured_lesson_without_modifying_it(tmp_path, monkeypatch):
    lesson = Lesson(
        title="Technical orientation",
        target_audience="New technicians",
        learning_objectives=["Identify labeled fixtures."],
        screens=[SlideOutline(title="Labels", key_teaching_points=["Read the original labels."])],
        status="incomplete",
        evidence_gaps=["No maintenance evidence."],
    )
    path = tmp_path / "lesson.json"
    original = lesson.model_dump_json()
    path.write_text(original)
    monkeypatch.setenv("TRAINLY_LESSON_PATH", str(path))

    async def scenario():
        async with user_simulation(root=training_modules_page) as user:
            await user.open("/")
            await user.should_see(lesson.title)
            await user.should_see("1 learning screens · New technicians")
            await user.should_see("DRAFT")
            assert any(link.props["href"] == "/learn" for link in user.find(ui.link).elements)

    asyncio.run(scenario())
    assert path.read_text() == original


@pytest.mark.parametrize("content", [None, "not json"])
def test_training_modules_distinguishes_missing_and_invalid_files(content, tmp_path, monkeypatch):
    path = tmp_path / "lesson.json"
    if content is not None:
        path.write_text(content)
    monkeypatch.setenv("TRAINLY_LESSON_PATH", str(path))

    async def scenario():
        async with user_simulation(root=training_modules_page) as user:
            await user.open("/")
            await user.should_see(
                "No lesson is configured."
                if content is None
                else "The configured lesson could not be loaded."
            )
            await user.should_not_see("Open lesson")

    asyncio.run(scenario())
