"""Dashboard capabilities stay accurate when backend services are unavailable."""

import asyncio
from functools import partial

import pytest
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from trainly import home_ui
from trainly.home_ui import (
    NAVIGATION,
    show_homepage,
    show_knowledge_base_selector,
    show_service_page,
)
from trainly.knowledge_bases import create_knowledge_base, list_knowledge_bases
from trainly.learner_ui import training_modules_page
from trainly.lesson import Lesson
from trainly.training_design import SlideOutline


@pytest.fixture(autouse=True)
def catalog_path(tmp_path, monkeypatch):
    path = tmp_path / "knowledge_bases.json"
    monkeypatch.setattr(
        home_ui, "list_knowledge_bases", partial(list_knowledge_bases, catalog_path=path)
    )
    monkeypatch.setattr(
        home_ui, "create_knowledge_base", partial(create_knowledge_base, catalog_path=path)
    )
    return path


def test_create_dialog_saves_refreshes_and_selects_new_uuid(catalog_path):
    async def scenario():
        async with user_simulation(root=show_homepage) as first:
            await first.open("/")
            second = User(first.http_client)
            await second.open("/")
            first.find(marker="kb-open-create").click()
            first.find(marker="kb-name").type("Technical guides")
            first.find(marker="kb-description").type("Team documentation")
            first.find(marker="kb-create").click()

            records = list_knowledge_bases(catalog_path=catalog_path)
            assert len(records) == 1
            record = records[0]
            assert record["name"] == "Technical guides"
            assert record["description"] == "Team documentation"
            selector = next(iter(first.find(marker="knowledge-base-selector").elements))
            assert selector.options == {record["knowledge_base_id"]: record["name"]}
            assert selector.value == record["knowledge_base_id"]
            assert selector.enabled
            assert selector.error is None
            assert "hint" not in selector.props
            assert not next(iter(first.find(ui.dialog).elements)).value
            assert next(iter(first.find(marker="upload-documents").elements)).enabled
            assert not next(iter(first.find(marker="generate-training").elements)).enabled
            second_selector = next(iter(second.find(marker="knowledge-base-selector").elements))
            assert second_selector.value is None
            assert not next(iter(second.find(ui.dialog).elements)).value

    asyncio.run(scenario())


@pytest.mark.parametrize("name", ["", "  ", "technical GUIDES"])
def test_create_dialog_shows_validation_without_changing_selection(name, catalog_path):
    record = create_knowledge_base("Technical guides", catalog_path=catalog_path)
    original = catalog_path.read_bytes()

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            user.find(marker="kb-open-create").click()
            user.find(marker="kb-name").type(name)
            user.find(marker="kb-create").click()
            await user.should_see(
                "Knowledge base name must not be empty"
                if not name.strip()
                else f"Knowledge base name already exists: {name}"
            )
            assert next(iter(user.find(ui.dialog).elements)).value
            selector = next(iter(user.find(marker="knowledge-base-selector").elements))
            assert selector.value == record["knowledge_base_id"]

    asyncio.run(scenario())
    assert catalog_path.read_bytes() == original


def test_cancel_closes_dialog_without_creating_or_changing_selection(catalog_path):
    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            user.find(marker="kb-open-create").click()
            user.find(marker="kb-name").type("Unsaved guides")
            user.find(marker="kb-cancel").click()
            assert not next(iter(user.find(ui.dialog).elements)).value
            assert next(iter(user.find(marker="knowledge-base-selector").elements)).value is None

    asyncio.run(scenario())
    assert not catalog_path.exists()


def test_creation_persistence_error_keeps_dialog_open(catalog_path, monkeypatch):
    def fail_save(*args):
        raise PermissionError("Private filesystem details")

    monkeypatch.setattr(home_ui, "create_knowledge_base", fail_save)

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            user.find(marker="kb-open-create").click()
            user.find(marker="kb-name").type("Guides")
            user.find(marker="kb-create").click()
            await user.should_see("Knowledge base could not be saved. Please check the catalog.")
            await user.should_not_see("Private filesystem details")
            assert next(iter(user.find(ui.dialog).elements)).value
            assert next(iter(user.find(marker="knowledge-base-selector").elements)).value is None
            await user.should_see("Current Run")

    asyncio.run(scenario())
    assert not catalog_path.exists()


def test_saved_entry_with_failed_refresh_is_reported_without_duplicate_retry(
    catalog_path, monkeypatch
):
    reader = home_ui.list_knowledge_bases

    def fail_refresh():
        if catalog_path.exists():
            raise PermissionError("Cannot reread")
        return reader()

    monkeypatch.setattr(home_ui, "list_knowledge_bases", fail_refresh)

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            user.find(marker="kb-open-create").click()
            user.find(marker="kb-name").type("Guides")
            user.find(marker="kb-create").click()
            await user.should_see(
                "Knowledge base was saved, but the list could not reload. Reload the page."
            )
            assert not next(iter(user.find(marker="kb-create").elements)).enabled
            assert next(iter(user.find(marker="knowledge-base-selector").elements)).value is None

    asyncio.run(scenario())
    assert len(list_knowledge_bases(catalog_path=catalog_path)) == 1


def test_home_has_three_unavailable_counts_and_disabled_actions():
    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            assert len(user.find(marker="unavailable-count").elements) == 3
            for marker in ["knowledge-base-selector", "upload-documents", "generate-training"]:
                element = next(iter(user.find(marker=marker).elements))
                assert not element.enabled
            search = next(
                element
                for element in user.find(ui.input).elements
                if element.props.get("placeholder") == "Search Trainly..."
            )
            assert not search.enabled
            selector = next(iter(user.find(marker="knowledge-base-selector").elements))
            assert selector.props["hint"] == "No knowledge bases exist yet."
            await user.should_see("Training generation is not available yet.")
            await user.should_see("No ingestion started on this page.")
            await user.should_not_see("indexed and ready")
            await user.should_not_see("In Progress")
            links = {link.props["href"] for link in user.find(ui.link).elements}
            assert {entry[2] for entry in NAVIGATION.values()} <= links

    asyncio.run(scenario())


def test_home_loads_real_catalog_names_with_uuid_values(catalog_path):
    records = [
        create_knowledge_base(name, catalog_path=catalog_path) for name in ["Guides", "Manuals"]
    ]
    original = catalog_path.read_bytes()

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            selector = next(iter(user.find(marker="knowledge-base-selector").elements))
            assert selector.enabled
            assert selector.options == {
                record["knowledge_base_id"]: record["name"] for record in records
            }
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 1})
            assert selector.value == records[1]["knowledge_base_id"]
            assert next(iter(user.find(marker="upload-documents").elements)).enabled
            assert not next(iter(user.find(marker="generate-training").elements)).enabled

    asyncio.run(scenario())
    assert catalog_path.read_bytes() == original


def test_selection_binds_to_page_state_and_is_isolated_between_clients(catalog_path):
    record = create_knowledge_base("Guides", catalog_path=catalog_path)
    states = []

    def page():
        state = {"selected_knowledge_base_id": None}
        states.append(state)
        show_knowledge_base_selector(state)
        label = ui.label("Unchanged")
        ui.button("Interact", on_click=lambda: label.set_text("Changed"))

    async def scenario():
        async with user_simulation(root=page) as first:
            await first.open("/")
            first.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            assert states[0]["selected_knowledge_base_id"] == record["knowledge_base_id"]
            first.find("Interact").click()
            await first.should_see("Changed")
            assert states[0]["selected_knowledge_base_id"] == record["knowledge_base_id"]
            selector = next(iter(first.find(marker="knowledge-base-selector").elements))
            assert selector.value == record["knowledge_base_id"]

            second = User(first.http_client)
            await second.open("/")
            assert states[1]["selected_knowledge_base_id"] is None
            assert states[0]["selected_knowledge_base_id"] == record["knowledge_base_id"]

    asyncio.run(scenario())


@pytest.mark.parametrize("content", ["invalid json", '[{"name":"Missing ID"}]', "null"])
def test_catalog_errors_do_not_crash_homepage(content, catalog_path):
    catalog_path.write_text(content)

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            selector = next(iter(user.find(marker="knowledge-base-selector").elements))
            assert not selector.enabled
            assert selector.error == "Knowledge bases could not be loaded."
            await user.should_see("Current Run")

    asyncio.run(scenario())
    assert catalog_path.read_text() == content


def test_unreadable_catalog_does_not_crash_homepage(catalog_path):
    catalog_path.mkdir()

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            selector = next(iter(user.find(marker="knowledge-base-selector").elements))
            assert not selector.enabled
            assert selector.error == "Knowledge bases could not be loaded."
            await user.should_see("Current Run")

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
