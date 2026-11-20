"""Dashboard capabilities stay accurate when backend services are unavailable."""

import asyncio
import threading
from functools import partial
from unittest.mock import AsyncMock, MagicMock

import pytest
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from trainly import home_ui, training_workflow
from trainly.home_ui import (
    NAVIGATION,
    show_homepage,
    show_knowledge_base_selector,
    show_service_page,
)
from trainly.knowledge_bases import create_knowledge_base, list_knowledge_bases
from trainly.learner_ui import training_modules_page
from trainly.lesson import Lesson, training_plan_to_lesson
from trainly.presentation import PresentationPlan, ScreenPresentation
from trainly.training_design import (
    SlideOutline,
    SourceCitation,
    SourceVersion,
    TrainingModule,
    TrainingPlan,
)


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


@pytest.fixture
def generation_setup(catalog_path, monkeypatch):
    kb = create_knowledge_base("Technical guides", catalog_path=catalog_path)
    plan = TrainingPlan(
        title="Technical preparation draft",
        overview="Draft for review",
        learning_objectives=["Read the supplied procedure."],
        modules=[
            TrainingModule(
                title="Preparation",
                estimated_duration_minutes=10,
                slides=[
                    SlideOutline(
                        title="Procedure", key_teaching_points=["Read the supplied procedure."]
                    )
                ],
            )
        ],
        evidence_gaps=["No maintenance guidance supplied."],
    )
    engine = MagicMock()
    engine.close = AsyncMock()
    create_engine = MagicMock(return_value=engine)
    store = MagicMock()
    model = MagicMock()
    graph = MagicMock()
    graph.invoke.return_value = {
        "training_plan": plan,
        "adapted_lesson": training_plan_to_lesson(plan, "New technicians"),
        "presentation_plan": PresentationPlan(
            screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
        ),
    }
    monkeypatch.setattr(home_ui, "create_engine", create_engine)
    monkeypatch.setattr(home_ui, "create_vector_store", MagicMock(return_value=store))
    monkeypatch.setattr(home_ui, "ChatOpenAI", MagicMock(return_value=model))
    monkeypatch.setattr(home_ui, "build_training_workflow", MagicMock(return_value=graph))
    monkeypatch.setenv("TRAINLY_VECTOR_SCHEMA", "technical_training_schema")
    monkeypatch.setenv("TRAINLY_TRAINING_MODEL", "technical-model")
    monkeypatch.setenv("TRAINLY_TRAINING_REASONING_EFFORT", "low")
    return kb["knowledge_base_id"], plan, engine, store, model, graph, create_engine


def complete_training_form(
    user, topic="Technical preparation", audience="New technicians", duration=10
):
    user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
    user.find(marker="generate-training").click()
    user.find(marker="training-topic").type(topic)
    user.find(marker="training-audience").type(audience)
    next(iter(user.find(marker="training-duration").elements)).set_value(duration)


def test_generate_training_runs_workflow_and_preserves_client_plan(generation_setup):
    kb_id, plan, engine, store, model, graph, _ = generation_setup

    async def scenario():
        async with user_simulation(root=show_homepage) as first:
            await first.open("/")
            assert not next(iter(first.find(marker="generate-training").elements)).enabled
            complete_training_form(first)
            first.find(marker="training-submit").click()
            await first.should_see("Completed: draft training plan available for review.")
            assert first.client.storage["training_plan"] is plan
            assert (
                first.client.storage["presentation_plan"]
                is graph.invoke.return_value["presentation_plan"]
            )
            assert first.client.storage["training_plan_knowledge_base_id"] == kb_id
            first.find(marker="training-close").click()
            assert first.client.storage["training_plan"] is plan
            second = User(first.http_client)
            await second.open("/")
            assert "training_plan" not in second.client.storage

    asyncio.run(scenario())
    graph.invoke.assert_called_once()
    inputs = graph.invoke.call_args.args[0]
    assert inputs == {
        "knowledge_base_id": kb_id,
        "topic": "Technical preparation",
        "target_audience": "New technicians",
        "duration_minutes": 10,
    }
    assert type(inputs["duration_minutes"]) is int
    context = graph.invoke.call_args.kwargs["context"]
    assert context.store is store and context.model is model
    assert context.schema_name == "technical_training_schema"
    home_ui.create_vector_store.assert_called_once_with(engine, "technical_training_schema")
    home_ui.ChatOpenAI.assert_called_once_with(model="technical-model", reasoning_effort="low")
    engine.close.assert_awaited_once()


@pytest.mark.parametrize(
    "topic,audience,duration",
    [("", "Staff", 10), ("Topic", "  ", 10), ("Topic", "Staff", None), ("Topic", "Staff", 1.5)],
)
def test_training_form_rejects_invalid_values_before_services(
    generation_setup, topic, audience, duration
):
    *_, create_engine = generation_setup

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user, topic, audience, duration)
            user.find(marker="training-submit").click()
            await user.should_see("Failed: complete the required fields with valid values.")
            assert "training_plan" not in user.client.storage

    asyncio.run(scenario())
    create_engine.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        ValueError("Document needs valid edition metadata"),
        RuntimeError("Private technical provider details"),
    ],
)
def test_training_errors_do_not_store_a_plan(generation_setup, error):
    _, _, engine, _, _, graph, _ = generation_setup
    graph.invoke.side_effect = error

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Failed:")
            if isinstance(error, ValueError):
                await user.should_see("Document needs valid edition metadata")
            else:
                await user.should_see("RuntimeError. Check service configuration and server logs.")
                await user.should_not_see("Private technical provider details")
            assert "training_plan" not in user.client.storage
            assert not user.client.storage["training_running"]

    asyncio.run(scenario())
    engine.close.assert_awaited_once()


def test_training_generation_keeps_ui_event_loop_responsive(generation_setup):
    _, plan, _, _, _, graph, _ = generation_setup
    finish = threading.Event()

    def generate(*args, **kwargs):
        assert threading.current_thread() is not threading.main_thread()
        if not finish.wait(timeout=5):
            raise RuntimeError("Technical test timed out")
        return {
            "training_plan": plan,
            "adapted_lesson": training_plan_to_lesson(plan, "New technicians"),
        }

    graph.invoke.side_effect = generate

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            try:
                await user.should_see("Running")
                assert not next(iter(user.find(marker="training-submit").elements)).enabled
                assert "training_plan" not in user.client.storage
                await asyncio.sleep(0)
            finally:
                finish.set()
            await user.should_see("Completed: draft training plan available for review.")

    asyncio.run(scenario())
    graph.invoke.assert_called_once()


def test_generation_ui_can_execute_the_real_compiled_graph(generation_setup, monkeypatch):
    kb_id, plan, _, store, model, _, _ = generation_setup
    model.with_structured_output.return_value.invoke.return_value = PresentationPlan(
        screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
    )
    source = SourceVersion(source_id="technical-guide", edition="1", pdf_sha256="a" * 64)
    resolver = MagicMock(return_value=[source])
    agent = MagicMock(return_value=plan)
    monkeypatch.setattr(
        home_ui, "build_training_workflow", training_workflow.build_training_workflow
    )
    monkeypatch.setattr(training_workflow, "resolve_knowledge_base_sources", resolver)
    monkeypatch.setattr(training_workflow, "design_training", agent)

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Completed: draft training plan available for review.")
            assert user.client.storage["training_plan"] is plan

    asyncio.run(scenario())
    resolver.assert_called_once_with(kb_id, schema_name="technical_training_schema")
    request, actual_store, actual_model = agent.call_args.args
    assert request.selected_sources == [source]
    assert actual_store is store and actual_model is model
    model.with_structured_output.assert_called_once_with(
        PresentationPlan, method="json_schema", strict=True
    )
    model.with_structured_output.return_value.invoke.assert_called_once()


def test_training_dialog_can_close_without_starting_generation(generation_setup):
    *_, create_engine = generation_setup

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-close").click()
            assert not next(iter(user.find(marker="training-dialog").elements)).value

    asyncio.run(scenario())
    create_engine.assert_not_called()


@pytest.mark.parametrize("response", [{}, {"training_plan": {}}])
def test_missing_workflow_plan_is_reported_as_failure(generation_setup, response):
    _, _, engine, _, _, graph, _ = generation_setup
    graph.invoke.return_value = response

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Failed: The workflow did not return a validated TrainingPlan")
            assert "training_plan" not in user.client.storage

    asyncio.run(scenario())
    engine.close.assert_awaited_once()


def test_missing_training_schema_is_shown_before_service_creation(generation_setup, monkeypatch):
    *_, create_engine = generation_setup
    monkeypatch.delenv("TRAINLY_VECTOR_SCHEMA")

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Failed: Set TRAINLY_VECTOR_SCHEMA before generating training")
            assert "training_plan" not in user.client.storage

    asyncio.run(scenario())
    create_engine.assert_not_called()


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
            assert next(iter(first.find(marker="generate-training").elements)).enabled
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
            await user.should_see("Generated training is a draft for human review.")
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
            assert next(iter(user.find(marker="generate-training").elements)).enabled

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


def test_generated_adapted_lesson_preview_navigation_and_client_isolation(generation_setup):
    kb_id, plan, _, _, _, graph, _ = generation_setup
    lesson = graph.invoke.return_value["adapted_lesson"]
    citation = SourceCitation(
        source_id="technical-guide",
        edition="1",
        pdf_sha256="a" * 64,
        chunk_id="technical:1",
        title="Technical guide",
        source_pages=[2, 3],
        source_item_refs=["#/texts/1"],
        url="https://example.com/technical.pdf",
    )
    lesson.screens[0].key_teaching_points = [
        "Learner-friendly technical fixture wording.",
        "Then inspect the technical fixture label.",
    ]
    lesson.screens[0].citations = [citation]
    second_screen = lesson.screens[0].model_copy(deep=True)
    second_screen.title = "Second screen"
    second_screen.key_teaching_points = [
        "Second technical fixture point.",
        "A separate complete fixture point.",
    ]
    lesson.screens.append(second_screen)
    graph.invoke.return_value["presentation_plan"] = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type="timeline", point_indices=[1, 2]),
            ScreenPresentation(
                screen_number=2, presentation_type="comparison", comparison_groups=[[1], [2]]
            ),
        ]
    )
    before = lesson.model_dump()
    plan_before = plan.model_dump()

    async def scenario():
        async with user_simulation(root=show_homepage) as first:
            await first.open("/")
            complete_training_form(first)
            await first.should_not_see("Preview Training")
            first.find(marker="training-submit").click()
            await first.should_see("Completed: draft training plan available for review.")
            assert first.client.storage["adapted_lesson"] is lesson
            first.find(marker="preview-training").click()
            await first.should_see(
                "Preview only · human review required · not approved or published."
            )
            await first.should_see("DRAFT")
            await first.should_see("Incomplete lesson · human review required")
            await first.should_see(lesson.learning_objectives[0])
            await first.should_see(lesson.evidence_gaps[0])
            await first.should_see("Screen 1 of 2")
            await first.should_see("Presentation: timeline")
            await first.should_see(lesson.screens[0].key_teaching_points[0])
            await first.should_see("Source: Technical guide · PDF pages 2, 3")
            first.find("Source: Technical guide · PDF pages 2, 3").click()
            await first.should_see('"chunk_id": "technical:1"')
            await first.should_see('"source_item_refs"')
            assert not next(iter(first.find(marker="previous").elements)).enabled
            first.find(marker="next").click()
            await first.should_see("Screen 2 of 2")
            await first.should_see("Presentation: comparison")
            await first.should_see(lesson.screens[1].key_teaching_points[0])
            assert not next(iter(first.find(marker="next").elements)).enabled
            first.find(marker="previous").click()
            await first.should_see("Screen 1 of 2")
            second = User(first.http_client)
            await second.open("/")
            assert "adapted_lesson" not in second.client.storage
            assert "presentation_plan" not in second.client.storage
            assert "training_preview" not in second.client.storage
            complete_training_form(second)
            await second.should_not_see("Preview Training")
            await second.should_not_see(lesson.screens[0].key_teaching_points[0])
            first.find(marker="close-preview").click()
            first.find(marker="preview-training").click()
            await first.should_see("Screen 1 of 2")
            assert first.client.storage["training_plan_knowledge_base_id"] == kb_id

    asyncio.run(scenario())
    assert lesson.model_dump() == before
    assert plan.model_dump() == plan_before
    graph.invoke.assert_called_once()


@pytest.mark.parametrize("adapted_lesson", [None, {}, {"title": "Unvalidated"}])
def test_missing_or_invalid_adapted_lesson_is_not_previewable(generation_setup, adapted_lesson):
    _, plan, engine, _, _, graph, _ = generation_setup
    graph.invoke.return_value = {"training_plan": plan, "adapted_lesson": adapted_lesson}

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Failed: The workflow did not return a validated adapted Lesson")
            await user.should_not_see("Preview Training")
            assert "adapted_lesson" not in user.client.storage
            assert "training_plan" not in user.client.storage

    asyncio.run(scenario())
    engine.close.assert_awaited_once()


def test_new_run_discards_previous_preview_even_when_generation_fails(generation_setup):
    kb_id, _, _, _, _, graph, _ = generation_setup

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Completed: draft training plan available for review.")
            user.find(marker="preview-training").click()
            user.find(marker="close-preview").click()
            graph.invoke.side_effect = ValueError("Technical generation failed")
            user.find(marker="training-submit").click()
            await user.should_see("Failed: Technical generation failed")
            await user.should_not_see("Preview Training")
            assert "adapted_lesson" not in user.client.storage
            assert "training_preview" not in user.client.storage
            assert "presentation_plan" not in user.client.storage
            assert "training_plan" not in user.client.storage
            with user.client:
                home_ui.preview_training(kb_id)
            await user.should_see("No completed lesson is available for this knowledge base.")

    asyncio.run(scenario())


def test_preview_rejects_another_knowledge_base_and_running_results(generation_setup):
    kb_id, _, _, _, _, _, _ = generation_setup

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Completed: draft training plan available for review.")
            with user.client:
                home_ui.preview_training("other-kb")
                user.client.storage["training_running"] = True
                home_ui.preview_training(kb_id)
            assert "training_preview" not in user.client.storage
            await user.should_see("No completed lesson is available for this knowledge base.")

    asyncio.run(scenario())


@pytest.mark.parametrize("presentation", [None, {}])
def test_generation_missing_or_invalid_presentation_keeps_text_preview(
    generation_setup, presentation
):
    *_, graph, _ = generation_setup
    graph.invoke.return_value["presentation_plan"] = presentation

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Completed: draft training plan available for review.")
            user.find(marker="preview-training").click()
            await user.should_see(
                "Presentation plan unavailable or invalid. Showing text-only content."
            )
            await user.should_see("Read the supplied procedure.")
            assert user.client.storage["presentation_plan"] is None

    asyncio.run(scenario())
    graph.invoke.assert_called_once()


def test_subsequent_generation_replaces_presentation_in_client_storage(generation_setup):
    *_, graph, _ = generation_setup
    graph.invoke.return_value["adapted_lesson"].screens[0].key_teaching_points.append(
        "Second complete fixture point."
    )
    finish = threading.Event()

    def subsequent_run(*args, **kwargs):
        if not finish.wait(timeout=5):
            raise RuntimeError("Technical test timed out")
        return graph.invoke.return_value

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Completed: draft training plan available for review.")
            user.find(marker="preview-training").click()
            await user.should_see("Presentation: explanation")
            user.find(marker="close-preview").click()
            replacement = PresentationPlan(
                screens=[
                    ScreenPresentation(
                        screen_number=1,
                        presentation_type="comparison",
                        comparison_groups=[[1], [2]],
                    )
                ]
            )
            graph.invoke.return_value["presentation_plan"] = replacement
            graph.invoke.side_effect = subsequent_run
            user.find(marker="training-submit").click()
            try:
                await user.should_see("Running")
                assert "presentation_plan" not in user.client.storage
            finally:
                finish.set()
            await user.should_see("Completed: draft training plan available for review.")
            assert user.client.storage["presentation_plan"] is replacement
            user.find(marker="preview-training").click()
            await user.should_see("Presentation: comparison")
            await user.should_not_see("Presentation: explanation")

    asyncio.run(scenario())
    assert graph.invoke.call_count == 2
