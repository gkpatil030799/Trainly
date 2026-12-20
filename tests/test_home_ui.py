"""Dashboard capabilities stay accurate when backend services are unavailable."""

import asyncio
import json
import threading
from functools import partial
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_postgres import PGVectorStore
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from trainly import api, backend, home_ui, training_drafts, training_workflow
from trainly.adaptation import AdaptedContent, MeaningReview
from trainly.home_ui import (
    NAVIGATION,
    show_homepage,
    show_knowledge_base_selector,
    show_service_page,
)
from trainly.knowledge_bases import create_knowledge_base, list_knowledge_bases
from trainly.learner_ui import training_modules_page
from trainly.lesson import Lesson, training_plan_to_lesson
from trainly.presentation import PresentationPlan, ScreenPresentation, VisualBlock
from trainly.training_design import (
    SlideOutline,
    SourceCitation,
    SourceVersion,
    TrainingModule,
    TrainingPlan,
    TrainingRequest,
)
from trainly.training_feedback import FeedbackChange, FeedbackInterpretation
from trainly.training_validation import GroundingReview, PointReview


@pytest.fixture(autouse=True)
def catalog_path(tmp_path, monkeypatch, http_backend):
    path = tmp_path / "knowledge_bases.json"
    monkeypatch.setattr(
        api, "list_knowledge_bases", partial(list_knowledge_bases, catalog_path=path)
    )
    monkeypatch.setattr(
        api, "create_knowledge_base", partial(create_knowledge_base, catalog_path=path)
    )
    return path


@pytest.fixture(autouse=True)
def draft_directory(tmp_path, monkeypatch):
    directory = tmp_path / "training_drafts"
    for name in (
        "save_training_draft",
        "save_training_revision",
        "load_training_draft",
        "list_training_drafts",
    ):
        monkeypatch.setattr(api, name, partial(getattr(training_drafts, name), directory=directory))
    return directory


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
    graph.output = {
        "training_request": TrainingRequest(
            topic="Technical preparation",
            target_audience="New technicians",
            duration_minutes=10,
            selected_sources=[
                SourceVersion(source_id="technical", edition="", pdf_sha256="a" * 64)
            ],
        ),
        "training_plan": plan,
        "adapted_lesson": training_plan_to_lesson(plan, "New technicians"),
        "presentation_plan": PresentationPlan(
            screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
        ),
    }

    def stream(*args, **kwargs):
        for stage in home_ui.TRAINING_STAGES:
            yield "custom", {"stage": stage, "status": "Running"}
            yield "custom", {"stage": stage, "status": "Completed"}
        yield "updates", {"content_adaptation": graph.output}

    graph.stream.side_effect = stream
    monkeypatch.setattr(backend, "create_engine", create_engine)
    monkeypatch.setattr(backend, "create_vector_store", MagicMock(return_value=store))
    monkeypatch.setattr(backend, "ChatOpenAI", MagicMock(return_value=model))
    monkeypatch.setattr(backend, "build_training_workflow", MagicMock(return_value=graph))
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
            await first.should_see("Your training draft is ready!", retries=10)
            assert first.client.storage["training_plan"] == plan
            assert first.client.storage["presentation_plan"] == graph.output["presentation_plan"]
            assert first.client.storage["training_plan_knowledge_base_id"] == kb_id
            first.find(marker="training-close").click()
            assert first.client.storage["training_plan"] == plan
            second = User(first.http_client)
            await second.open("/")
            assert "training_plan" not in second.client.storage

    asyncio.run(scenario())
    graph.stream.assert_called_once()
    inputs = graph.stream.call_args.args[0]
    assert inputs == {
        "knowledge_base_id": kb_id,
        "topic": "Technical preparation",
        "target_audience": "New technicians",
        "duration_minutes": 10,
    }
    assert type(inputs["duration_minutes"]) is int
    context = graph.stream.call_args.kwargs["context"]
    assert context.store is store and context.model is model
    assert context.schema_name == "technical_training_schema"
    backend.create_vector_store.assert_called_once_with(engine, "technical_training_schema")
    backend.ChatOpenAI.assert_called_once_with(model="technical-model", reasoning_effort="low")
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
    graph.stream.side_effect = error

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Failed:")
            if isinstance(error, ValueError):
                await user.should_see("Document needs valid edition metadata")
            else:
                await user.should_see(
                    "Operation failed. Check the model/database connection and backend logs."
                )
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
        yield (
            "updates",
            {
                "content_adaptation": {
                    **graph.output,
                    "training_plan": plan,
                    "adapted_lesson": training_plan_to_lesson(plan, "New technicians"),
                }
            },
        )

    graph.stream.side_effect = generate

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
            await user.should_see("Your training draft is ready!", retries=10)

    asyncio.run(scenario())
    graph.stream.assert_called_once()


def test_generation_ui_can_execute_the_real_compiled_graph(generation_setup, monkeypatch):
    kb_id, plan, _, store, model, _, _ = generation_setup
    model.with_structured_output.return_value.invoke.return_value = PresentationPlan(
        screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
    )
    source = SourceVersion(source_id="technical-guide", edition="1", pdf_sha256="a" * 64)
    resolver = MagicMock(return_value=[source])
    agent = MagicMock(return_value=plan)
    monkeypatch.setattr(
        backend, "build_training_workflow", training_workflow.build_training_workflow
    )
    monkeypatch.setattr(training_workflow, "resolve_knowledge_base_sources", resolver)
    monkeypatch.setattr(training_workflow, "design_training", agent)

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Your training draft is ready!", retries=10)
            assert user.client.storage["training_plan"] == plan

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
    graph.output = response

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
            await user.should_see("No operation started on this page.")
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
    lesson = graph.output["adapted_lesson"]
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
    graph.output["presentation_plan"] = PresentationPlan(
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
            await first.should_see("Your training draft is ready!", retries=10)
            assert first.client.storage["adapted_lesson"] == lesson
            first.find(marker="preview-training").click()
            await first.should_see(
                "Preview only · human review required · not approved or published."
            )
            await first.should_see("DRAFT")
            await first.should_see("Incomplete lesson · human review required")
            await first.should_see(lesson.learning_objectives[0])
            await first.should_see(lesson.evidence_gaps[0])
            await first.should_see("Screen 1 of 2")
            await first.should_see(marker="timeline-layout")
            await first.should_see(lesson.screens[0].key_teaching_points[0])
            await first.should_see("Source: Technical guide · PDF pages 2, 3")
            first.find("Source: Technical guide · PDF pages 2, 3").click()
            await first.should_see('"chunk_id": "technical:1"')
            await first.should_see('"source_item_refs"')
            assert not next(iter(first.find(marker="previous").elements)).enabled
            first.find(marker="next").click()
            await first.should_see("Screen 2 of 2")
            await first.should_see(marker="comparison-layout")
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
    graph.stream.assert_called_once()


@pytest.mark.parametrize("adapted_lesson", [None, {}, {"title": "Unvalidated"}])
def test_missing_or_invalid_adapted_lesson_is_not_previewable(generation_setup, adapted_lesson):
    _, plan, engine, _, _, graph, _ = generation_setup
    graph.output = {**graph.output, "training_plan": plan, "adapted_lesson": adapted_lesson}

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
            await user.should_see("Your training draft is ready!", retries=10)
            user.find(marker="preview-training").click()
            user.find(marker="close-preview").click()
            graph.stream.side_effect = ValueError("Technical generation failed")
            user.find(marker="training-submit").click()  # Reopen the form.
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
            await user.should_see("Your training draft is ready!", retries=10)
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
    graph.output["presentation_plan"] = presentation

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Your training draft is ready!", retries=10)
            user.find(marker="preview-training").click()
            await user.should_see(
                "Presentation plan unavailable or invalid. Showing text-only content."
            )
            await user.should_see("Read the supplied procedure.")
            assert user.client.storage["presentation_plan"] is None

    asyncio.run(scenario())
    graph.stream.assert_called_once()


def test_subsequent_generation_replaces_presentation_in_client_storage(generation_setup):
    *_, graph, _ = generation_setup
    graph.output["adapted_lesson"].screens[0].key_teaching_points.append(
        "Second complete fixture point."
    )
    finish = threading.Event()

    def subsequent_run(*args, **kwargs):
        if not finish.wait(timeout=5):
            raise RuntimeError("Technical test timed out")
        yield "updates", {"content_adaptation": graph.output}

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Your training draft is ready!", retries=10)
            user.find(marker="preview-training").click()
            await user.should_see(marker="explanation-layout")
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
            graph.output["presentation_plan"] = replacement
            graph.stream.side_effect = subsequent_run
            user.find(marker="training-submit").click()  # Reopen the form.
            user.find(marker="training-submit").click()
            try:
                await user.should_see("Running")
                assert "presentation_plan" not in user.client.storage
            finally:
                finish.set()
            await user.should_see("Your training draft is ready!", retries=10)
            assert user.client.storage["presentation_plan"] == replacement
            user.find(marker="preview-training").click()
            await user.should_see(marker="comparison-layout")
            await user.should_not_see(marker="explanation-layout")

    asyncio.run(scenario())
    assert graph.stream.call_count == 2


def test_training_progress_closes_reopens_and_prevents_duplicate_runs(
    generation_setup, monkeypatch
):
    kb_id, plan, _, _, _, _, _ = generation_setup
    finish = threading.Event()

    def design(*args):
        if not finish.wait(timeout=5):
            raise RuntimeError("Technical test timed out")
        return plan

    agent = MagicMock(side_effect=design)
    monkeypatch.setattr(
        backend, "build_training_workflow", training_workflow.build_training_workflow
    )
    monkeypatch.setattr(training_workflow, "design_training", agent)
    monkeypatch.setattr(
        training_workflow,
        "resolve_knowledge_base_sources",
        MagicMock(
            return_value=[SourceVersion(source_id="technical", edition="", pdf_sha256="a" * 64)]
        ),
    )
    monkeypatch.setattr(
        training_workflow,
        "plan_presentation",
        MagicMock(
            return_value=PresentationPlan(
                screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
            )
        ),
    )

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            try:
                await user.should_see("Running: Training Design")
                progress = user.client.storage["current_run"]
                assert progress["training_design"] == "Running"
                assert progress["learning_experience"] == "Pending"
                assert progress["content_adaptation"] == "Pending"
                assert progress["knowledge_base_id"] == kb_id
                assert not next(iter(user.find(marker="training-submit").elements)).enabled
                assert next(iter(user.find(marker="training-close").elements)).enabled
                user.find(marker="training-submit").click()  # A queued duplicate is ignored.
                user.find(marker="training-close").click()
                dialog = user.client.storage["training_dialog"]
                assert not dialog.value
                user.find(marker="view-current-progress").click()
                assert dialog.value
                user.find(marker="training-close").click()
                user.find(marker="generate-training").click()
                assert user.client.storage["training_dialog"] is dialog and dialog.value
                second = User(user.http_client)
                await second.open("/")
                assert not second.client.storage["current_run"]
                await second.should_see("No operation started on this page.")
            finally:
                finish.set()
            await user.should_see("Your training draft is ready!", retries=10)
            assert progress["screen_count"] == "1"
            assert progress["title"] == plan.title
            assert all(progress[stage] == "Completed" for stage in home_ui.TRAINING_STAGES)
            user.find(marker="training-close").click()
            # Refreshable cards are rebuilt on the next event-loop turn.
            await user.should_see(marker="current-run-preview", retries=10)
            user.find(marker="current-run-preview").click()
            await user.should_see("Screen 1 of 1")
            await user.should_see("DRAFT")

    asyncio.run(scenario())
    agent.assert_called_once()


def test_failure_marks_actual_stage_and_retry_can_succeed(generation_setup):
    *_, graph, _ = generation_setup
    initial_stream = graph.stream.side_effect

    def fail(*args, **kwargs):
        yield "custom", {"stage": "training_design", "status": "Running"}
        yield "custom", {"stage": "training_design", "status": "Completed"}
        yield "custom", {"stage": "content_adaptation", "status": "Running"}
        yield "custom", {"stage": "content_adaptation", "status": "Completed"}
        yield "custom", {"stage": "learning_experience", "status": "Running"}
        raise RuntimeError("Private provider diagnostics")

    graph.stream.side_effect = fail

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Failed during Learning Experience")
            await user.should_not_see("Private provider diagnostics")
            progress = user.client.storage["current_run"]
            assert progress["training_design"] == "Completed"
            assert progress["learning_experience"] == "Failed"
            assert progress["content_adaptation"] == "Completed"
            await user.should_see("Retry")
            graph.stream.side_effect = initial_stream
            user.find(marker="training-submit").click()
            await user.should_see("Your training draft is ready!", retries=10)
            assert progress["status"] == "Completed"
            assert progress["error"] is None

    asyncio.run(scenario())
    assert graph.stream.call_count == 2


def test_current_run_ignores_older_operation_events(generation_setup, monkeypatch):
    callbacks = []
    original = home_ui.show_upload_button

    def capture_callback(state, on_progress):
        callbacks.append(on_progress)
        original(state, on_progress)

    monkeypatch.setattr(home_ui, "show_upload_button", capture_callback)

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            old = {"run_id": "upload-1", "kind": "ingestion", "status": "Processing"}
            new = {"run_id": "training-2", "kind": "training", "status": "Running"}
            with user.client:
                callbacks[0]({**old, "event": "start"})
                callbacks[0]({**new, "event": "start"})
                callbacks[0]({**old, "event": "update", "status": "Indexed"})
            assert user.client.storage["current_run"]["run_id"] == "training-2"
            assert user.client.storage["current_run"]["status"] == "Running"
            await user.should_not_see("Indexing and knowledge-base association completed")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "documents, expected",
    [([], "No associated documents yet"), ([{}, {}], "2 document(s) associated")],
)
def test_selection_shows_actual_name_and_honest_source_status(
    generation_setup, monkeypatch, documents, expected
):
    monkeypatch.setattr(
        home_ui, "list_documents_for_knowledge_base", MagicMock(return_value=documents)
    )

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            await user.should_see("Selected: Technical guides")
            await user.should_see(expected)
            await user.should_not_see("indexed and ready")

    asyncio.run(scenario())


def test_delayed_training_callback_cannot_change_a_newer_run(generation_setup, monkeypatch):
    _, plan, _, _, _, graph, _ = generation_setup
    callbacks = []
    finish = threading.Event()

    def generate(*args, **kwargs):
        callbacks.append(args[-1])
        if len(callbacks) == 2 and not finish.wait(timeout=5):
            raise RuntimeError("Technical test timed out")
        return (
            plan,
            graph.output["adapted_lesson"],
            graph.output["presentation_plan"],
            graph.output["training_request"],
        )

    monkeypatch.setattr(home_ui, "generate_training_plan", generate)

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Your training draft is ready!", retries=10)
            user.find(marker="training-submit").click()  # Edit details first.
            user.find(marker="training-submit").click()
            try:
                await user.should_see("Running")
                callbacks[0]({"stage": "content_adaptation", "status": "Completed"})
                await asyncio.sleep(0)
                assert user.client.storage["training_run"]["content_adaptation"] == "Pending"
                assert user.client.storage["current_run"]["content_adaptation"] == "Pending"
            finally:
                finish.set()
            await user.should_see("Your training draft is ready!", retries=10)

    asyncio.run(scenario())
    assert len(callbacks) == 2


def test_source_status_lookup_failure_keeps_selection_usable(generation_setup, monkeypatch):
    monkeypatch.setattr(
        home_ui, "list_documents_for_knowledge_base", MagicMock(side_effect=OSError)
    )

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            await user.should_see("Selected: Technical guides")
            await user.should_see("Source availability could not be checked")
            assert next(iter(user.find(marker="generate-training").elements)).enabled

    asyncio.run(scenario())


def test_repeated_generation_after_parent_removes_preview(generation_setup):
    kb_id, _, _, _, _, graph, _ = generation_setup

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            for _ in range(3):
                complete_training_form(user)
                user.find(marker="training-submit").click()
                await user.should_see("Edit details")
                assert user.client.storage["training_running"] is False
                assert user.client.storage["training_plan_knowledge_base_id"] == kb_id
                user.find(marker="preview-training").click()
                preview = user.client.storage["training_preview"]
                user.find(marker="close-preview").click()
                user.find(marker="training-close").click()
                # Reopening the form removes its old dialog and the nested preview.
                user.find(marker="generate-training").click()
                assert preview.is_deleted
                user.find(marker="training-close").click()

    asyncio.run(scenario())
    assert graph.stream.call_count == 3


@pytest.mark.parametrize("generation_delay", [0, 0.35])
def test_preview_can_replace_an_already_removed_dialog(generation_setup, generation_delay):
    *_, graph, _ = generation_setup
    original_stream = graph.stream.side_effect

    def delayed_stream(*args, **kwargs):
        threading.Event().wait(generation_delay)
        yield from original_stream(*args, **kwargs)

    graph.stream.side_effect = delayed_stream

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Your training draft is ready!", retries=10)
            await user.should_see("Edit details")
            user.find(marker="preview-training").click()
            previous = user.client.storage["training_preview"]
            with user.client:
                previous.delete()
            user.find(marker="preview-training").click()
            assert user.client.storage["training_preview"] is not previous
            await user.should_see("Screen 1 of 1")

    asyncio.run(scenario())


def test_training_startup_failure_releases_run_and_allows_retry(generation_setup):
    kb_id, _, _, _, _, graph, _ = generation_setup

    def fail_first_publish(event):
        if progress_callback.call_count == 1:
            raise RuntimeError("Startup failed")

    progress_callback = MagicMock(side_effect=fail_first_publish)

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            with user.client:
                home_ui.show_training_dialog(kb_id, on_progress=progress_callback)
            user.find(marker="training-topic").type("Technical preparation")
            user.find(marker="training-audience").type("New technicians")
            next(iter(user.find(marker="training-duration").elements)).set_value(10)
            user.find(marker="training-submit").click()
            await user.should_see("Failed: Training could not complete.")
            assert user.client.storage["training_running"] is False
            graph.stream.assert_not_called()
            user.find(marker="training-submit").click()
            await user.should_see("Edit details")
            assert user.client.storage["training_running"] is False

    asyncio.run(scenario())
    graph.stream.assert_called_once()


def test_removed_dialog_does_not_allow_a_concurrent_run(generation_setup):
    kb_id, _, _, _, _, graph, _ = generation_setup

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            dialog = user.client.storage["training_dialog"]
            user.client.storage.update(training_running=True, training_run_id="active-run")
            with user.client:
                dialog.delete()
                home_ui.show_training_dialog(kb_id)
            assert user.client.storage["training_dialog"] is dialog
            assert user.client.storage["training_running"] is True
            assert user.client.storage["training_run_id"] == "active-run"
            graph.stream.assert_not_called()

    asyncio.run(scenario())


def test_generated_training_can_be_saved_and_reopened_by_another_client(
    generation_setup, draft_directory
):
    kb_id, _, _, _, _, graph, _ = generation_setup

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            # Keep the handler in this test module so NiceGUI does not unload Trainly.
            @ui.page("/saved-trainings")
            def saved_page():
                home_ui.show_saved_trainings()

            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Edit details")
            assert user.client.storage["training_request"] == graph.output["training_request"]
            user.find(marker="preview-training").click()
            user.find(marker="save-draft").click()
            await user.should_see("Draft saved. It is available in Saved Trainings.")
            user.find(marker="save-draft").click()  # A queued second click is idempotent.
            assert len(list(draft_directory.glob("*.json"))) == 1
            record = next(draft_directory.glob("*.json"))
            draft = training_drafts.load_training_draft(record.stem, directory=draft_directory)
            assert str(draft.knowledge_base_id) == kb_id
            assert draft.training_request == graph.output["training_request"]
            assert draft.lesson == graph.output["adapted_lesson"]
            other = User(user.http_client)
            await other.open("/saved-trainings")
            await other.should_see(draft.lesson.title)
            other.find(marker=f"open-draft-{draft.draft_id}").click()
            await other.should_see("Screen 1 of 1")
            await other.should_see("DRAFT")
            assert "adapted_lesson" not in other.client.storage
            assert other.client.storage["saved_training_id"] == str(draft.draft_id)
            assert "saved_training_id" not in user.client.storage
            graph.stream.assert_called_once()

    asyncio.run(scenario())


def test_save_failure_allows_retry_without_duplicate_files(
    generation_setup, draft_directory, monkeypatch
):
    real_save = api.save_training_draft
    save = MagicMock(side_effect=OSError("No space"))
    monkeypatch.setattr(api, "save_training_draft", save)

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Edit details")
            user.find(marker="preview-training").click()
            user.find(marker="save-draft").click()
            await user.should_see("Storage is unavailable or invalid.")
            assert next(iter(user.find(marker="save-draft").elements)).enabled
            assert not list(draft_directory.glob("*.json"))
            monkeypatch.setattr(api, "save_training_draft", real_save)
            user.find(marker="save-draft").click()
            await user.should_see("Draft saved.")
            assert len(list(draft_directory.glob("*.json"))) == 1

    asyncio.run(scenario())


def test_save_rejects_missing_original_request_and_stale_preview(generation_setup, draft_directory):
    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-submit").click()
            await user.should_see("Edit details")
            user.find(marker="preview-training").click()
            request = user.client.storage.pop("training_request")
            user.find(marker="save-draft").click()
            await user.should_see("The original training request is unavailable.")
            user.client.storage["training_request"] = request
            user.client.storage["training_run_id"] = "a-new-run"
            user.find(marker="save-draft").click()
            await user.should_see("This preview is no longer current.")
            assert not list(draft_directory.glob("*.json"))

    asyncio.run(scenario())


def test_saved_training_page_handles_corrupt_and_missing_files(draft_directory):
    identifier = str(uuid4())
    draft_directory.mkdir()
    path = draft_directory / f"{identifier}.json"
    path.write_text("{broken")

    async def scenario():
        async with user_simulation(root=home_ui.show_saved_trainings) as user:
            await user.open("/")
            await user.should_see("Unavailable saved draft:")
            with user.client:
                home_ui.open_saved_training(identifier)
            await user.should_see("Saved training could not be opened.")
            path.unlink()
            with user.client:
                home_ui.open_saved_training(identifier)
            await user.should_see("Saved training could not be opened.")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "instructions", ["", " \n", "Focus on practical examples.\nUse clear language."]
)
def test_optional_form_instructions_reach_the_request_and_saved_draft(
    generation_setup, draft_directory, instructions
):
    _, _, _, _, _, graph, _ = generation_setup
    original = graph.stream.side_effect

    def stream(inputs, **kwargs):
        graph.output["training_request"] = TrainingRequest.model_validate(
            {
                **graph.output["training_request"].model_dump(),
                "additional_instructions": inputs.get("additional_instructions"),
            }
        )
        yield from original(inputs, **kwargs)

    graph.stream.side_effect = stream

    async def scenario():
        async with user_simulation(root=show_homepage) as user:
            await user.open("/")
            complete_training_form(user)
            user.find(marker="training-additional-instructions").type(instructions)
            user.find(marker="training-submit").click()
            await user.should_see("Edit details")
            assert user.client.storage["training_request"].additional_instructions == (
                instructions.strip() or None
            )
            user.find(marker="preview-training").click()
            user.find(marker="save-draft").click()
            await user.should_see("Draft saved.")
            path = next(draft_directory.glob("*.json"))
            reopened = training_drafts.load_training_draft(path.stem, directory=draft_directory)
            assert reopened.training_request.additional_instructions == (
                instructions.strip() or None
            )

    asyncio.run(scenario())
    inputs = graph.stream.call_args.args[0]
    if instructions.strip():
        assert inputs["additional_instructions"] == instructions
    else:
        assert "additional_instructions" not in inputs


def test_instruction_input_is_separate_for_each_client(generation_setup):
    async def scenario():
        async with user_simulation(root=show_homepage) as first:
            await first.open("/")
            complete_training_form(first)
            first.find(marker="training-additional-instructions").type("Use practical examples.")
            second = User(first.http_client)
            await second.open("/")
            complete_training_form(second)
            assert (
                next(iter(second.find(marker="training-additional-instructions").elements)).value
                == ""
            )
            assert next(
                iter(first.find(marker="training-additional-instructions").elements)
            ).value == ("Use practical examples.")
            assert "training_request" not in second.client.storage

    asyncio.run(scenario())


@pytest.fixture
def feedback_draft(generation_setup, draft_directory):
    kb_id, _, _, _, _, graph, _ = generation_setup
    lesson = graph.output["adapted_lesson"].model_copy(deep=True)
    citation = SourceCitation(
        source_id="technical",
        edition="",
        pdf_sha256="a" * 64,
        chunk_id="technical:1",
        title="Synthetic procedure fixture",
        source_pages=[2],
        source_item_refs=["#/texts/1"],
    )
    lesson.screens = [
        SlideOutline(
            title="Preparation",
            key_teaching_points=["Read the supplied procedure."],
            citations=[citation],
        ),
        SlideOutline(
            title="Labels",
            key_teaching_points=["Inspect the equipment label."],
            citations=[citation],
        ),
    ]
    return training_drafts.save_training_draft(
        lesson,
        PresentationPlan(
            screens=[
                ScreenPresentation(screen_number=i, presentation_type="explanation") for i in (1, 2)
            ]
        ),
        graph.output["training_request"],
        kb_id,
        directory=draft_directory,
    )


@pytest.fixture
def feedback_provider(monkeypatch):
    """Only external providers are mocked; dispatch and revision validation are real."""
    model = MagicMock(spec=ChatOpenAI)
    monkeypatch.setattr(backend, "ChatOpenAI", MagicMock(return_value=model))
    engine = MagicMock()
    engine.close = AsyncMock()
    create_engine = MagicMock(return_value=engine)
    store = MagicMock(spec=PGVectorStore)
    monkeypatch.setattr(backend, "create_engine", create_engine)
    monkeypatch.setattr(backend, "create_vector_store", MagicMock(return_value=store))
    monkeypatch.setenv("TRAINLY_VECTOR_SCHEMA", "isolated_test_schema")
    return model, engine, create_engine, store


def visual_classification():
    return FeedbackInterpretation(
        classification="visual_presentation_improvement",
        changes=[
            FeedbackChange(
                improvement_type="visual_presentation_improvement",
                requested_change="Improve visual presentation.",
                screen_numbers=[2],
            )
        ],
        clarification_question=None,
    )


def test_saved_draft_visual_feedback_preview_and_discard(
    feedback_draft, feedback_provider, draft_directory
):
    model, _, create_engine, _ = feedback_provider
    proposal = PresentationPlan(
        screens=[
            ScreenPresentation(
                screen_number=1,
                presentation_type="composition",
                blocks=[VisualBlock(kind="explanation", point_indices=[1])],
            )
        ]
    )
    model.with_structured_output.return_value.invoke.side_effect = [
        visual_classification(),
        proposal,
    ]
    path = draft_directory / f"{feedback_draft.draft_id}.json"
    before = path.read_bytes()

    async def scenario():
        async with user_simulation(root=lambda: home_ui.show_saved_trainings()) as user:
            await user.open("/")
            user.find(marker=f"open-draft-{feedback_draft.draft_id}").click()
            user.find(marker="next").click()
            user.find(marker="give-feedback").click()
            assert next(iter(user.find(marker="feedback-screen").elements)).value == 2
            user.find(marker="feedback-submit").click()
            await user.should_see("Select a screen and enter feedback.")
            model.with_structured_output.assert_not_called()
            user.find(marker="feedback-text").type("Make this visually clearer.")
            user.find(marker="feedback-submit").click()
            await user.should_see("Proposal ready for review.", retries=10)
            await user.should_see("Original vs. Proposed Revision", retries=10)
            await user.should_see("DRAFT · NOT SAVED")
            await user.should_see("Source: Synthetic procedure fixture · PDF pages 2")
            assert user.find(marker="composition-layout").elements
            dialog = user.client.storage["training_feedback_dialog"]
            user.find(marker="feedback-discard").click()
            assert dialog.is_deleted
            user.find(marker="give-feedback").click()
            assert next(iter(user.find(marker="feedback-text").elements)).value == ""
            await user.should_not_see("Original vs. Proposed Revision")
            assert user.client.storage["saved_training_id"] == str(feedback_draft.draft_id)

    asyncio.run(scenario())
    assert path.read_bytes() == before
    assert (
        training_drafts.load_training_draft(str(feedback_draft.draft_id), directory=draft_directory)
        == feedback_draft
    )
    assert model.with_structured_output.return_value.invoke.call_count == 2
    create_engine.assert_not_called()
    messages = model.with_structured_output.return_value.invoke.call_args_list

    assert json.loads(messages[0].args[0][1][1])["feedback"]["screen_number"] == 2
    assert json.loads(messages[1].args[0][1][1])["visual_feedback"] == "Make this visually clearer."


def test_saved_draft_wording_feedback_uses_both_verifiers(
    feedback_draft, feedback_provider, draft_directory
):
    model, engine, create_engine, store = feedback_provider
    classified = visual_classification().model_dump()
    classified["classification"] = "wording_improvement"
    classified["changes"][0]["improvement_type"] = "wording_improvement"
    citation = feedback_draft.lesson.screens[1].citations[0]
    store.get_by_ids.return_value = [
        Document(page_content="Inspect the equipment label.", metadata=citation.model_dump())
    ]
    model.with_structured_output.return_value.invoke.side_effect = [
        FeedbackInterpretation.model_validate(classified),
        AdaptedContent(key_teaching_points=["Check the equipment label."]),
        MeaningReview(
            meaning_preserved=True,
            omitted_facts=[],
            altered_facts=[],
            added_claims=[],
            reason="The same inspection action is preserved.",
        ),
        GroundingReview(
            points=[
                PointReview(
                    point_id="0",
                    source_conditions=[],
                    missing_conditions=[],
                    evidence_sufficient=True,
                    supported=True,
                    reason="The inspection action is explicitly supported.",
                )
            ]
        ),
    ]
    path = draft_directory / f"{feedback_draft.draft_id}.json"
    before = path.read_bytes()

    async def scenario():
        async with user_simulation(root=lambda: home_ui.show_saved_trainings()) as user:
            await user.open("/")
            user.find(marker=f"open-draft-{feedback_draft.draft_id}").click()
            user.find(marker="give-feedback").click()
            next(iter(user.find(marker="feedback-screen").elements)).set_value(2)
            user.find(marker="feedback-text").type("Use simpler wording.")
            user.find(marker="feedback-submit").click()
            await user.should_see("Check the equipment label.")
            await user.should_see("Inspect the equipment label.")
            await user.should_see("Proposal ready for review.", retries=10)

    asyncio.run(scenario())
    assert model.with_structured_output.return_value.invoke.call_count == 4
    create_engine.assert_called_once()
    store.get_by_ids.assert_called_once()
    engine.close.assert_awaited_once()
    assert path.read_bytes() == before


@pytest.mark.parametrize("problem", ["unclear", "content", "invalid_visual", "provider"])
def test_feedback_ui_displays_failures_without_changing_draft(
    feedback_draft, feedback_provider, draft_directory, problem
):
    model, _, create_engine, _ = feedback_provider
    message = ""
    if problem == "unclear":
        responses = [
            FeedbackInterpretation(
                classification="unclear_or_unsupported",
                changes=[],
                clarification_question="What visual aspect should change?",
            )
        ]
        message = "What visual aspect should change?"
    elif problem == "content":
        data = visual_classification().model_dump()
        data["classification"] = "training_content_improvement"
        data["changes"][0]["improvement_type"] = "training_content_improvement"
        responses = [FeedbackInterpretation.model_validate(data)]
        message = "Request only wording or visual improvements for one screen at a time."
    elif problem == "invalid_visual":
        responses = [
            visual_classification(),
            PresentationPlan(
                screens=[
                    ScreenPresentation(
                        screen_number=1,
                        presentation_type="composition",
                        blocks=[VisualBlock(kind="statistic", point_indices=[1], values=["999%"])],
                    )
                ]
            ),
        ]
        message = "Proposed visual revision failed presentation validation"
    else:
        responses = [RuntimeError("Provider unavailable")]
        message = "Operation failed. Check the model/database connection and backend logs."
    model.with_structured_output.return_value.invoke.side_effect = responses
    path = draft_directory / f"{feedback_draft.draft_id}.json"
    before = path.read_bytes()

    async def scenario():
        async with user_simulation(root=lambda: home_ui.show_saved_trainings()) as user:
            await user.open("/")
            user.find(marker=f"open-draft-{feedback_draft.draft_id}").click()
            user.find(marker="next").click()
            user.find(marker="give-feedback").click()
            user.find(marker="feedback-text").type("Improve this screen.")
            user.find(marker="feedback-submit").click()
            await user.should_see(message, retries=10)
            await user.should_not_see("Original vs. Proposed Revision")
            assert next(iter(user.find(marker="feedback-submit").elements)).enabled

    asyncio.run(scenario())
    assert path.read_bytes() == before
    create_engine.assert_not_called()


def test_feedback_form_and_proposals_are_client_local(feedback_draft, feedback_provider):
    model, _, _, _ = feedback_provider
    model.with_structured_output.return_value.invoke.side_effect = [
        visual_classification(),
        PresentationPlan(
            screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
        ),
    ]

    async def scenario():
        async with user_simulation(root=lambda: home_ui.show_saved_trainings()) as first:
            await first.open("/")
            first.find(marker=f"open-draft-{feedback_draft.draft_id}").click()
            first.find(marker="next").click()
            first.find(marker="give-feedback").click()
            first.find(marker="feedback-text").type("Use a clearer visual.")
            second = User(first.http_client)
            await second.open("/")
            second.find(marker=f"open-draft-{feedback_draft.draft_id}").click()
            second.find(marker="give-feedback").click()
            assert next(iter(second.find(marker="feedback-screen").elements)).value == 1
            assert next(iter(second.find(marker="feedback-text").elements)).value == ""
            first.find(marker="feedback-submit").click()
            await first.should_see("Original vs. Proposed Revision")
            await second.should_not_see("Original vs. Proposed Revision")
            first.find(marker="feedback-discard").click()
            assert not second.client.storage["training_feedback_dialog"].is_deleted

    asyncio.run(scenario())


@pytest.mark.parametrize("issue", ["missing_evidence", "meaning", "grounding"])
def test_feedback_ui_rejects_unverified_wording(feedback_draft, feedback_provider, issue):
    model, engine, _, store = feedback_provider
    data = visual_classification().model_dump()
    data["classification"] = "wording_improvement"
    data["changes"][0]["improvement_type"] = "wording_improvement"
    meaning = MeaningReview(
        meaning_preserved=issue != "meaning",
        omitted_facts=[],
        altered_facts=[],
        added_claims=[],
        reason="Synthetic verification decision.",
    )
    model.with_structured_output.return_value.invoke.side_effect = [
        FeedbackInterpretation.model_validate(data),
        AdaptedContent(key_teaching_points=["Check the equipment label."]),
        meaning,
        GroundingReview(
            points=[
                PointReview(
                    point_id="0",
                    source_conditions=[],
                    missing_conditions=[],
                    evidence_sufficient=True,
                    supported=False,
                    reason="The evidence does not establish the proposed claim.",
                )
            ]
        ),
    ]
    citation = feedback_draft.lesson.screens[1].citations[0]
    store.get_by_ids.return_value = (
        []
        if issue == "missing_evidence"
        else [
            Document(
                page_content="Inspect the equipment label.",
                metadata=citation.model_dump(),
            )
        ]
    )

    async def scenario():
        async with user_simulation(root=lambda: home_ui.show_saved_trainings()) as user:
            await user.open("/")
            user.find(marker=f"open-draft-{feedback_draft.draft_id}").click()
            user.find(marker="next").click()
            user.find(marker="give-feedback").click()
            user.find(marker="feedback-text").type("Simplify the wording.")
            user.find(marker="feedback-submit").click()
            await user.should_see(
                "missing from the index"
                if issue == "missing_evidence"
                else "did not pass meaning and source-grounding verification"
            )
            await user.should_not_see("Original vs. Proposed Revision")
            assert next(iter(user.find(marker="feedback-submit").elements)).enabled

    asyncio.run(scenario())
    assert (
        model.with_structured_output.return_value.invoke.call_count
        == {
            "missing_evidence": 1,
            "meaning": 3,
            "grounding": 4,
        }[issue]
    )
    engine.close.assert_awaited_once()


def test_feedback_discards_late_results_and_prevents_concurrent_submissions(
    feedback_draft, feedback_provider
):
    model, _, _, _ = feedback_provider
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def invoke(messages):
        if model.with_structured_output.return_value.invoke.call_count == 1:
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("Test worker was not released")
            return visual_classification()
        finished.set()
        return PresentationPlan(
            screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
        )

    model.with_structured_output.return_value.invoke.side_effect = invoke

    async def scenario():
        async with user_simulation(root=lambda: home_ui.show_saved_trainings()) as user:
            await user.open("/")
            user.find(marker=f"open-draft-{feedback_draft.draft_id}").click()
            user.find(marker="next").click()
            user.find(marker="give-feedback").click()
            user.find(marker="feedback-text").type("Improve the visual.")
            user.find(marker="feedback-submit").click()
            try:
                assert await asyncio.to_thread(started.wait, 2)
                await user.should_see("Interpreting feedback and preparing a verified proposal…")
                user.find(marker="feedback-submit").click()
                assert model.with_structured_output.return_value.invoke.call_count == 1
                # Discard remains usable while the worker is waiting.
                dialog = user.client.storage["training_feedback_dialog"]
                user.find(marker="feedback-discard").click()
                assert dialog.is_deleted
                user.find(marker="give-feedback").click()
                new_dialog = user.client.storage["training_feedback_dialog"]
                assert new_dialog is not dialog
                release.set()
                assert await asyncio.to_thread(finished.wait, 2)
                await asyncio.sleep(0.05)
                await user.should_not_see("Original vs. Proposed Revision")
                await user.should_not_see("Proposal ready for review.")
                assert not new_dialog.is_deleted
            finally:
                release.set()

    asyncio.run(scenario())
    assert model.with_structured_output.return_value.invoke.call_count == 2


@pytest.mark.parametrize("kind", ["visual", "wording"])
@pytest.mark.parametrize("fail_first_save", [False, True])
def test_accept_revision_saves_and_reopens_without_more_model_calls(
    feedback_draft, feedback_provider, draft_directory, monkeypatch, kind, fail_first_save
):
    model, _, _, store = feedback_provider
    classified = visual_classification().model_dump()
    if kind == "wording":
        classified["classification"] = "wording_improvement"
        classified["changes"][0]["improvement_type"] = "wording_improvement"
        citation = feedback_draft.lesson.screens[1].citations[0]
        store.get_by_ids.return_value = [
            Document(
                page_content="Inspect the equipment label.",
                metadata=citation.model_dump(),
            )
        ]
        responses = [
            FeedbackInterpretation.model_validate(classified),
            AdaptedContent(key_teaching_points=["Check the equipment label."]),
            MeaningReview(
                meaning_preserved=True,
                omitted_facts=[],
                altered_facts=[],
                added_claims=[],
                reason="Meaning is preserved in the synthetic fixture.",
            ),
            GroundingReview(
                points=[
                    PointReview(
                        point_id="0",
                        source_conditions=[],
                        missing_conditions=[],
                        evidence_sufficient=True,
                        supported=True,
                        reason="Supported by the synthetic source.",
                    )
                ]
            ),
        ]
    else:
        responses = [
            FeedbackInterpretation.model_validate(classified),
            PresentationPlan(
                screens=[
                    ScreenPresentation(
                        screen_number=1,
                        presentation_type="composition",
                        blocks=[VisualBlock(kind="explanation", point_indices=[1])],
                    ),
                ]
            ),
        ]
    model.with_structured_output.return_value.invoke.side_effect = responses
    real_save = api.save_training_revision
    attempts = []

    def save(*args, **kwargs):
        attempts.append(kwargs["draft_id"])
        if fail_first_save and len(attempts) == 1:
            raise OSError("Simulated full disk")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(api, "save_training_revision", save)
    parent_path = draft_directory / f"{feedback_draft.draft_id}.json"
    parent_bytes = parent_path.read_bytes()

    async def scenario():
        async with user_simulation(root=lambda: home_ui.show_saved_trainings()) as user:
            await user.open("/")
            user.find(marker=f"open-draft-{feedback_draft.draft_id}").click()
            user.find(marker="next").click()
            user.find(marker="give-feedback").click()
            user.find(marker="feedback-text").type(
                "Improve this screen's presentation."
                if kind == "visual"
                else "Simplify this wording."
            )
            user.find(marker="feedback-submit").click()
            await user.should_see("Original vs. Proposed Revision", retries=10)
            provider_calls = model.with_structured_output.return_value.invoke.call_count
            assert provider_calls == (2 if kind == "visual" else 4)
            user.find(marker="accept-revision").click()
            if fail_first_save:
                await user.should_see("Storage is unavailable or invalid.")
                assert next(iter(user.find(marker="accept-revision").elements)).enabled
                assert len(list(draft_directory.glob("*.json"))) == 1
                user.find(marker="accept-revision").click()
            await user.should_see("Revision saved as version 2.")
            assert len(list(draft_directory.glob("*.json"))) == 2
            child_id = attempts[-1]
            child_path = draft_directory / f"{child_id}.json"
            child_bytes = child_path.read_bytes()
            # Simulate a second queued Accept event despite the disabled button.
            next(iter(user.find(marker="accept-revision").elements)).enable()
            user.find(marker="accept-revision").click()
            assert child_path.read_bytes() == child_bytes
            assert len(set(attempts)) == 1
            user.find(marker="open-saved-version").click()
            await user.should_see(f"Version 2 · Parent: {feedback_draft.draft_id}")
            await user.should_see("DRAFT")
            assert user.client.storage["saved_training_id"] == child_id
            if kind == "wording":
                user.find(marker="next").click()
                await user.should_see("Check the equipment label.")
            other = User(user.http_client)
            await other.open("/")
            await other.should_see(f"Parent draft: {feedback_draft.draft_id}")
            other.find(marker=f"open-parent-{child_id}").click()
            await other.should_see("Version 1 · Parent: Original draft")
            assert other.client.storage["saved_training_id"] == str(feedback_draft.draft_id)
            assert model.with_structured_output.return_value.invoke.call_count == provider_calls

    asyncio.run(scenario())
    assert parent_path.read_bytes() == parent_bytes
    child = training_drafts.load_training_draft(attempts[-1], directory=draft_directory)
    assert child.parent_draft_id == feedback_draft.draft_id
    assert child.version_number == 2
    assert child.revised_screen_number == 2
    assert child.training_request == feedback_draft.training_request
    assert child.lesson.screens[1].citations == feedback_draft.lesson.screens[1].citations
    assert child.lesson.evidence_gaps == feedback_draft.lesson.evidence_gaps
    assert child.lesson.status == feedback_draft.lesson.status
    assert child.lesson.screens[0] == feedback_draft.lesson.screens[0]


def test_two_clients_accept_independent_versions_of_same_parent(
    feedback_draft, feedback_provider, draft_directory
):
    model, _, _, _ = feedback_provider
    proposal = PresentationPlan(
        screens=[
            ScreenPresentation(
                screen_number=1,
                presentation_type="composition",
                blocks=[VisualBlock(kind="explanation", point_indices=[1])],
            )
        ]
    )
    model.with_structured_output.return_value.invoke.side_effect = [
        visual_classification(),
        proposal,
        visual_classification(),
        proposal,
    ]

    async def scenario():
        async with user_simulation(root=lambda: home_ui.show_saved_trainings()) as first:
            await first.open("/")
            second = User(first.http_client)
            await second.open("/")
            for user in (first, second):
                user.find(marker=f"open-draft-{feedback_draft.draft_id}").click()
                user.find(marker="next").click()
                user.find(marker="give-feedback").click()
                user.find(marker="feedback-text").type("Improve the visual.")
                user.find(marker="feedback-submit").click()
                await user.should_see("Original vs. Proposed Revision", retries=10)
            first.find(marker="accept-revision").click()
            await first.should_see("Revision saved as version 2.")
            await second.should_not_see("Revision saved as version 2.")
            second.find(marker="accept-revision").click()
            await second.should_see("Revision saved as version 2.")
            first.find(marker="open-saved-version").click()
            second.find(marker="open-saved-version").click()
            assert (
                first.client.storage["saved_training_id"]
                != second.client.storage["saved_training_id"]
            )
            assert str(feedback_draft.draft_id) not in {
                first.client.storage["saved_training_id"],
                second.client.storage["saved_training_id"],
            }

    asyncio.run(scenario())
    drafts, errors = training_drafts.list_training_drafts(directory=draft_directory)
    assert len(drafts) == 3
    assert errors == []
    assert (
        sum(d.parent_draft_id == feedback_draft.draft_id and d.version_number == 2 for d in drafts)
        == 2
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_generation_responses_api_is_opt_in(generation_setup, monkeypatch, enabled):
    knowledge_base_id, *_ = generation_setup
    monkeypatch.setenv("TRAINLY_USE_RESPONSES_API", str(enabled).lower())
    home_ui.generate_training_plan(
        knowledge_base_id, "Technical preparation", "New technicians", 10
    )
    options = {"use_responses_api": True} if enabled else {}
    backend.ChatOpenAI.assert_called_once_with(
        model="technical-model", reasoning_effort="low", **options
    )


def test_saved_trainings_handles_backend_outage(monkeypatch):
    from trainly import api_client

    def unavailable(*args, **kwargs):
        import httpx

        raise httpx.ConnectError("Backend is stopped")

    monkeypatch.setattr(api_client, "_send", unavailable)

    async def scenario():
        async with user_simulation(root=home_ui.show_saved_trainings) as user:
            await user.open("/")
            await user.should_see("Saved trainings could not be loaded. Check the API")

    asyncio.run(scenario())
