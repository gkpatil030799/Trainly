"""Dashboard presentation for existing capabilities; unavailable services stay explicit."""

import asyncio
import logging
import os
from collections.abc import Callable
from json import JSONDecodeError

from langchain_openai import ChatOpenAI
from nicegui import run, ui

from trainly.knowledge_bases import create_knowledge_base, list_knowledge_bases
from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan
from trainly.retrieval import create_engine, create_vector_store
from trainly.training_design import TrainingPlan
from trainly.training_workflow import TrainingContext, build_training_workflow
from trainly.upload_ui import show_upload_button

logger = logging.getLogger(__name__)

NAVIGATION = {
    "home": ("Home", "home", "/"),
    "knowledge-bases": ("Knowledge Bases", "layers", "/knowledge-bases"),
    "training-modules": ("Training Modules", "play_circle_outline", "/training-modules"),
    "jobs": ("Jobs", "work_outline", "/jobs"),
    "approvals": ("Approvals", "task_alt", "/approvals"),
    "updates": ("Updates", "sync", "/updates"),
    "settings": ("Settings", "settings", "/settings"),
    "help": ("Help", "help_outline", "/help"),
}

HOME_STYLES = """
body {background:#F6F8FC;color:#14213D;font-family:Arial,sans-serif;}
.nicegui-content {padding:0;gap:0;}
.dashboard-drawer {background:#14213D;color:white;}
.dashboard-sidebar {height:100%;padding:32px 18px;gap:32px;}
.dashboard-link {display:flex;align-items:center;gap:15px;width:100%;padding:14px 16px;
  color:#E8EFFB;text-decoration:none;border-radius:12px;font-size:15px;}
.dashboard-link.active {background:#2463EB;color:white;font-weight:600;}
.dashboard-main {width:100%;max-width:1580px;margin:0 auto;padding:34px;gap:26px;}
.dashboard-title {font-size:34px;line-height:1.2;font-weight:700;}
.dashboard-subtitle {color:#62718C;font-size:16px;line-height:1.6;}
.dashboard-card {border:1px solid #E2E8F3;border-radius:20px;box-shadow:0 5px 22px #14213D05;}
.summary-grid {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px;width:100%;}
.summary-link {color:inherit;text-decoration:none;min-width:0;}
.summary-card {width:100%;padding:24px;min-height:140px;}
.summary-icon {background:#EBF3FF;border-radius:50%;padding:16px;}
.hero-card {width:100%;padding:30px;background:linear-gradient(110deg,#FFF,#EDF4FF);}
.hero-title {font-size:29px;font-weight:700;line-height:1.25;}
.hero-copy {flex:1;min-width:0;gap:18px;}
.hero-controls {display:grid;grid-template-columns:minmax(200px,1.25fr) 1fr 1.1fr;
  gap:12px;width:100%;align-items:start;}
.hero-controls .q-btn {border-radius:11px;text-transform:none;min-height:52px;}
.hero-art {width:190px;min-height:180px;justify-content:center;align-items:center;gap:12px;}
.hero-art .q-icon {background:white;border:1px solid #DEE9FC;border-radius:18px;padding:18px;
  box-shadow:0 9px 22px #2463EB0C;}
.run-card {width:100%;padding:26px 30px;gap:22px;min-height:220px;}
.empty-run {width:100%;padding:26px;border:1px dashed #D9E3F0;border-radius:14px;}
.service-card {width:100%;padding:30px;gap:16px;}
@media(max-width:1250px) {.hero-art {display:none;}}
@media(max-width:1000px) {.dashboard-main {padding:22px;}.summary-grid {gap:12px;}
  .summary-card {padding:18px;}.hero-controls {grid-template-columns:1fr;}}
@media(max-width:700px) {.summary-grid {grid-template-columns:1fr;}}
"""


def show_navigation(active: str) -> None:
    with (
        ui.left_drawer(value=True, fixed=True)
        .props("width=264 breakpoint=1000")
        .classes("dashboard-drawer")
    ):
        with ui.column().classes("dashboard-sidebar w-full no-wrap"):
            with ui.row().classes("items-center gap-3 px-3 mb-2"):
                ui.icon("layers", color="primary", size="34px")
                ui.label("Trainly").classes("text-3xl font-bold")
            for keys in [list(NAVIGATION)[:6], list(NAVIGATION)[6:]]:
                with ui.column().classes(
                    "w-full gap-2" + (" mt-auto" if "settings" in keys else "")
                ):
                    for key in keys:
                        label, icon, route = NAVIGATION[key]
                        with ui.link(target=route).classes(
                            "dashboard-link" + (" active" if active == key else "")
                        ):
                            ui.icon(icon, size="24px")
                            ui.label(label)


def show_dashboard_header(title: str, subtitle: str) -> None:
    with ui.row().classes("w-full items-center justify-between gap-5"):
        with ui.column().classes("gap-1"):
            ui.label(title).classes("dashboard-title").props("role=heading aria-level=1")
            ui.label(subtitle).classes("dashboard-subtitle")
        with ui.row().classes("items-center gap-3"):
            search = (
                ui.input(placeholder="Search Trainly...")
                .props("outlined rounded dense")
                .classes("w-64")
            )
            with search.add_slot("prepend"):
                ui.icon("search")
            search.disable()
            search.tooltip("Search is not available yet.")
            ui.button(icon="notifications_none", color=None).props("flat round").disable().tooltip(
                "Notifications are not available yet."
            )
            ui.avatar(icon="person_outline", color="blue-1", text_color="primary").tooltip(
                "Account services are not connected."
            )


def dashboard_frame(active: str, title: str, subtitle: str) -> ui.column:
    ui.colors(primary="#2463EB")
    ui.add_head_html(f"<style>{HOME_STYLES}</style>")
    show_navigation(active)
    content = ui.column().classes("dashboard-main")
    with content:
        show_dashboard_header(title, subtitle)
    return content


def show_summary_cards() -> None:
    cards = [
        ("Knowledge Bases", "layers", "/knowledge-bases"),
        ("Training Modules", "play_arrow", "/training-modules"),
        ("Pending Approvals", "task_alt", "/approvals"),
    ]
    with ui.element("section").classes("summary-grid"):
        for title, icon, target in cards:
            with ui.link(target=target).classes("summary-link"):
                with ui.card().classes("dashboard-card summary-card"):
                    with ui.row().classes("items-center no-wrap gap-4"):
                        ui.icon(icon, color="primary", size="28px").classes("summary-icon")
                        with ui.column().classes("gap-0"):
                            ui.label(title).classes("font-semibold text-base")
                            ui.label("—").classes("text-3xl font-bold").mark("unavailable-count")
                            ui.label("Count unavailable").classes("text-xs text-slate-500")


def refresh_knowledge_base_selector(selector: ui.select) -> bool:
    try:
        options = {record["knowledge_base_id"]: record["name"] for record in list_knowledge_bases()}
    except (OSError, ValueError, KeyError, TypeError):
        selector.disable()
        selector.error = "Knowledge bases could not be loaded."
        return False
    selector.error = None
    selector.props(remove="hint persistent-hint")
    selector.set_options(options)
    selector.set_enabled(bool(options))
    if not options:
        selector.props('hint="No knowledge bases exist yet." persistent-hint')
    return True


def create_knowledge_base_dialog(selector: ui.select) -> ui.dialog:
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-md gap-4 p-6"):
        ui.label("Create Knowledge Base").classes("text-xl font-bold")
        name = ui.input("Knowledge Base Name (required)").classes("w-full").mark("kb-name")
        description = ui.textarea("Description (optional)").classes("w-full").mark("kb-description")
        message = ui.label("").classes("text-red-700 text-sm").mark("kb-create-error")

        def submit() -> None:
            try:
                record = create_knowledge_base(name.value, description.value or None)
            except (OSError, JSONDecodeError, KeyError, TypeError):
                message.set_text("Knowledge base could not be saved. Please check the catalog.")
                return
            except ValueError as error:
                message.set_text(str(error))
                return
            if not refresh_knowledge_base_selector(selector):
                message.set_text(
                    "Knowledge base was saved, but the list could not reload. Reload the page."
                )
                create_button.disable()
                return
            selector.set_value(record["knowledge_base_id"])
            name.set_value("")
            description.set_value("")
            message.set_text("")
            dialog.close()

        with ui.row().classes("w-full justify-end"):
            ui.button("Cancel", on_click=dialog.close).props("flat no-caps").mark("kb-cancel")
            create_button = ui.button("Create", on_click=submit).props("no-caps").mark("kb-create")
    return dialog


def show_knowledge_base_selector(state: dict[str, str | None]) -> None:
    with ui.column().classes("w-full gap-1"):
        selector = (
            ui.select({}, label="Select a knowledge base")
            .props("outlined dense")
            .classes("w-full")
            .bind_value(state, "selected_knowledge_base_id")
            .mark("knowledge-base-selector")
        )
        refresh_knowledge_base_selector(selector)
        selector.on_value_change(
            lambda event: state.update(
                selected_knowledge_base_name=selector.options[event.value]
                if event.value is not None
                else None
            )
        )
        dialog = create_knowledge_base_dialog(selector)
        ui.button("Create Knowledge Base", icon="add", on_click=dialog.open).props(
            "flat dense no-caps size=sm"
        ).style("min-height:28px").mark("kb-open-create")


def generate_training_plan(
    knowledge_base_id: str, topic: str, target_audience: str, duration_minutes: int
) -> tuple[TrainingPlan, Lesson, PresentationPlan | None]:
    schema_name = os.getenv("TRAINLY_VECTOR_SCHEMA")
    if not schema_name:
        raise ValueError("Set TRAINLY_VECTOR_SCHEMA before generating training")
    engine = create_engine()
    try:
        store = create_vector_store(engine, schema_name)
        model = ChatOpenAI(
            model=os.getenv("TRAINLY_TRAINING_MODEL", "gpt-5.2"),
            reasoning_effort=os.getenv("TRAINLY_TRAINING_REASONING_EFFORT", "medium"),
        )
        result = build_training_workflow().invoke(
            {
                "knowledge_base_id": knowledge_base_id,
                "topic": topic,
                "target_audience": target_audience,
                "duration_minutes": duration_minutes,
            },
            context=TrainingContext(store=store, model=model, schema_name=schema_name),
        )
        plan = result.get("training_plan")
        if not isinstance(plan, TrainingPlan):
            raise ValueError("The workflow did not return a validated TrainingPlan")
        lesson = result.get("adapted_lesson")
        if not isinstance(lesson, Lesson):
            raise ValueError("The workflow did not return a validated adapted Lesson")
        presentation = result.get("presentation_plan")
        return plan, lesson, presentation if isinstance(presentation, PresentationPlan) else None
    finally:
        asyncio.run(engine.close())


def preview_training(knowledge_base_id: str) -> None:
    storage = ui.context.client.storage
    lesson = storage.get("adapted_lesson")
    if (
        storage.get("training_running")
        or storage.get("training_plan_knowledge_base_id") != knowledge_base_id
        or not isinstance(lesson, Lesson)
    ):
        ui.notify("No completed lesson is available for this knowledge base.", type="warning")
        return
    # The renderer imports this homepage module to register its existing routes.
    from trainly.learner_ui import show_lesson_preview

    previous = storage.pop("training_preview", None)
    if isinstance(previous, ui.dialog):
        previous.delete()
    storage["training_preview"] = show_lesson_preview(lesson, storage.get("presentation_plan"))


def show_training_fields() -> tuple[ui.input, ui.input, ui.number]:
    topic = (
        ui.input(
            "Training Topic (required)",
            validation={"Enter a training topic": lambda value: bool(value and value.strip())},
        )
        .classes("w-full")
        .mark("training-topic")
    )
    audience = (
        ui.input(
            "Target Audience (required)",
            validation={"Enter a target audience": lambda value: bool(value and value.strip())},
        )
        .classes("w-full")
        .mark("training-audience")
    )
    duration = (
        ui.number(
            "Duration in minutes (required)",
            value=None,
            min=1,
            step=1,
            validation={
                "Enter a positive whole number of minutes": lambda value: (
                    value is not None
                    and not isinstance(value, bool)
                    and value > 0
                    and float(value).is_integer()
                )
            },
        )
        .classes("w-full")
        .mark("training-duration")
    )
    return topic, audience, duration


def show_training_dialog(knowledge_base_id: str) -> None:
    storage = ui.context.client.storage
    with ui.dialog().props("persistent").mark("training-dialog") as dialog:
        with ui.card().classes("w-full max-w-lg gap-4 p-6"):
            ui.label("Generate Training").classes("text-xl font-bold")
            topic, audience, duration = show_training_fields()
            status = ui.label("The result will be a draft for human review.").mark(
                "training-status"
            )

            async def submit() -> None:
                if storage.get("training_running"):
                    return
                if not all([topic.validate(), audience.validate(), duration.validate()]):
                    status.set_text("Failed: complete the required fields with valid values.")
                    return
                storage["training_running"] = True
                storage.pop("training_plan", None)
                storage.pop("training_plan_knowledge_base_id", None)
                storage.pop("adapted_lesson", None)
                storage.pop("presentation_plan", None)
                previous = storage.pop("training_preview", None)
                if isinstance(previous, ui.dialog):
                    previous.delete()
                preview.set_visibility(False)
                controls: list[ui.input | ui.number | ui.button] = [
                    topic,
                    audience,
                    duration,
                    generate,
                    cancel,
                ]
                for control in controls:
                    control.disable()
                status.set_text("Running")
                try:
                    result = await run.io_bound(
                        generate_training_plan,
                        knowledge_base_id,
                        topic.value,
                        audience.value,
                        int(duration.value),
                    )
                    if result is None:
                        raise RuntimeError("Training generation was interrupted")
                    plan, lesson, presentation = result
                    storage["training_plan"] = plan
                    storage["adapted_lesson"] = lesson
                    storage["presentation_plan"] = presentation
                    storage["training_plan_knowledge_base_id"] = knowledge_base_id
                    status.set_text("Completed: draft training plan available for review.")
                    preview.set_visibility(True)
                except Exception as error:
                    logger.exception(
                        "Training generation failed for knowledge base %s", knowledge_base_id
                    )
                    detail = (
                        str(error)
                        if isinstance(error, ValueError)
                        else f"{type(error).__name__}. Check service configuration and server logs."
                    )
                    status.set_text(f"Failed: {detail}")
                finally:
                    storage["training_running"] = False
                    for control in controls:
                        control.enable()

            with ui.row().classes("w-full justify-end"):
                preview = (
                    ui.button(
                        "Preview Training",
                        icon="visibility",
                        on_click=lambda: preview_training(knowledge_base_id),
                    )
                    .props("outline no-caps")
                    .mark("preview-training")
                )
                preview.set_visibility(
                    isinstance(storage.get("adapted_lesson"), Lesson)
                    and storage.get("training_plan_knowledge_base_id") == knowledge_base_id
                    and not storage.get("training_running")
                )
                cancel = (
                    ui.button("Close", on_click=dialog.close)
                    .props("flat no-caps")
                    .mark("training-close")
                )
                generate = (
                    ui.button("Generate", on_click=submit).props("no-caps").mark("training-submit")
                )
    dialog.open()


def show_generate_training_button(state: dict[str, str | None]) -> None:
    storage = ui.context.client.storage

    def open_dialog() -> None:
        knowledge_base_id = state["selected_knowledge_base_id"]
        if knowledge_base_id and not storage.get("training_running"):
            show_training_dialog(knowledge_base_id)

    ui.button("Generate Training", icon="play_arrow", on_click=open_dialog).props(
        "no-caps"
    ).bind_enabled_from(
        state,
        "selected_knowledge_base_id",
        backward=lambda selected: bool(selected) and not storage.get("training_running"),
    ).mark("generate-training")


def show_training_action(
    state: dict[str, str | None], on_progress: Callable[[dict[str, str | None]], None]
) -> None:
    with ui.card().classes("dashboard-card hero-card"):
        with ui.row().classes("w-full no-wrap items-center gap-6"):
            with ui.column().classes("hero-copy"):
                ui.label("Create training from your knowledge").classes("hero-title")
                ui.label(
                    "Select a knowledge base, add documents, and generate training modules "
                    "with agentic AI."
                ).classes("dashboard-subtitle")
                with ui.element("div").classes("hero-controls"):
                    show_knowledge_base_selector(state)
                    show_upload_button(state, on_progress)
                    show_generate_training_button(state)
                with ui.row().classes("items-center no-wrap gap-2"):
                    ui.icon("info_outline", color="primary", size="18px")
                    ui.label("Generated training is a draft for human review.").classes(
                        "text-sm text-slate-500"
                    )
            with ui.row().classes("hero-art no-wrap").props("aria-hidden=true"):
                ui.icon("description", size="48px", color="blue-4")
                ui.icon("play_circle_outline", size="48px", color="primary")


def show_ingestion_stages(run: dict[str, str | None]) -> None:
    status = run["status"]
    registered = bool(run.get("source_id"))
    stages = [
        ("Uploaded", registered, False, status == "Failed" and not registered),
        (
            "Processing",
            status == "Indexed",
            status == "Processing",
            status == "Failed" and registered,
        ),
        ("Indexed", status == "Indexed", False, False),
    ]
    with ui.row().classes("w-full items-center justify-between gap-3"):
        for index, (label, completed, active, failed) in enumerate(stages):
            if index:
                ui.icon("chevron_right", color="grey-5")
            with ui.column().classes("items-center gap-1"):
                if failed:
                    icon, color, detail = "error_outline", "red-7", "Failed"
                elif completed:
                    icon, color, detail = "check_circle", "primary", "Completed"
                elif active:
                    icon, color, detail = "radio_button_checked", "primary", "Active"
                else:
                    icon, color, detail = "radio_button_unchecked", "grey-5", "Pending"
                ui.icon(icon, color=color, size="28px")
                ui.label(label).classes("font-semibold")
                ui.label(detail).classes("text-xs text-slate-500").mark(
                    f"ingestion-stage-{label.lower()}"
                )


def show_current_run(run: dict[str, str | None]) -> None:
    with ui.card().classes("dashboard-card run-card"):
        with ui.row().classes("w-full justify-between items-center"):
            ui.label("Current Run").classes("text-2xl font-bold")
            ui.link("View Details →", "/jobs").classes("text-primary font-semibold")
        ui.separator()
        if not run:
            ui.label("No ingestion started on this page.").classes("text-slate-500")
            return
        with ui.row().classes("w-full items-center justify-between gap-3"):
            with ui.column().classes("gap-1"):
                ui.label(run["filename"] or "PDF document").classes("text-lg font-semibold")
                ui.label(f"Knowledge Base: {run['knowledge_base_name'] or 'Not selected'}").classes(
                    "text-sm text-slate-500"
                )
            ui.badge(
                run["status"] or "Registering PDF",
                color="red-7" if run["status"] == "Failed" else "primary",
            ).mark("current-run-status")
        ui.label(run["operation"] or "").classes("text-sm").mark("current-run-operation")
        show_ingestion_stages(run)
        error = run.get("error")
        if error:
            ui.label(error).classes("text-sm text-red-700").mark("current-run-error")


def show_homepage() -> None:
    state: dict[str, str | None] = {"selected_knowledge_base_id": None}
    current_run: dict[str, str | None] = {}

    @ui.refreshable
    def render_current_run() -> None:
        show_current_run(current_run)

    def update_current_run(progress: dict[str, str | None]) -> None:
        current_run.clear()
        current_run.update(progress)
        render_current_run.refresh()

    with dashboard_frame("home", "Home", "Your knowledge, transformed into engaging training."):
        show_summary_cards()
        show_training_action(state, update_current_run)
        render_current_run()


def show_service_page(section: str) -> None:
    title, icon, _ = NAVIGATION[section]
    with dashboard_frame(section, title, "Trainly workspace"):
        with ui.card().classes("dashboard-card service-card"):
            ui.icon(icon, color="primary", size="36px")
            ui.label(f"{title} is not available in this interface yet.").classes(
                "text-xl font-semibold"
            )
            ui.label(
                "Existing ingestion and training pipelines remain available "
                "through their current Python workflows."
            ).classes("dashboard-subtitle")
            ui.link("Back to Home", "/").classes("text-primary")


def show_training_modules(lesson: Lesson | None, load_failed: bool = False) -> None:
    with dashboard_frame(
        "training-modules", "Training Modules", "Review your existing training content."
    ):
        with ui.card().classes("dashboard-card service-card"):
            if lesson is None:
                ui.label(
                    "The configured lesson could not be loaded."
                    if load_failed
                    else "No lesson is configured."
                ).classes("text-lg font-semibold")
                ui.label("Set TRAINLY_LESSON_PATH to an existing Lesson JSON file.").classes(
                    "dashboard-subtitle"
                )
            else:
                ui.badge("DRAFT", color="amber-2", text_color="brown-9")
                ui.label(lesson.title).classes("text-xl font-semibold")
                ui.label(
                    f"{len(lesson.screens)} learning screens · {lesson.target_audience}"
                ).classes("dashboard-subtitle")
                ui.link("Open lesson →", "/learn").classes("text-primary font-semibold")
