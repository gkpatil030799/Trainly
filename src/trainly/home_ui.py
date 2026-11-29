"""Dashboard presentation for existing capabilities; unavailable services stay explicit."""

import asyncio
import logging
import os
from collections.abc import Callable
from json import JSONDecodeError
from typing import Any, cast
from uuid import uuid4

from langchain_openai import ChatOpenAI
from nicegui import run, ui

from trainly.knowledge_base_documents import list_documents_for_knowledge_base
from trainly.knowledge_bases import create_knowledge_base, list_knowledge_bases
from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan
from trainly.retrieval import create_engine, create_vector_store
from trainly.training_design import TrainingPlan
from trainly.training_workflow import TrainingContext, build_training_workflow
from trainly.upload_ui import show_upload_button

logger = logging.getLogger(__name__)

TRAINING_STAGES = {
    "training_design": (
        "Training Design",
        "Generating source-grounded learning objectives and lesson structure.",
    ),
    "content_adaptation": (
        "Adaptation & Verification",
        "Making content learner-friendly and checking accuracy.",
    ),
    "learning_experience": (
        "Learning Experience",
        "Creating lesson screens and selecting presentation formats.",
    ),
}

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
.hero-controls {display:flex;flex-wrap:wrap;
  gap:12px;width:100%;align-items:start;}
.hero-controls .q-btn {border-radius:11px;text-transform:none;min-height:52px;}
.run-card {width:100%;padding:26px 30px;gap:22px;min-height:220px;}
.empty-run {width:100%;padding:26px;border:1px dashed #D9E3F0;border-radius:14px;}
.service-card {width:100%;padding:30px;gap:16px;}
.dashboard-menu {display:none;}
@media(max-width:1000px) {.dashboard-main {padding:22px;}.summary-grid {gap:12px;}
  .summary-card {padding:18px;}.hero-controls .q-btn {width:100%;}
  .dashboard-menu {display:inline-flex;}}
@media(max-width:700px) {.summary-grid {grid-template-columns:1fr;}}
"""


def show_navigation(active: str) -> ui.left_drawer:
    with (
        ui.left_drawer(fixed=True).props("width=264 breakpoint=1000").classes("dashboard-drawer")
    ) as drawer:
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
    return drawer


def show_dashboard_header(title: str, subtitle: str, drawer: ui.left_drawer) -> None:
    with ui.row().classes("w-full items-center justify-between gap-5"):
        with ui.column().classes("gap-1"):
            with ui.row().classes("items-center gap-3"):
                ui.button(icon="menu", on_click=drawer.toggle).props(
                    'flat round aria-label="Open navigation"'
                ).classes("dashboard-menu").mark("dashboard-menu")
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
    drawer = show_navigation(active)
    content = ui.column().classes("dashboard-main")
    with content:
        show_dashboard_header(title, subtitle, drawer)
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


def knowledge_base_status(knowledge_base_id: str | None) -> str:
    if not knowledge_base_id:
        return "Select a knowledge base to get started."
    try:
        documents = list_documents_for_knowledge_base(knowledge_base_id)
    except (OSError, ValueError, KeyError, TypeError):
        return "Source availability could not be checked. Readiness is checked during generation."
    if not documents:
        return "No associated documents yet. Add a PDF to get started."
    return f"{len(documents)} document(s) associated. Index readiness is checked during generation."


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

        def selected() -> None:
            knowledge_base_id = selector.value
            state["selected_knowledge_base_name"] = (
                selector.options[knowledge_base_id] if knowledge_base_id is not None else None
            )
            state["source_status"] = knowledge_base_status(knowledge_base_id)

        selector.on_value_change(selected)
        dialog = create_knowledge_base_dialog(selector)
        ui.button("Create Knowledge Base", icon="add", on_click=dialog.open).props(
            "flat dense no-caps size=sm"
        ).style("min-height:28px").mark("kb-open-create")


def generate_training_plan(
    knowledge_base_id: str,
    topic: str,
    target_audience: str,
    duration_minutes: int,
    on_progress: Callable[[dict[str, str | None]], None] | None = None,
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
        result: dict[str, object] = {}
        for streamed in build_training_workflow().stream(
            {
                "knowledge_base_id": knowledge_base_id,
                "topic": topic,
                "target_audience": target_audience,
                "duration_minutes": duration_minutes,
            },
            context=TrainingContext(store=store, model=model, schema_name=schema_name),
            stream_mode=["custom", "updates"],
        ):
            # Multiple stream modes yield (mode, payload) pairs in LangGraph's v1 API.
            mode, event = cast(tuple[str, dict[str, Any]], streamed)
            if mode == "custom" and on_progress is not None:
                on_progress(event)
            elif mode == "updates":
                for values in event.values():
                    result.update(values)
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
    if isinstance(previous, ui.dialog) and not previous.is_deleted:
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


def show_training_stages(progress: dict[str, str | None]) -> None:
    for stage, (title, description) in TRAINING_STAGES.items():
        status = progress.get(stage, "Pending")
        icon = {
            "Running": "radio_button_checked",
            "Completed": "check_circle",
            "Failed": "error_outline",
        }.get(status or "", "radio_button_unchecked")
        with ui.row().classes("w-full no-wrap items-start gap-3"):
            color = (
                "red-7" if status == "Failed" else "grey-5" if status == "Pending" else "primary"
            )
            ui.icon(icon, color=color, size="24px")
            with ui.column().classes("gap-1 min-w-0"):
                ui.label(title).classes("font-semibold")
                ui.label(description).classes("text-sm text-slate-500")
            ui.label(status or "Pending").classes("text-sm ml-auto").mark(f"training-stage-{stage}")


def show_training_dialog(
    knowledge_base_id: str,
    knowledge_base_name: str | None = None,
    on_progress: Callable[[dict[str, str | None]], None] | None = None,
) -> None:
    client = ui.context.client
    storage = client.storage
    previous = storage.get("training_dialog")
    if storage.get("training_running"):
        if isinstance(previous, ui.dialog) and not previous.is_deleted:
            previous.open()
        return
    if isinstance(previous, ui.dialog) and not previous.is_deleted:
        previous.delete()
    storage["training_dialog_run_id"] = None
    progress: dict[str, str | None] = {}
    with ui.dialog().props("persistent").mark("training-dialog") as dialog:
        with ui.card().classes("w-full max-w-xl gap-4 p-6"):
            ui.label("Generate Training").classes("text-xl font-bold")
            ui.label(f"Knowledge Base: {knowledge_base_name or knowledge_base_id}").classes(
                "text-sm text-slate-500"
            )
            with ui.column().classes("w-full gap-3") as form:
                topic, audience, duration = show_training_fields()
            status = ui.label("The result will be a draft for human review.").mark(
                "training-status"
            )
            summary = ui.label("").classes("text-lg font-semibold").mark("training-summary")

            @ui.refreshable
            def render_progress() -> None:
                if progress:
                    show_training_stages(progress)

            render_progress()

            def publish(event: str = "update") -> None:
                if on_progress is not None:
                    on_progress({**progress, "event": event})

            def update_progress(event: dict[str, str | None], run_id: str) -> None:
                if storage.get("training_run_id") != run_id or progress.get("status") != "Running":
                    return
                stage = event.get("stage")
                if stage not in TRAINING_STAGES:
                    return
                progress[stage] = event["status"]
                progress["operation"] = TRAINING_STAGES[stage][1]
                with client:
                    status.set_text(f"Running: {TRAINING_STAGES[stage][0]}")
                    render_progress.refresh()
                    publish()

            async def submit() -> None:
                if storage.get("training_running"):
                    return
                if progress.get("status") == "Completed" and not form.visible:
                    form.set_visibility(True)
                    generate.set_text("Generate")
                    status.set_text("Review the details before generating another draft.")
                    return
                if not all([topic.validate(), audience.validate(), duration.validate()]):
                    status.set_text("Failed: complete the required fields with valid values.")
                    return
                run_id = str(uuid4())
                storage.update(
                    training_running=True, training_run_id=run_id, training_dialog_run_id=run_id
                )
                try:
                    for key in (
                        "training_plan",
                        "training_plan_knowledge_base_id",
                        "adapted_lesson",
                        "presentation_plan",
                    ):
                        storage.pop(key, None)
                    previous_preview = storage.pop("training_preview", None)
                    if isinstance(previous_preview, ui.dialog) and not previous_preview.is_deleted:
                        previous_preview.delete()
                    progress.clear()
                    progress.update(
                        kind="training",
                        run_id=run_id,
                        topic=topic.value,
                        knowledge_base_id=knowledge_base_id,
                        knowledge_base_name=knowledge_base_name or knowledge_base_id,
                        status="Running",
                        operation="Starting training workflow",
                        error=None,
                        **dict.fromkeys(TRAINING_STAGES, "Pending"),
                    )
                    storage["training_run"] = progress
                    preview.set_visibility(False)
                    form.set_visibility(False)
                    generate.disable()
                    summary.set_text("")
                    status.set_text("Running")
                    render_progress.refresh()
                    publish("start")
                    loop = asyncio.get_running_loop()

                    def queue_progress(event: dict[str, str | None]) -> None:
                        loop.call_soon_threadsafe(update_progress, event.copy(), run_id)

                    result = await run.io_bound(
                        generate_training_plan,
                        knowledge_base_id,
                        topic.value,
                        audience.value,
                        int(duration.value),
                        queue_progress,
                    )
                    if result is None:
                        raise RuntimeError("Training generation was interrupted")
                    if storage.get("training_run_id") != run_id:
                        return
                    plan, lesson, presentation = result
                    storage.update(
                        training_plan=plan,
                        adapted_lesson=lesson,
                        presentation_plan=presentation,
                        training_plan_knowledge_base_id=knowledge_base_id,
                    )
                    progress.update(
                        status="Completed",
                        title=lesson.title,
                        screen_count=str(len(lesson.screens)),
                        operation="Your training draft is ready! Human review required.",
                    )
                    status.set_text("Your training draft is ready!")
                    summary.set_text(f"{lesson.title} · {len(lesson.screens)} screens")
                    preview.set_visibility(True)
                    generate.set_text("Edit details")
                except Exception as error:
                    logger.exception(
                        "Training generation failed for knowledge base %s", knowledge_base_id
                    )
                    failed = next(
                        (stage for stage in TRAINING_STAGES if progress.get(stage) == "Running"),
                        None,
                    )
                    if failed:
                        progress[failed] = "Failed"
                    detail = (
                        str(error).partition("\n")[0][:240] or "Invalid training input."
                        if isinstance(error, ValueError)
                        else "Training could not complete. Check configuration or try again."
                    )
                    message = (
                        f"Failed during {TRAINING_STAGES[failed][0]}: {detail}"
                        if failed
                        else f"Failed: {detail}"
                    )
                    progress.update(
                        status="Failed", error=message, operation="Training generation failed"
                    )
                    status.set_text(message)
                    form.set_visibility(True)
                    generate.set_text("Retry")
                finally:
                    if storage.get("training_run_id") == run_id:
                        storage["training_running"] = False
                        generate.enable()
                        render_progress.refresh()
                        publish()

            with ui.row().classes("w-full justify-end gap-3"):
                preview = (
                    ui.button(
                        "Preview Training",
                        icon="visibility",
                        on_click=lambda: preview_training(knowledge_base_id),
                    )
                    .props("no-caps")
                    .mark("preview-training")
                )
                preview.set_visibility(
                    isinstance(storage.get("adapted_lesson"), Lesson)
                    and storage.get("training_plan_knowledge_base_id") == knowledge_base_id
                )
                ui.button("Close", on_click=dialog.close).props("flat no-caps").mark(
                    "training-close"
                )
                generate = (
                    ui.button("Generate", on_click=submit).props("no-caps").mark("training-submit")
                )
            ui.label("Draft only · awaiting human review.").classes("text-sm text-slate-500")
    storage["training_dialog"] = dialog
    dialog.open()


def show_generate_training_button(
    state: dict[str, str | None],
    on_progress: Callable[[dict[str, str | None]], None] | None = None,
) -> None:
    def open_dialog() -> None:
        knowledge_base_id = state["selected_knowledge_base_id"]
        if knowledge_base_id:
            show_training_dialog(
                knowledge_base_id, state.get("selected_knowledge_base_name"), on_progress
            )

    ui.button("Generate Training", icon="play_arrow", on_click=open_dialog).props(
        "no-caps"
    ).bind_enabled_from(
        state,
        "selected_knowledge_base_id",
        backward=bool,
    ).mark("generate-training")


def show_training_action(
    state: dict[str, str | None], on_progress: Callable[[dict[str, str | None]], None]
) -> None:
    with ui.card().classes("dashboard-card hero-card gap-5"):
        ui.label("Create training from your knowledge").classes("hero-title")
        ui.label(
            "Select a knowledge base, add documents, and generate a draft for review."
        ).classes("dashboard-subtitle")
        show_knowledge_base_selector(state)
        ui.label().bind_text_from(
            state,
            "selected_knowledge_base_name",
            backward=lambda name: f"Selected: {name}" if name else "No knowledge base selected",
        ).classes("font-semibold").mark("selected-knowledge-base")
        ui.label().bind_text_from(
            state,
            "source_status",
            backward=lambda value: value or "Select a knowledge base to get started.",
        ).classes("text-sm text-slate-500").mark("knowledge-base-status")
        with ui.element("div").classes("hero-controls"):
            show_upload_button(state, on_progress)
            show_generate_training_button(state, on_progress)
        ui.label("Generated training is a draft for human review.").classes(
            "text-sm text-slate-500"
        )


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


def show_current_run(progress: dict[str, str | None]) -> None:
    storage = ui.context.client.storage
    with ui.card().classes("dashboard-card run-card"):
        ui.label("Current Run").classes("text-2xl font-bold")
        ui.separator()
        if not progress:
            ui.label("No operation started on this page.").classes("text-slate-500")
            return
        training = progress.get("kind") == "training"
        with ui.row().classes("w-full justify-between items-center gap-3"):
            with ui.column().classes("gap-1 min-w-0"):
                ui.label(
                    progress.get("title")
                    or progress.get("topic")
                    or progress.get("filename")
                    or "PDF document"
                ).classes("text-lg font-semibold")
                ui.label(
                    f"Knowledge Base: {progress.get('knowledge_base_name') or 'Not selected'}"
                ).classes("text-sm text-slate-500")
            status = progress.get("status") or "Registering PDF"
            ui.badge(status, color="red-7" if status == "Failed" else "primary").mark(
                "current-run-status"
            )
        ui.label(progress.get("operation") or "").classes("text-sm").mark("current-run-operation")
        if training:
            show_training_stages(progress)
        else:
            show_ingestion_stages(progress)
        if progress.get("error"):
            ui.label(progress["error"] or "").classes("text-sm text-red-700").mark(
                "current-run-error"
            )
        key = "training" if training else "upload"
        dialog = storage.get(f"{key}_dialog")
        if (
            progress.get("status") not in ("Completed", "Indexed", "Failed")
            and isinstance(dialog, ui.dialog)
            and storage.get(f"{key}_dialog_run_id") == progress.get("run_id")
        ):
            ui.button("View progress", on_click=dialog.open).props("outline no-caps").mark(
                "view-current-progress"
            )
        if training and progress.get("status") == "Completed":
            ui.label(
                f"{progress.get('screen_count')} screens · Draft awaiting human review."
            ).classes("text-sm text-slate-500")
            ui.button(
                "Preview Training",
                on_click=lambda: preview_training(str(progress["knowledge_base_id"])),
            ).props("no-caps").mark("current-run-preview")


def show_homepage() -> None:
    state: dict[str, str | None] = {
        "selected_knowledge_base_id": None,
        "selected_knowledge_base_name": None,
        "source_status": None,
    }
    current_run = cast(
        dict[str, str | None], ui.context.client.storage.setdefault("current_run", {})
    )

    @ui.refreshable
    def render_current_run() -> None:
        show_current_run(current_run)

    def update_current_run(progress: dict[str, str | None]) -> None:
        if progress.get("event") == "start":
            current_run.clear()
        elif progress.get("run_id") != current_run.get("run_id"):
            return
        current_run.update(progress)
        if (
            progress.get("status") == "Indexed"
            and progress.get("knowledge_base_id") == state["selected_knowledge_base_id"]
        ):
            state["source_status"] = "Latest uploaded document indexed successfully."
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
