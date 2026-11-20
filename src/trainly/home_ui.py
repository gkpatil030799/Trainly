"""Dashboard presentation for existing capabilities; unavailable services stay explicit."""

from nicegui import ui

from trainly.lesson import Lesson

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
  gap:12px;width:100%;}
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


def show_training_action() -> None:
    with ui.card().classes("dashboard-card hero-card"):
        with ui.row().classes("w-full no-wrap items-center gap-6"):
            with ui.column().classes("hero-copy"):
                ui.label("Create training from your knowledge").classes("hero-title")
                ui.label(
                    "Select a knowledge base, add documents, and generate training modules "
                    "with agentic AI."
                ).classes("dashboard-subtitle")
                with ui.element("div").classes("hero-controls"):
                    ui.select([], label="Select a knowledge base").props(
                        "outlined dense"
                    ).disable().mark("knowledge-base-selector")
                    ui.button("Upload Documents", icon="upload_file").props(
                        "outline no-caps"
                    ).disable().mark("upload-documents")
                    ui.button("Generate Training", icon="play_arrow").props(
                        "no-caps"
                    ).disable().mark("generate-training")
                with ui.row().classes("items-center no-wrap gap-2"):
                    ui.icon("info_outline", color="primary", size="18px")
                    ui.label("Knowledge-base services are not available yet.").classes(
                        "text-sm text-slate-500"
                    )
            with ui.row().classes("hero-art no-wrap").props("aria-hidden=true"):
                ui.icon("description", size="48px", color="blue-4")
                ui.icon("play_circle_outline", size="48px", color="primary")


def show_current_run() -> None:
    with ui.card().classes("dashboard-card run-card"):
        with ui.row().classes("w-full justify-between items-center"):
            ui.label("Current Run").classes("text-2xl font-bold")
            ui.link("View Details →", "/jobs").classes("text-primary font-semibold")
        ui.separator()
        with ui.row().classes("empty-run no-wrap items-center gap-4"):
            ui.icon("work_outline", color="blue-4", size="32px")
            with ui.column().classes("gap-1"):
                ui.label("Run status unavailable").classes("text-base font-semibold")
                ui.label("No reliable run tracking is connected to this dashboard yet.").classes(
                    "text-sm text-slate-500"
                )


def show_homepage() -> None:
    with dashboard_frame("home", "Home", "Your knowledge, transformed into engaging training."):
        show_summary_cards()
        show_training_action()
        show_current_run()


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
