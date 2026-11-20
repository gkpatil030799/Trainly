"""Read-only learner interface for an existing Lesson; no AI or retrieval calls."""

import json
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path

from nicegui import ui

from trainly.home_ui import NAVIGATION, show_homepage, show_service_page, show_training_modules
from trainly.lesson import Lesson
from trainly.training_design import SourceCitation

STYLES = """
body {background:#F6F8FC;color:#14213D;font-family:Arial,sans-serif;}
.nicegui-content {padding:0;gap:0;}
.learner-header {height:72px;box-shadow:none;border-bottom:1px solid #E4E9F2;}
.lesson-name {overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0;}
.lesson-drawer {border-right:1px solid #E4E9F2;background:white;}
.sidebar-content {padding:28px 16px;gap:22px;}
.screen-link {width:100%;border-radius:12px;padding:10px 12px;text-align:left;}
.screen-link.active {background:#E8F2FF;color:#174FBC;font-weight:700;}
.screen-number {background:#EDF1F7;border-radius:50%;min-width:26px;height:26px;
  display:flex;align-items:center;justify-content:center;font-size:13px;}
.active .screen-number {background:#2463EB;color:white;}
.sidebar-expansion {width:100%;border-top:1px solid #E9EDF4;padding-top:12px;}
.sidebar-expansion .q-item {padding:8px 4px;}
.sidebar-expansion .q-expansion-item__content {max-height:220px;overflow-y:auto;}
.sidebar-copy {font-size:13px;line-height:1.6;white-space:pre-wrap;}
.learner-main {width:100%;max-width:1280px;margin:0 auto;padding:28px;}
.learning-card {width:100%;padding:32px;border:1px solid #E5EAF3;border-radius:22px;
  box-shadow:0 6px 24px rgba(26,49,91,.05);gap:26px;min-height:560px;}
.screen-title {font-size:30px;font-weight:700;line-height:1.25;margin:0;}
.screen-icon {background:#E6F1FF;border-radius:14px;padding:14px;}
.teaching-point {width:100%;padding:20px 22px;background:#F5F9FF;border-radius:14px;
  border-left:3px solid #2463EB;font-size:18px;line-height:1.75;white-space:pre-wrap;}
.source-section {width:100%;background:#F5F7FB;border-radius:12px;}
.source-section .q-item {min-height:52px;font-size:13px;}
.learner-nav .q-btn {border-radius:12px;min-height:46px;padding:0 22px;font-weight:600;}
@media(max-width:1000px) {.learner-main {padding:18px;}.learning-card {padding:22px;}}
"""


def load_lesson(path: Path) -> Lesson:
    return Lesson.model_validate_json(path.read_text(encoding="utf-8"))


def show_header(lesson: Lesson) -> None:
    with ui.header().classes("learner-header bg-white text-slate-900 items-center px-8 gap-5"):
        with ui.row().classes("items-center gap-2 shrink-0"):
            ui.icon("layers", color="primary", size="32px")
            ui.label("Trainly").classes("text-2xl font-bold")
        ui.separator().props("vertical").classes("h-7")
        ui.label(lesson.title).classes("lesson-name text-lg font-semibold flex-1").tooltip(
            lesson.title
        )
        ui.badge("DRAFT", color="amber-2", text_color="brown-9").classes("px-3 py-1 rounded-full")


def show_sidebar(lesson: Lesson, index: int, select_screen: Callable[[int], None]) -> None:
    with ui.column().classes("sidebar-content w-full"):
        with ui.row().classes("items-center gap-3"):
            ui.icon("menu_book", size="22px")
            ui.label("Lesson Overview").classes("font-bold text-base")
        if lesson.status == "incomplete" or lesson.evidence_gaps:
            ui.label("Incomplete lesson · human review required").classes("text-xs text-slate-500")
        with ui.column().classes("w-full gap-1"):
            for position, screen in enumerate(lesson.screens):
                with (
                    ui.button(on_click=partial(select_screen, position), color=None)
                    .props("flat no-caps align=left")
                    .classes(
                        "screen-link text-slate-800" + (" active" if position == index else "")
                    )
                    .mark(f"screen-{position + 1}")
                ):
                    with ui.row().classes("items-center no-wrap gap-3 w-full"):
                        ui.label(str(position + 1)).classes("screen-number shrink-0")
                        ui.label(screen.title).classes("text-sm normal-case")
        with ui.expansion("Learning Objectives", icon="track_changes", value=True).classes(
            "sidebar-expansion"
        ):
            for objective in lesson.learning_objectives:
                with ui.row().classes("no-wrap gap-2 px-2 py-2"):
                    ui.icon("circle", color="primary", size="6px").classes("mt-2 shrink-0")
                    ui.label(objective).classes("sidebar-copy")
        with ui.expansion("Evidence Gaps", icon="description").classes("sidebar-expansion"):
            for gap in lesson.evidence_gaps:
                ui.label(gap).classes("sidebar-copy px-2 py-2")
            if not lesson.evidence_gaps:
                ui.label("No evidence gaps recorded.").classes("sidebar-copy px-2 py-2")


def show_sources(citations: list[SourceCitation]) -> None:
    if not citations:
        ui.label("No source citations recorded for this screen.").classes("text-sm text-slate-500")
    for citation in citations:
        pages = ", ".join(str(page) for page in citation.source_pages or []) or "not recorded"
        title = citation.title or citation.source_id
        with ui.expansion(f"Source: {title} · PDF pages {pages}", icon="menu_book").classes(
            "source-section"
        ):
            ui.code(
                json.dumps(citation.model_dump(), ensure_ascii=False, indent=2), language="json"
            ).classes("w-full text-xs")


def show_learning_area(lesson: Lesson, index: int, select_screen: Callable[[int], None]) -> None:
    screen = lesson.screens[index]
    progress = (index + 1) / len(lesson.screens)
    with ui.element("main").classes("learner-main"):
        with ui.row().classes("w-full justify-between mb-2"):
            ui.label(f"Screen {index + 1} of {len(lesson.screens)}").classes("font-semibold").mark(
                "screen-counter"
            )
            ui.label(f"{progress:.0%}").classes("text-slate-500")
        ui.linear_progress(progress, color="primary", show_value=False).props(
            "rounded size=10px"
        ).classes("mb-6")
        with ui.card().classes("learning-card"):
            with ui.row().classes("items-center no-wrap gap-5"):
                ui.icon("auto_stories", color="primary", size="30px").classes("screen-icon")
                ui.label(screen.title).classes("screen-title").props(
                    "role=heading aria-level=1"
                ).mark("screen-title")
            for point in screen.key_teaching_points:
                ui.label(point).classes("teaching-point")
            with ui.column().classes("w-full gap-3 mt-auto"):
                show_sources(screen.citations)
            with ui.row().classes("learner-nav w-full justify-between pt-1"):
                previous = (
                    ui.button(
                        "Previous", icon="arrow_back", on_click=partial(select_screen, index - 1)
                    )
                    .props("outline no-caps")
                    .mark("previous")
                )
                following = (
                    ui.button("Next", on_click=partial(select_screen, index + 1))
                    .props("no-caps icon-right=arrow_forward")
                    .mark("next")
                )
                if index == 0:
                    previous.disable()
                if index == len(lesson.screens) - 1:
                    following.disable()


def show_lesson_preview(lesson: Lesson) -> ui.dialog:
    """Render a client-specific draft in place without replacing the configured lesson."""
    lesson = lesson.model_copy(deep=True)
    index = 0

    def select_screen(position: int) -> None:
        nonlocal index
        if not 0 <= position < len(lesson.screens):
            raise ValueError("Screen position is outside this lesson")
        index = position
        render_screen.refresh()

    with ui.dialog().props("maximized").mark("training-preview") as dialog:
        ui.add_head_html(f"<style>{STYLES}</style>")
        with ui.card().classes("w-full min-h-full bg-slate-50 gap-4 p-6"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label(lesson.title).classes("text-2xl font-bold")
                ui.badge("DRAFT", color="amber-2", text_color="brown-9")
                ui.button("Close Preview", on_click=dialog.close).props("flat no-caps").mark(
                    "close-preview"
                )
            ui.label("Preview only · human review required · not approved or published.")
            ui.label(f"Audience: {lesson.target_audience}")
            with ui.expansion("Learning Objectives", value=True).classes("w-full"):
                for objective in lesson.learning_objectives:
                    ui.label(objective)
            if lesson.status == "incomplete" or lesson.evidence_gaps:
                ui.label("Incomplete lesson · human review required").classes("text-amber-900")
            with ui.expansion("Evidence Gaps", value=bool(lesson.evidence_gaps)).classes("w-full"):
                for gap in lesson.evidence_gaps:
                    ui.label(gap)
                if not lesson.evidence_gaps:
                    ui.label("No evidence gaps recorded.")

            @ui.refreshable
            def render_screen() -> None:
                show_learning_area(lesson, index, select_screen)

            render_screen()
    dialog.open()
    return dialog


@ui.page("/learn")
def learner_page() -> None:
    try:
        lesson = load_lesson(Path(os.getenv("TRAINLY_LESSON_PATH", "output/lesson.json")))
    except (OSError, ValueError):
        ui.label("Lesson unavailable. Set TRAINLY_LESSON_PATH to a valid Lesson JSON file.")
        return
    ui.colors(primary="#2463EB")
    ui.add_head_html(f"<style>{STYLES}</style>")
    show_header(lesson)
    index = 0

    def select_screen(position: int) -> None:
        nonlocal index
        if not 0 <= position < len(lesson.screens):
            raise ValueError("Screen position is outside this lesson")
        index = position
        render_sidebar.refresh()
        render_main.refresh()

    with (
        ui.left_drawer(value=True, fixed=True)
        .props("width=300 breakpoint=1000")
        .classes("lesson-drawer")
    ):

        @ui.refreshable
        def render_sidebar() -> None:
            show_sidebar(lesson, index, select_screen)

        render_sidebar()

    @ui.refreshable
    def render_main() -> None:
        show_learning_area(lesson, index, select_screen)

    render_main()


@ui.page("/")
def home_page() -> None:
    show_homepage()


@ui.page("/training-modules")
def training_modules_page() -> None:
    path = Path(os.getenv("TRAINLY_LESSON_PATH", "output/lesson.json"))
    try:
        lesson = load_lesson(path)
    except FileNotFoundError:
        show_training_modules(None)
    except (OSError, ValueError):
        show_training_modules(None, load_failed=True)
    else:
        show_training_modules(lesson)


@ui.page("/{section}")
def service_page(section: str) -> None:
    if section not in NAVIGATION or section in {"home", "training-modules"}:
        ui.label("Page not found")
        ui.link("Back to Home", "/")
        return
    show_service_page(section)


def main() -> None:
    ui.run(
        title="Trainly",
        host="0.0.0.0",
        port=int(os.getenv("TRAINLY_LEARNER_PORT", "8503")),
        reload=False,
        show=False,
    )


if __name__ == "__main__":
    main()
