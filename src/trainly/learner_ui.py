"""Read-only learner interface for an existing Lesson; no AI or retrieval calls."""

import json
import os
from collections.abc import Callable
from functools import partial
from itertools import groupby
from pathlib import Path

from nicegui import app, ui

from trainly.home_ui import (
    NAVIGATION,
    show_homepage,
    show_saved_trainings,
    show_service_page,
    show_training_modules,
)
from trainly.lesson import Lesson
from trainly.presentation import (
    PresentationPlan,
    ScreenPresentation,
    VisualBlock,
    chart_value,
    comparison_plot_values,
    numeric_options,
    resolve_screen_presentation,
    validate_screen_order,
)
from trainly.tracing import flush_traces, trace_operation
from trainly.training_design import SlideOutline, SourceCitation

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
.explanation-card {padding:clamp(18px,3vw,28px);border:1px solid #E4E9F2;
  border-radius:16px;box-shadow:0 3px 12px rgba(26,49,91,.04);background:white;}
.explanation-copy {font-size:18px;line-height:1.8;white-space:pre-wrap;overflow-wrap:anywhere;}
.stat-card {padding:24px;border-radius:18px;border:1px solid #DCE7F6;
  background:linear-gradient(140deg,#F0F6FF,white);box-shadow:none;gap:10px;}
.numeric-panels .explanation-card {padding:18px;gap:12px;}
.numeric-panels .stat-card {padding:18px;gap:8px;}
.stat-number {font-size:clamp(26px,3vw,42px);font-weight:750;line-height:1.15;
  color:#174FBC;overflow-wrap:anywhere;}
.takeaway-card {padding:26px;border-radius:18px;background:#EEF6FF;
  border-left:4px solid #2463EB;box-shadow:none;}
.takeaway-copy {font-size:22px;font-weight:600;line-height:1.5;white-space:pre-wrap;}
.supporting-detail {width:100%;border:1px solid #E4E9F2;border-radius:12px;}
.supporting-detail .q-expansion-item__content {padding:8px 20px 20px;}
.source-section {width:100%;background:#F5F7FB;border-radius:12px;}
.source-section .q-item {min-height:52px;font-size:13px;overflow-wrap:anywhere;}
.source-section pre {white-space:pre-wrap;overflow-wrap:anywhere;}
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


def show_explanation(teaching_points: list[str]) -> None:
    with ui.column().classes("w-full gap-4").mark("explanation-layout"):
        for point in teaching_points:
            with ui.card().classes("explanation-card w-full"):
                with ui.row().classes("w-full items-start no-wrap gap-4"):
                    ui.icon("info_outline", color="primary", size="22px").classes(
                        "shrink-0 mt-1"
                    ).props('aria-hidden="true"')
                    ui.label(point).classes("explanation-copy flex-1 min-w-0").mark(
                        "explanation-point"
                    )


def show_comparison(teaching_points: list[str], presentation: ScreenPresentation) -> None:
    with ui.column().classes("w-full gap-4").mark("comparison-layout"):
        with ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 gap-4 w-full"):
            for number, group in enumerate(presentation.comparison_groups, start=1):
                with (
                    ui.card().classes("explanation-card w-full").mark(f"comparison-group-{number}")
                ):
                    ui.label(f"Group {number}").classes("text-lg font-semibold")
                    for index in group:
                        ui.label(teaching_points[index - 1]).classes("explanation-copy").mark(
                            "comparison-point"
                        )
        if presentation.shared_point_indices:
            with ui.card().classes("explanation-card w-full").mark("comparison-shared"):
                ui.label("Shared information").classes("text-lg font-semibold")
                for index in presentation.shared_point_indices:
                    ui.label(teaching_points[index - 1]).classes("explanation-copy").mark(
                        "comparison-point"
                    )


def show_process(teaching_points: list[str], presentation: ScreenPresentation) -> None:
    with (
        ui.stepper()
        .props("vertical flat header-nav")
        .classes("w-full")
        .mark("process-layout") as stepper
    ):
        for number, index in enumerate(presentation.point_indices, start=1):
            with ui.step(str(number), title=f"Step {number}"):
                ui.label(teaching_points[index - 1]).classes("explanation-copy").mark(
                    "process-point"
                )
                with ui.stepper_navigation():
                    ui.button(
                        "Previous step", on_click=partial(stepper.set_value, str(number - 1))
                    ).props("flat no-caps").set_enabled(number > 1)
                    ui.button(
                        "Next step", on_click=partial(stepper.set_value, str(number + 1))
                    ).props("no-caps").set_enabled(number < len(presentation.point_indices))


def show_timeline(teaching_points: list[str], presentation: ScreenPresentation) -> None:
    with ui.timeline(color="primary").classes("w-full").mark("timeline-layout"):
        for number, index in enumerate(presentation.point_indices, start=1):
            with ui.timeline_entry(title=f"Stage {number}"):
                ui.label(teaching_points[index - 1]).classes("explanation-copy").mark(
                    "timeline-point"
                )


def show_numeric_block(point: str, block: VisualBlock) -> None:
    """Render validated exact measures; derive labels from their original context."""
    options = {option["text"]: option for option in numeric_options(point)}
    with (
        ui.grid(columns="repeat(auto-fit,minmax(min(100%,220px),1fr))")
        .classes("w-full gap-4")
        .mark(f"{block.kind}-block")
    ):
        for index, value in enumerate(block.values):
            option = options[value]
            label = block.labels[index] if block.labels else option["context"]
            with ui.card().classes("stat-card w-full"):
                ui.label(label).classes("text-lg font-semibold").mark("numeric-label")
                ui.label(option["amount"]).classes("stat-number").mark("stat-value")
                ui.label(option["unit"]).classes("text-sm font-semibold text-slate-600")
                if option["period"]:
                    ui.label(option["period"]).classes("text-sm text-slate-600")
                if label != option["context"]:
                    ui.label(option["context"]).classes("text-xs text-slate-600 leading-relaxed")


def comparison_chart_options(point: str, block: VisualBlock) -> dict[str, object]:
    """Adapt a validated pair to ECharts; keep source signs, scale and display text."""
    options = comparison_plot_values(point, block)
    currency = next((c for c in "$€£" if options[0]["amount"].startswith(c)), "")
    data = []
    for option in options:
        number = chart_value(option["amount"])
        data.append(
            {
                "value": number,
                "label": {
                    "show": True,
                    "formatter": option["amount"],
                    "position": "bottom" if number < 0 else "top",
                },
            }
        )
    return {
        "animation": False,
        "aria": {"enabled": True},
        "grid": {"left": 12, "right": 20, "top": 45, "bottom": 15, "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": [option["period"] for option in options],
            "axisLabel": {
                "interval": 0,
                "width": 72,
                "overflow": "break",
                "lineHeight": 16,
                "hideOverlap": True,
            },
        },
        "yAxis": {
            "type": "value",
            "name": f"{currency} {options[0]['unit']}".strip(),
            "scale": False,
        },
        "series": [
            {
                "type": "bar",
                "barMaxWidth": 90,
                "itemStyle": {"color": "#2463EB"},
                "data": data,
            }
        ],
    }


def show_value_chart(point: str, block: VisualBlock) -> None:
    """Delegate plotting to NiceGUI/ECharts, with complete source context visible."""
    options = comparison_plot_values(point, block)
    option = options[0]
    label = block.labels[0] if block.labels else option["context"]
    with ui.card().classes("explanation-card w-full").mark("bar_comparison-block"):
        ui.label(label).classes("text-lg font-semibold").mark("numeric-label")
        ui.echart(comparison_chart_options(point, block), renderer="svg").classes(
            "w-full h-60"
        ).mark("value-chart")
        ui.label(" · ".join(value["text"] for value in options)).classes("text-sm text-slate-600")
        if label != option["context"]:
            ui.label(option["context"]).classes("text-xs text-slate-600 leading-relaxed")


def show_takeaway(block: VisualBlock) -> None:
    with ui.card().classes("takeaway-card w-full").mark("takeaway-block"):
        ui.icon("lightbulb_outline", color="primary", size="24px").props('aria-hidden="true"')
        ui.label(block.takeaway or "").classes("takeaway-copy")


def show_numeric_group(point: str, blocks: list[VisualBlock]) -> None:
    """Keep shared context above responsive panels without duplicating the source point."""
    with (
        ui.expansion("Full teaching point", icon="notes")
        .classes("supporting-detail")
        .mark("supporting-detail")
    ):
        ui.label(point).classes("explanation-copy").mark("original-point")
    with (
        ui.grid(columns="repeat(auto-fit,minmax(min(100%,320px),1fr))")
        .classes("numeric-panels w-full gap-4 items-start")
        .mark("numeric-panels")
    ):
        for block in blocks:
            with ui.column().classes("w-full min-w-0 gap-0"):
                if block.kind == "bar_comparison":
                    show_value_chart(point, block)
                else:
                    show_numeric_block(point, block)


def show_composition(points: list[str], presentation: ScreenPresentation) -> None:
    """Render consecutive numeric selections with one complete supporting point."""
    with ui.column().classes("w-full gap-5").mark("composition-layout"):
        for indices, group in groupby(presentation.blocks, key=lambda block: block.point_indices):
            grouped = list(group)
            originals = [points[i - 1] for i in indices]
            if grouped[0].kind in {"statistic", "value_comparison", "bar_comparison"}:
                show_numeric_group(originals[0], grouped)
                continue
            if grouped[0].kind == "explanation":
                show_explanation(originals)
                continue
            show_takeaway(grouped[0])
            if grouped[0].takeaway != originals[0]:
                with (
                    ui.expansion("Full teaching point", icon="notes")
                    .classes("supporting-detail")
                    .mark("supporting-detail")
                ):
                    ui.label(originals[0]).classes("explanation-copy").mark("original-point")


def show_screen_content(
    screen: SlideOutline, screen_number: int, presentation: ScreenPresentation | None
) -> None:
    """Render original wording, validated visuals and citations without navigation."""
    layout = resolve_screen_presentation(
        presentation,
        screen_number,
        len(screen.key_teaching_points),
        screen.key_teaching_points,
    )
    if presentation is not None and layout.presentation_type != presentation.presentation_type:
        ui.label("Showing complete teaching content.").classes("text-sm text-slate-500")
    if layout.presentation_type == "composition":
        show_composition(screen.key_teaching_points, layout)
    elif layout.presentation_type == "comparison":
        show_comparison(screen.key_teaching_points, layout)
    elif layout.presentation_type == "step_by_step_process":
        show_process(screen.key_teaching_points, layout)
    elif layout.presentation_type == "timeline":
        show_timeline(screen.key_teaching_points, layout)
    else:
        show_explanation(screen.key_teaching_points)
    with ui.column().classes("w-full gap-3 mt-auto"):
        show_sources(screen.citations)


def show_learning_area(
    lesson: Lesson,
    index: int,
    select_screen: Callable[[int], None],
    *,
    presentation: ScreenPresentation | None = None,
) -> None:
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
            show_screen_content(screen, index + 1, presentation)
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


def show_save_draft_action(on_save: Callable[[], None]) -> None:
    with ui.row().classes("w-full items-center gap-4"):
        message = ui.label("").mark("save-draft-message")

        def save() -> None:
            try:
                on_save()
            except OSError:
                message.set_text("Draft could not be saved. Check storage permissions and retry.")
            except ValueError as error:
                message.set_text(str(error).partition("\n")[0])
            else:
                message.set_text("Draft saved. It is available in Saved Trainings.")
                button.set_text("Saved")
                button.disable()

        button = (
            ui.button("Save Draft", icon="save", on_click=save).props("no-caps").mark("save-draft")
        )
        ui.link("Saved Trainings", "/saved-trainings").classes("text-primary")


@trace_operation("preview.prepare")
def show_lesson_preview(
    lesson: Lesson,
    presentation_plan: PresentationPlan | None = None,
    *,
    on_save: Callable[[], None] | None = None,
    on_feedback: Callable[[int], None] | None = None,
    version_info: str | None = None,
) -> ui.dialog:
    """Render a client-specific draft in place without replacing the configured lesson."""
    lesson = lesson.model_copy(deep=True)
    try:
        presentation_plan = PresentationPlan.model_validate(presentation_plan)
        validate_screen_order(presentation_plan, len(lesson.screens))
    except ValueError:
        presentation_plan = None
    presentations = (
        {screen.screen_number: screen for screen in presentation_plan.screens}
        if presentation_plan is not None
        else {}
    )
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
            if version_info is not None:
                ui.label(version_info).mark("draft-version")
            if on_save is not None:
                show_save_draft_action(on_save)
            if on_feedback is not None:
                ui.button(
                    "Give Feedback", icon="feedback", on_click=lambda: on_feedback(index + 1)
                ).props("outline no-caps").mark("give-feedback")
            ui.label(f"Audience: {lesson.target_audience}")
            if not presentations:
                ui.label(
                    "Presentation plan unavailable or invalid. Showing text-only content."
                ).classes("text-sm text-slate-500").mark("presentation-unavailable")
            with ui.expansion("Learning Objectives", value=False).classes("w-full"):
                for objective in lesson.learning_objectives:
                    ui.label(objective)
            if lesson.status == "incomplete" or lesson.evidence_gaps:
                ui.label("Incomplete lesson · human review required").classes("text-amber-900")
            with ui.expansion("Evidence Gaps", value=False).classes("w-full"):
                for gap in lesson.evidence_gaps:
                    ui.label(gap)
                if not lesson.evidence_gaps:
                    ui.label("No evidence gaps recorded.")

            @ui.refreshable
            def render_screen() -> None:
                show_learning_area(
                    lesson, index, select_screen, presentation=presentations.get(index + 1)
                )

            render_screen()
    dialog.open()
    return dialog


@trace_operation("feedback.compare")
def show_revision_comparison(
    original: Lesson,
    original_plan: PresentationPlan,
    proposed: Lesson,
    proposed_plan: PresentationPlan,
    screen_number: int,
) -> None:
    """Display one original/proposed pair with the same renderer as the lesson preview."""
    ui.label("Original vs. Proposed Revision").classes("text-xl font-bold")
    ui.badge("DRAFT · NOT SAVED", color="amber-2", text_color="brown-9")
    with ui.grid(columns=1).classes("w-full md:grid-cols-2 gap-6"):
        for title, lesson, plan in (
            ("Original", original, original_plan),
            ("Proposed Revision", proposed, proposed_plan),
        ):
            with ui.card().classes("w-full min-w-0"):
                ui.label(title).classes("text-lg font-semibold")
                screen = lesson.screens[screen_number - 1]
                ui.label(screen.title).classes("font-semibold")
                show_screen_content(screen, screen_number, plan.screens[screen_number - 1])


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


@ui.page("/saved-trainings")
def saved_trainings_page() -> None:
    show_saved_trainings()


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
    app.on_shutdown(flush_traces)
    ui.run(
        title="Trainly",
        host="0.0.0.0",
        port=int(os.getenv("TRAINLY_LEARNER_PORT", "8503")),
        reload=False,
        show=False,
    )


if __name__ == "__main__":
    main()
