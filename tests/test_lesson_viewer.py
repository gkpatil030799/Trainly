"""Exercise real Streamlit rendering and navigation without network calls."""

import json
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from trainly import lesson_viewer
from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan, ScreenPresentation
from trainly.training_design import SlideOutline, SourceCitation


@pytest.fixture
def lesson():
    citation = SourceCitation(
        source_id="technical-fixture",
        edition="revision-a",
        pdf_sha256="a" * 64,
        chunk_id="technical-fixture:1",
        title="Technical guide",
        source_pages=[2],
        section_headings=["Orientation"],
        source_item_refs=["#/texts/1"],
        url="https://example.com/fixture.pdf",
    )
    return Lesson(
        title="Technical orientation",
        target_audience="Technical staff",
        learning_objectives=["Identify the supplied diagram."],
        screens=[
            SlideOutline(
                title=f"Content {index}",
                key_teaching_points=[
                    f"Original point {index}: **literal wording**; only if labeled.",
                    f"Original qualification {index}: except where otherwise noted.",
                ],
                citations=[citation],
            )
            for index in range(1, 5)
        ],
        status="incomplete",
        evidence_gaps=["No maintenance instructions supplied."],
    )


@pytest.fixture
def plan():
    return PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=index, presentation_type=kind)
            for index, kind in enumerate(
                ["explanation", "timeline", "step_by_step_process", "comparison"], start=1
            )
        ]
    )


@pytest.fixture
def app(lesson, plan):
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from trainly.lesson_viewer import show_lesson\n"
        "show_lesson(st.session_state.lesson, st.session_state.plan)"
    )
    app.session_state["lesson"] = lesson
    app.session_state["plan"] = plan
    return app


def test_navigation_preserves_every_point_citation_and_original_lesson(app, lesson):
    before = lesson.model_dump()
    app.run()
    assert app.button(key="previous_screen").disabled
    rendered_points = []
    for index, screen in enumerate(lesson.screens):
        assert not app.exception
        assert app.header[0].value == screen.title
        texts = [node.value for node in app.text]
        for point in screen.key_teaching_points:
            assert point in texts
            rendered_points.append(point)
        assert json.loads(app.json[0].value) == screen.citations[0].model_dump(mode="json")
        assert f"Screen {index + 1} of 4" in [node.value for node in app.caption]
        if index < 3:
            app.button(key="next_screen").click().run()
    assert len(rendered_points) == 8
    assert app.button(key="next_screen").disabled
    app.button(key="previous_screen").click().run()
    assert app.header[0].value == lesson.screens[2].title
    app.run()
    assert app.session_state["screen_index"] == 2
    assert lesson.model_dump() == before


def test_draft_gaps_objectives_and_unknown_duration_remain_visible(app, lesson):
    app.run()
    assert "DRAFT — INCOMPLETE LESSON" in app.warning[0].value
    texts = [node.value for node in app.text]
    assert lesson.learning_objectives[0] in texts
    assert lesson.evidence_gaps[0] in texts
    assert "Duration: not determined" in [node.value for node in app.caption]


def test_specialized_layouts_report_missing_structure_without_inventing_it(app, lesson):
    app.run()
    assert len(app.warning) == 1  # Only the draft banner for an explanation screen.
    for index, kind in enumerate(["timeline", "step_by_step_process", "comparison"], start=1):
        app.button(key="next_screen").click().run()
        warnings = [node.value for node in app.warning]
        assert lesson_viewer.LAYOUT_LIMITATIONS[kind] in warnings[-1]
        assert "Showing teaching content as an explanation." in warnings[-1]
        assert lesson.screens[index].key_teaching_points[0] in [node.value for node in app.text]


def test_new_lesson_or_plan_resets_navigation(app, lesson, plan):
    app.run().button(key="next_screen").click().run()
    changed = lesson.model_copy(deep=True)
    changed.title = "Another lesson"
    app.session_state["lesson"] = changed
    app.run()
    assert app.session_state["screen_index"] == 0
    app.button(key="next_screen").click().run()
    changed_plan = plan.model_copy(deep=True)
    changed_plan.screens[0].presentation_type = "comparison"
    app.session_state["plan"] = changed_plan
    app.run()
    assert app.session_state["screen_index"] == 0


def test_missing_citations_are_explicit_and_draft_is_not_presented_as_approved(app, lesson):
    lesson.status = "draft"
    lesson.evidence_gaps = []
    lesson.estimated_duration_minutes = 5
    lesson.screens[0].citations = []
    app.run()
    assert not app.exception
    assert "DRAFT — Human review required." in [node.value for node in app.info]
    assert "No source citations recorded for this screen." in [node.value for node in app.info]
    assert "Estimated duration: 5 minutes" in [node.value for node in app.caption]


def test_upload_screen_waits_for_both_files():
    app = AppTest.from_string("from trainly.lesson_viewer import main\nmain()").run()
    assert not app.exception
    assert app.info and not app.button


@pytest.mark.parametrize("invalid", ["lesson", "plan", "references"])
def test_invalid_uploads_show_an_error_without_rendering_content(
    monkeypatch, lesson, plan, invalid
):
    lesson_bytes = lesson.model_dump_json().encode()
    plan_bytes = plan.model_dump_json().encode()
    if invalid == "lesson":
        lesson_bytes = b"not json"
    elif invalid == "plan":
        plan_bytes = b"{}"
    else:
        plan.screens.pop()
        plan_bytes = plan.model_dump_json().encode()
    files = [MagicMock(), MagicMock()]
    files[0].getvalue.return_value = lesson_bytes
    files[1].getvalue.return_value = plan_bytes
    monkeypatch.setattr(lesson_viewer.st, "file_uploader", MagicMock(side_effect=files))

    app = AppTest.from_string("from trainly.lesson_viewer import main\nmain()").run()

    assert not app.exception
    assert app.error and not app.header and not app.button


def test_valid_uploads_use_existing_schemas_and_render_without_generating_content(
    monkeypatch, lesson, plan
):
    files = [MagicMock(), MagicMock()]
    files[0].getvalue.return_value = lesson.model_dump_json().encode()
    files[1].getvalue.return_value = plan.model_dump_json().encode()
    monkeypatch.setattr(lesson_viewer.st, "file_uploader", MagicMock(side_effect=files))

    app = AppTest.from_string("from trainly.lesson_viewer import main\nmain()").run()

    assert not app.exception and not app.error
    assert app.header[0].value == lesson.screens[0].title
