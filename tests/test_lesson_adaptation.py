"""Test automatic wording through the viewer, exact lookup and both verification checks."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from sqlalchemy.exc import SQLAlchemyError
from streamlit.testing.v1 import AppTest

from trainly import lesson_viewer
from trainly.adaptation import AdaptedContent, MeaningReview
from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan, ScreenPresentation
from trainly.training_design import SlideOutline, SourceCitation
from trainly.training_validation import GroundingReview, PointReview


@pytest.fixture
def lesson():
    citation = SourceCitation(
        source_id="technical",
        edition="a",
        pdf_sha256="a" * 64,
        chunk_id="technical:1",
        source_pages=[2],
    )
    return Lesson(
        title="Technical orientation",
        target_audience="New technicians",
        learning_objectives=["Inspect labeled fixtures."],
        status="incomplete",
        evidence_gaps=["No maintenance guidance supplied."],
        screens=[
            SlideOutline(
                title=f"Fixture {number}",
                key_teaching_points=[f"If labeled, inspect fixture {number} within 2 hours."],
                citations=[citation],
            )
            for number in [1, 2]
        ],
    )


@pytest.fixture
def meaning():
    return MeaningReview(
        meaning_preserved=True,
        omitted_facts=[],
        altered_facts=[],
        added_claims=[],
        reason="The technical wording preserves its qualification and limit.",
    )


@pytest.fixture
def grounding():
    return GroundingReview(
        points=[
            PointReview(
                point_id="0",
                source_conditions=[],
                missing_conditions=[],
                evidence_sufficient=True,
                supported=True,
                reason="Supported by the technical fixture.",
            )
        ]
    )


@pytest.fixture
def viewer(monkeypatch, lesson, meaning, grounding):
    document = Document(
        page_content=" ".join(screen.key_teaching_points[0] for screen in lesson.screens),
        metadata=lesson.screens[0].citations[0].model_dump(),
    )
    store = MagicMock()
    store.get_by_ids.return_value = [document]
    engine = MagicMock()
    engine.close = AsyncMock()
    monkeypatch.setattr(lesson_viewer, "create_engine", MagicMock(return_value=engine))
    monkeypatch.setattr(lesson_viewer, "create_vector_store", MagicMock(return_value=store))
    monkeypatch.setenv("TRAINLY_VECTOR_SCHEMA", "test_index")
    monkeypatch.setenv("TRAINLY_ADAPTATION_MODEL", "test-model")
    model = MagicMock(spec=ChatOpenAI)

    def respond(messages):
        payload = json.loads(messages[1][1])
        if isinstance(payload, list):
            return grounding
        if "teaching_points" in payload:
            return AdaptedContent(
                key_teaching_points=[
                    point.replace("If labeled, inspect", "Inspect").replace(
                        " hours.", " hours if labeled."
                    )
                    for point in payload["teaching_points"]
                ]
            )
        return meaning

    model.with_structured_output.return_value.invoke.side_effect = respond
    constructor = MagicMock(return_value=model)
    monkeypatch.setattr(lesson_viewer, "ChatOpenAI", constructor)
    app = AppTest.from_string(
        "import streamlit as st\nfrom trainly.lesson_viewer import show_lesson\n"
        "show_lesson(st.session_state.lesson, st.session_state.plan)"
    )
    app.session_state["lesson"] = lesson
    app.session_state["plan"] = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=i, presentation_type="explanation") for i in [1, 2]
        ]
    )
    app.session_state["use_adaptation"] = True
    return app, model, constructor, store, engine


def test_automatic_wording_uses_both_checks_and_navigation_reuses_results(viewer, lesson):
    app, model, constructor, store, engine = viewer
    before = lesson.model_dump()
    app.run()
    assert not app.exception and not app.text_area and not app.get("file_uploader")
    assert [button.label for button in app.button] == ["Previous", "Next"]
    for index in [0, 1]:
        expected = f"Inspect fixture {index + 1} within 2 hours if labeled."
        assert expected in [node.value for node in app.text]
        assert json.loads(app.json[0].value) == lesson.screens[index].citations[0].model_dump()
        assert "DRAFT — INCOMPLETE LESSON" in app.warning[0].value
        assert app.header[0].value == lesson.screens[index].title
        app.run()
        assert model.with_structured_output.return_value.invoke.call_count == (index + 1) * 3
        if index == 0:
            app.button(key="next_screen").click().run()
    app.button(key="previous_screen").click().run()
    assert "Inspect fixture 1 within 2 hours if labeled." in [node.value for node in app.text]
    assert model.with_structured_output.return_value.invoke.call_count == 6
    assert constructor.call_count == 2
    store.similarity_search_with_relevance_scores.assert_not_called()
    assert engine.close.await_count == store.get_by_ids.call_count
    assert lesson.model_dump() == before
    assert [call.args[0] for call in model.with_structured_output.call_args_list][:3] == [
        AdaptedContent,
        MeaningReview,
        GroundingReview,
    ]


@pytest.mark.parametrize("failure", ["proposal", "meaning", "grounding", "provider"])
def test_failed_generation_or_checks_display_and_cache_original(
    viewer, lesson, meaning, grounding, failure
):
    app, model, _, _, _ = viewer
    if failure == "meaning":
        meaning.meaning_preserved = False
        expected_calls = 2
    elif failure == "grounding":
        grounding.points[0].supported = False
        expected_calls = 3
    else:
        model.with_structured_output.return_value.invoke.side_effect = (
            OpenAIError("Provider unavailable") if failure == "provider" else lambda messages: None
        )
        expected_calls = 1
    app.run()
    assert not app.exception
    assert lesson.screens[0].key_teaching_points[0] in [node.value for node in app.text]
    assert not app.info
    app.run()
    assert model.with_structured_output.return_value.invoke.call_count == expected_calls


@pytest.mark.parametrize(
    "change",
    [
        "evidence",
        "audience",
        "model",
        "proposal_version",
        "meaning_version",
        "grounding_version",
    ],
)
def test_changed_adaptation_inputs_invalidate_cache(viewer, lesson, monkeypatch, change):
    app, model, _, store, _ = viewer
    app.run()
    if change == "evidence":
        store.get_by_ids.return_value[0].page_content += " Additional source context."
    elif change == "audience":
        changed = lesson.model_copy(deep=True)
        changed.target_audience = "Experienced technicians"
        app.session_state["lesson"] = changed
    elif change == "model":
        monkeypatch.setenv("TRAINLY_ADAPTATION_MODEL", "another-model")
    else:
        name = {
            "proposal_version": "PROPOSAL_PROMPT_VERSION",
            "meaning_version": "PROMPT_VERSION",
            "grounding_version": "VERIFICATION_PROMPT_VERSION",
        }[change]
        monkeypatch.setattr(lesson_viewer, name, "next-version")
    app.run()
    assert not app.exception
    assert model.with_structured_output.return_value.invoke.call_count == 6


@pytest.mark.parametrize("problem", ["missing", "wrong_version", "database"])
def test_unavailable_exact_evidence_keeps_original_without_llm_calls(viewer, lesson, problem):
    app, _, constructor, store, engine = viewer
    if problem == "missing":
        store.get_by_ids.return_value = []
    elif problem == "wrong_version":
        store.get_by_ids.return_value[0].metadata["edition"] = "another-version"
    else:
        store.get_by_ids.side_effect = SQLAlchemyError("Sensitive connection details")
    app.run()
    assert not app.exception
    assert lesson.screens[0].key_teaching_points[0] in [node.value for node in app.text]
    assert "Sensitive" not in app.warning[-1].value
    constructor.assert_not_called()
    engine.close.assert_awaited_once()
    store.similarity_search_with_relevance_scores.assert_not_called()


def test_new_source_hash_cannot_reuse_previous_versions_result(viewer, lesson):
    app, model, _, _, _ = viewer
    app.run()
    changed = lesson.model_copy(deep=True)
    changed.screens[0].citations[0] = (
        changed.screens[0].citations[0].model_copy(update={"pdf_sha256": "b" * 64})
    )
    app.session_state["lesson"] = changed
    app.run()
    assert changed.screens[0].key_teaching_points[0] in [node.value for node in app.text]
    assert model.with_structured_output.return_value.invoke.call_count == 3
    assert not app.info


def test_original_proposal_needs_no_verification_calls(viewer, lesson):
    app, model, _, _, _ = viewer
    model.with_structured_output.return_value.invoke.side_effect = None
    model.with_structured_output.return_value.invoke.return_value = AdaptedContent(
        key_teaching_points=lesson.screens[0].key_teaching_points
    )
    app.run().run()
    assert lesson.screens[0].key_teaching_points[0] in [node.value for node in app.text]
    assert model.with_structured_output.return_value.invoke.call_count == 1


def test_disabled_adaptation_and_missing_configuration_do_not_call_model(
    viewer, lesson, monkeypatch
):
    app, _, constructor, _, _ = viewer
    app.session_state["use_adaptation"] = False
    app.run()
    assert lesson.screens[0].key_teaching_points[0] in [node.value for node in app.text]
    app.toggle(key="use_adaptation").set_value(True)
    monkeypatch.delenv("TRAINLY_VECTOR_SCHEMA")
    app.run()
    constructor.assert_not_called()


def test_no_citations_means_no_database_or_llm_calls(viewer, lesson):
    app, _, constructor, store, _ = viewer
    lesson.screens[0].citations = []
    app.run()
    assert not app.exception
    constructor.assert_not_called()
    store.get_by_ids.assert_not_called()


def test_session_results_are_not_shared_with_another_viewer(viewer, lesson):
    app, model, _, _, _ = viewer
    app.run()
    fresh = AppTest.from_string(
        "import streamlit as st\nfrom trainly.lesson_viewer import show_lesson\n"
        "show_lesson(st.session_state.lesson, st.session_state.plan)"
    )
    fresh.session_state["lesson"] = lesson
    fresh.session_state["plan"] = app.session_state["plan"]
    fresh.session_state["use_adaptation"] = True
    fresh.run()
    assert not fresh.exception
    assert model.with_structured_output.return_value.invoke.call_count == 6
