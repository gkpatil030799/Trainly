"""Render lessons with optional, independently verified learner-friendly wording."""

import asyncio
import hashlib
import json
import os
from typing import cast

import streamlit as st
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from psycopg import Error as DatabaseError
from sqlalchemy.exc import SQLAlchemyError

from trainly.adaptation import (
    PROMPT_VERSION,
    PROPOSAL_PROMPT_VERSION,
    propose_screen_adaptation,
    verify_adapted_screen,
)
from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan, ScreenPresentation, validate_screen_order
from trainly.retrieval import create_engine, create_vector_store, retrieve_cited_chunks
from trainly.tracing import trace_metadata, trace_operation
from trainly.training_design import SlideOutline, SourceCitation
from trainly.training_validation import VERIFICATION_PROMPT_VERSION, citation_key, source_citation

LAYOUT_LIMITATIONS = {
    "timeline": "Timeline events and their time labels are not mapped in this plan.",
    "step_by_step_process": "Ordered process steps are not mapped in this plan.",
    "comparison": "Comparison groups and shared attributes are not mapped in this plan.",
}


def show_lesson_details(lesson: Lesson) -> None:
    st.title(lesson.title)
    if lesson.status == "incomplete" or lesson.evidence_gaps:
        st.warning("DRAFT — INCOMPLETE LESSON. Human review required.")
    else:
        st.info("DRAFT — Human review required.")
    st.text(f"Audience: {lesson.target_audience}")
    duration = lesson.estimated_duration_minutes
    st.caption(
        f"Estimated duration: {duration} minutes" if duration else "Duration: not determined"
    )
    with st.expander("Learning objectives"):
        for objective in lesson.learning_objectives:
            st.text(objective)
    if lesson.evidence_gaps:
        with st.expander("Evidence gaps", expanded=True):
            for gap in lesson.evidence_gaps:
                st.text(gap)


def show_citations(citations: list[SourceCitation]) -> None:
    st.subheader("Sources")
    if not citations:
        st.info("No source citations recorded for this screen.")
    for citation in citations:
        with st.expander(citation.title or citation.source_id, expanded=True):
            st.json(citation.model_dump(mode="json"))


def show_screen(screen: SlideOutline, presentation: ScreenPresentation) -> None:
    st.header(screen.title)
    st.caption("Requested layout: " + presentation.presentation_type.replace("_", " "))
    limitation = LAYOUT_LIMITATIONS.get(presentation.presentation_type)
    if limitation:
        st.warning(limitation + " Showing teaching content as an explanation.")
    for point in screen.key_teaching_points:
        with st.container(border=True):
            st.text(point)
    show_citations(screen.citations)


def load_screen_evidence(
    screen: SlideOutline, schema_name: str
) -> dict[tuple[str, str, str, str], dict[str, object]]:
    """Read exact cited chunks from the existing index and release database resources."""
    if not screen.citations:
        return {}
    engine = create_engine()
    try:
        store = create_vector_store(engine, schema_name)
        chunks = retrieve_cited_chunks(screen.citations, store)
        return {citation_key(source_citation(chunk)): chunk for chunk in chunks}
    finally:
        asyncio.run(engine.close())


@trace_operation("lesson.wording")
def verified_screen_for_session(
    original: SlideOutline,
    target_audience: str,
    evidence: dict[tuple[str, str, str, str], dict[str, object]],
    model_name: str,
) -> SlideOutline:
    """Propose and verify once per input combination; cache safe fallbacks as well."""
    if not original.citations or any(
        citation_key(citation) not in evidence for citation in original.citations
    ):
        return original.model_copy(deep=True)
    inputs = {
        "original": original.model_dump(),
        "target_audience": target_audience,
        "evidence": [evidence.get(citation_key(citation)) for citation in original.citations],
        "model": model_name,
        "proposal_version": PROPOSAL_PROMPT_VERSION,
        "meaning_version": PROMPT_VERSION,
        "grounding_version": VERIFICATION_PROMPT_VERSION,
    }
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    results = cast(dict[str, SlideOutline], st.session_state.setdefault("verified_adaptations", {}))
    trace_metadata(cache_hit=key in results)
    if key not in results:
        try:
            model = ChatOpenAI(model=model_name, timeout=90, max_retries=0)
            proposal = propose_screen_adaptation(original, target_audience, model)
            results[key] = (
                original.model_copy(deep=True)
                if proposal.key_teaching_points == original.key_teaching_points
                else verify_adapted_screen(original, proposal.key_teaching_points, evidence, model)
            )
        except (ValueError, OpenAIError):
            results[key] = original.model_copy(deep=True)
    return results[key].model_copy(deep=True)


@trace_operation("lesson.wording-action")
def show_adaptation_controls(original: SlideOutline, target_audience: str) -> SlideOutline:
    if not st.toggle("Use learner-friendly wording", key="use_adaptation"):
        return original
    schema_name = os.getenv("TRAINLY_VECTOR_SCHEMA")
    if not schema_name:
        st.info("Learner-friendly wording is unavailable. Showing original content.")
        return original
    try:
        with st.spinner("Preparing and checking learner-friendly wording…"):
            evidence = load_screen_evidence(original, schema_name)
            result = verified_screen_for_session(
                original,
                target_audience,
                evidence,
                os.getenv("TRAINLY_ADAPTATION_MODEL", "gpt-5.2"),
            )
    except (ValueError, KeyError, OpenAIError, DatabaseError, SQLAlchemyError):
        st.warning("Learner-friendly wording is unavailable. Showing the original content.")
        return original
    if result.key_teaching_points != original.key_teaching_points:
        st.info("Learner-friendly wording passed both automated checks. Human review required.")
    else:
        st.caption("Showing original content; no verified adaptation is available.")
    return result


def move_screen(offset: int) -> None:
    st.session_state["screen_index"] += offset


def show_navigation(screen_count: int) -> None:
    index = st.session_state["screen_index"]
    previous, position, following = st.columns(3)
    previous.button(
        "Previous",
        key="previous_screen",
        disabled=index == 0,
        on_click=move_screen,
        args=(-1,),
    )
    position.caption(f"Screen {index + 1} of {screen_count}")
    following.button(
        "Next",
        key="next_screen",
        disabled=index == screen_count - 1,
        on_click=move_screen,
        args=(1,),
    )


def show_lesson(lesson: Lesson, plan: PresentationPlan) -> None:
    validate_screen_order(plan, len(lesson.screens))
    content = (lesson.model_dump_json(), plan.model_dump_json())
    if st.session_state.get("lesson_content") != content:
        st.session_state["lesson_content"] = content
        st.session_state["screen_index"] = 0
    show_lesson_details(lesson)
    show_navigation(len(lesson.screens))
    index = st.session_state["screen_index"]
    screen = show_adaptation_controls(lesson.screens[index], lesson.target_audience)
    show_screen(screen, plan.screens[index])


def main() -> None:
    st.set_page_config(page_title="Trainly lesson viewer", layout="wide")
    lesson_file = st.file_uploader("Lesson JSON", type=["json"])
    plan_file = st.file_uploader("Presentation plan JSON", type=["json"])
    if lesson_file is None or plan_file is None:
        st.info("Upload an existing lesson and its matching presentation plan to begin.")
        return
    try:
        lesson = Lesson.model_validate_json(lesson_file.getvalue())
        plan = PresentationPlan.model_validate_json(plan_file.getvalue())
        show_lesson(lesson, plan)
    except ValueError:
        st.error("Cannot display these files. Check the JSON schemas and screen references.")


if __name__ == "__main__":
    main()
