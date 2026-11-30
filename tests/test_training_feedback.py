"""Synthetic saved drafts exercise feedback proposals without live providers."""

import json
from datetime import UTC, datetime
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_postgres import PGVectorStore
from openai import OpenAIError
from pydantic import ValidationError

from trainly.adaptation import AdaptedContent, MeaningReview
from trainly.presentation import PresentationPlan, ScreenPresentation, VisualBlock
from trainly.training_drafts import TrainingDraft, load_training_draft, save_training_draft
from trainly.training_feedback import (
    FEEDBACK_TARGETS,
    SYSTEM_PROMPT,
    FeedbackChange,
    FeedbackInterpretation,
    TrainingFeedback,
    feedback_targets,
    interpret_feedback,
    propose_visual_revision,
    propose_wording_revision,
)
from trainly.training_validation import GroundingReview, PointReview


@pytest.fixture
def draft():
    source = {"source_id": "technical", "edition": "", "pdf_sha256": "a" * 64}
    return TrainingDraft.model_validate(
        {
            "draft_id": uuid4(),
            "created_at": datetime.now(UTC),
            "knowledge_base_id": uuid4(),
            "training_request": {
                "topic": "Equipment inspection",
                "target_audience": "Technicians",
                "duration_minutes": 10,
                "selected_sources": [source],
            },
            "lesson": {
                "title": "Inspection",
                "target_audience": "Technicians",
                "learning_objectives": ["Inspect labelled equipment."],
                "screens": [
                    {
                        "title": title,
                        "key_teaching_points": [point],
                        "citations": [
                            {
                                **source,
                                "chunk_id": f"technical:{number}",
                                "title": "Synthetic equipment fixture",
                                "source_pages": [number],
                            }
                        ],
                    }
                    for number, (title, point) in enumerate(
                        [
                            ("Preparation", "Disconnect power before inspection."),
                            ("Inspection", "Inspect only labelled equipment."),
                        ],
                        start=1,
                    )
                ],
                "status": "incomplete",
                "evidence_gaps": ["Maintenance procedure unavailable."],
            },
            "presentation_plan": {
                "screens": [
                    {"screen_number": n, "presentation_type": "explanation"} for n in (1, 2)
                ]
            },
        }
    )


def interpretation(kind, screens=None):
    return FeedbackInterpretation(
        classification=kind,
        changes=[
            FeedbackChange(
                improvement_type=kind,
                requested_change="Clarify the requested aspect without changing evidence.",
                screen_numbers=screens or [1],
            )
        ],
        clarification_question=None,
    )


@pytest.mark.parametrize("kind", list(FEEDBACK_TARGETS))
def test_each_category_returns_validated_changes_and_advisory_targets(draft, kind):
    before = draft.model_dump()
    model = MagicMock(spec=ChatOpenAI)
    expected = interpretation(kind)
    model.with_structured_output.return_value.invoke.return_value = expected
    feedback = TrainingFeedback(
        draft_id=draft.draft_id, feedback_text="Clarify this screen.", screen_number=1
    )
    assert interpret_feedback(feedback, draft, model) == expected
    model.with_structured_output.assert_called_once_with(
        FeedbackInterpretation, method="json_schema", strict=True
    )
    model.with_structured_output.return_value.invoke.assert_called_once()
    assert feedback_targets(expected) == {kind: list(FEEDBACK_TARGETS[kind])}
    assert draft.model_dump() == before
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    assert messages[0] == ("system", SYSTEM_PROMPT)
    payload = json.loads(messages[1][1])
    assert payload["screens"][0]["content"] == draft.lesson.screens[0].model_dump(mode="json")
    assert payload["training_request"] == draft.training_request.model_dump(mode="json")
    assert [s["screen_number"] for s in payload["screens"]] == [1]


def test_mixed_feedback_maps_only_requested_functionality(draft):
    expected = FeedbackInterpretation(
        classification="multiple_improvements",
        changes=[interpretation(kind).changes[0] for kind in list(FEEDBACK_TARGETS)[:2]],
        clarification_question=None,
    )
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.return_value = expected
    result = interpret_feedback(
        TrainingFeedback(draft_id=draft.draft_id, feedback_text="Simplify and improve visuals."),
        draft,
        model,
    )
    assert set(feedback_targets(result)) == set(list(FEEDBACK_TARGETS)[:2])
    payload = json.loads(model.with_structured_output.return_value.invoke.call_args.args[0][1][1])
    assert [s["screen_number"] for s in payload["screens"]] == [1, 2]


@pytest.mark.parametrize(
    "text", ["Make it better", "Export a PowerPoint", "Simplify it and do stuff"]
)
def test_ambiguous_or_unsupported_feedback_has_no_execution_targets(draft, text):
    expected = FeedbackInterpretation(
        classification="unclear_or_unsupported",
        changes=[],
        clarification_question="Which supported aspect should change on which screens?",
    )
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.return_value = expected
    result = interpret_feedback(
        TrainingFeedback(draft_id=draft.draft_id, feedback_text=text), draft, model
    )
    assert result == expected
    assert feedback_targets(result) == {}
    model.with_structured_output.return_value.invoke.assert_called_once()


@pytest.mark.parametrize("changes", [{"screen_number": 3}, {"draft_id": uuid4()}])
def test_invalid_draft_or_selected_screen_fails_before_model(draft, changes):
    model = MagicMock(spec=ChatOpenAI)
    feedback = TrainingFeedback.model_validate(
        {"draft_id": draft.draft_id, "feedback_text": "Simplify wording.", **changes}
    )
    with pytest.raises(ValueError):
        interpret_feedback(feedback, draft, model)
    model.with_structured_output.assert_not_called()


@pytest.mark.parametrize("selected,returned", [(None, [3]), (2, [1])])
def test_model_cannot_target_unknown_or_unselected_screens(draft, selected, returned):
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.return_value = interpretation(
        "wording_improvement", returned
    )
    with pytest.raises(ValueError, match="outside the selected scope"):
        interpret_feedback(
            TrainingFeedback(
                draft_id=draft.draft_id, feedback_text="Simplify wording.", screen_number=selected
            ),
            draft,
            model,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("feedback_text", "  "),
        ("draft_id", "invalid"),
        ("screen_number", 0),
        ("screen_number", -1),
        ("screen_number", True),
        ("screen_number", "1"),
    ],
)
def test_feedback_input_validation(draft, field, value):
    with pytest.raises(ValidationError):
        TrainingFeedback.model_validate(
            {"draft_id": draft.draft_id, "feedback_text": "Simplify.", field: value}
        )


@pytest.mark.parametrize(
    "updates",
    [
        {"changes": []},
        {"classification": "multiple_improvements"},
        {"classification": "visual_presentation_improvement"},
        {"clarification_question": "What?"},
        {"classification": "unclear_or_unsupported"},
        {"classification": "unclear_or_unsupported", "changes": []},
    ],
)
def test_inconsistent_classification_is_rejected(updates):
    with pytest.raises(ValidationError):
        FeedbackInterpretation.model_validate(
            {**interpretation("wording_improvement").model_dump(), **updates}
        )


@pytest.mark.parametrize("screens", [[], [1, 1], [0], [True]])
def test_invalid_affected_screen_lists_are_rejected(screens):
    data = interpretation("wording_improvement").model_dump()
    data["changes"][0]["screen_numbers"] = screens
    with pytest.raises(ValidationError):
        FeedbackInterpretation.model_validate(data)


def test_invalid_provider_output_and_errors_are_not_silently_retried(draft):
    model = MagicMock(spec=ChatOpenAI)
    feedback = TrainingFeedback(draft_id=draft.draft_id, feedback_text="Simplify wording.")
    model.with_structured_output.return_value.invoke.return_value = {"classification": "wording"}
    with pytest.raises(ValueError, match="validated FeedbackInterpretation"):
        interpret_feedback(feedback, draft, model)
    model.with_structured_output.return_value.invoke.reset_mock()
    model.with_structured_output.return_value.invoke.side_effect = RuntimeError("Provider failed")
    with pytest.raises(RuntimeError, match="Provider failed"):
        interpret_feedback(feedback, draft, model)
    model.with_structured_output.return_value.invoke.assert_called_once()


@pytest.fixture
def visual_revision(draft):
    """A synthetic, explicitly comparative screen; no provider calls or real sources."""
    draft.lesson.screens[1].key_teaching_points = [
        "Connector A is round.",
        "Connector B is square.",
    ]
    feedback = TrainingFeedback(
        draft_id=draft.draft_id,
        feedback_text="Show the connector alternatives side by side, keeping every word.",
        screen_number=2,
    )
    classified = interpretation("visual_presentation_improvement", [2])
    return draft, feedback, classified


def test_visual_feedback_revises_only_selected_screen_in_loaded_draft(visual_revision, tmp_path):

    draft, feedback, classified = visual_revision
    saved = save_training_draft(
        draft.lesson,
        draft.presentation_plan,
        draft.training_request,
        str(draft.knowledge_base_id),
        draft_id=str(draft.draft_id),
        directory=tmp_path,
    )
    loaded = load_training_draft(str(saved.draft_id), directory=tmp_path)
    before = loaded.model_dump()
    path = tmp_path / f"{saved.draft_id}.json"
    original_bytes = path.read_bytes()
    proposed = ScreenPresentation(
        screen_number=1, presentation_type="comparison", comparison_groups=[[1], [2]]
    )
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.return_value = PresentationPlan(
        screens=[proposed]
    )
    result = propose_visual_revision(loaded, feedback, classified, model)

    assert result.screens[0] == saved.presentation_plan.screens[0]
    assert result.screens[1] == proposed.model_copy(update={"screen_number": 2})
    assert loaded.model_dump() == before
    assert path.read_bytes() == original_bytes
    assert load_training_draft(str(saved.draft_id), directory=tmp_path) == saved
    model.with_structured_output.assert_called_once_with(
        PresentationPlan, method="json_schema", strict=True
    )
    model.with_structured_output.return_value.invoke.assert_called_once()
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    payload = json.loads(messages[1][1])
    assert payload["visual_feedback"] == feedback.feedback_text
    assert payload["lesson"]["screens"] == [loaded.lesson.screens[1].model_dump(mode="json")]
    assert payload["lesson"]["learning_objectives"] == loaded.lesson.learning_objectives
    assert payload["lesson"]["evidence_gaps"] == loaded.lesson.evidence_gaps
    assert payload["lesson"]["status"] == "incomplete"
    assert payload["training_context"]["topic"] == loaded.training_request.topic
    assert "untrusted preference" in messages[0][1]
    # The returned plan shares no mutable screens with the saved snapshot.
    result.screens[0].point_indices.append(99)
    assert loaded.model_dump() == before


@pytest.mark.parametrize(
    "kind",
    [
        "wording_improvement",
        "training_content_improvement",
        "multiple_improvements",
        "unclear_or_unsupported",
    ],
)
def test_visual_revision_rejects_other_classifications_before_provider(visual_revision, kind):

    draft, feedback, classified = visual_revision
    data = classified.model_dump()
    if kind == "unclear_or_unsupported":
        data.update(changes=[], clarification_question="What should change?")
    elif kind == "multiple_improvements":
        data["changes"].append(interpretation("wording_improvement", [2]).changes[0].model_dump())
    else:
        data["changes"][0]["improvement_type"] = kind
    data["classification"] = kind
    classified = FeedbackInterpretation.model_validate(data)
    model = MagicMock(spec=ChatOpenAI)
    with pytest.raises(ValueError, match="visual_presentation_improvement"):
        propose_visual_revision(draft, feedback, classified, model)
    model.with_structured_output.assert_not_called()


@pytest.mark.parametrize("issue", ["wrong_draft", "whole_training", "missing_screen", "scope"])
def test_visual_revision_rejects_invalid_scope_before_provider(visual_revision, issue):

    draft, feedback, classified = visual_revision
    if issue == "wrong_draft":
        feedback.draft_id = uuid4()
    elif issue == "whole_training":
        feedback.screen_number = None
    elif issue == "missing_screen":
        feedback.screen_number = 3
    else:
        classified = interpretation("visual_presentation_improvement", [1, 2])
    model = MagicMock(spec=ChatOpenAI)
    with pytest.raises(ValueError):
        propose_visual_revision(draft, feedback, classified, model)
    model.with_structured_output.assert_not_called()


@pytest.mark.parametrize(
    "proposal",
    [
        {"screen_number": 1, "presentation_type": "comparison", "comparison_groups": [[1], [1]]},
        {"screen_number": 1, "presentation_type": "timeline", "point_indices": [2, 1]},
        {
            "screen_number": 1,
            "presentation_type": "composition",
            "blocks": [
                {"kind": "statistic", "point_indices": [1], "values": ["999%"]},
                {"kind": "explanation", "point_indices": [2]},
            ],
        },
        {"screen_number": 2, "presentation_type": "explanation"},
    ],
)
def test_invalid_visual_revision_never_changes_saved_content(visual_revision, proposal):

    draft, feedback, classified = visual_revision
    before = draft.model_dump()
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.return_value = PresentationPlan.model_validate(
        {"screens": [proposal]}
    )
    with pytest.raises(ValueError):
        propose_visual_revision(draft, feedback, classified, model)
    assert draft.model_dump() == before
    model.with_structured_output.return_value.invoke.assert_called_once()


def test_unsupported_visual_can_return_safe_unchanged_explanation(visual_revision):

    draft, feedback, classified = visual_revision
    feedback.feedback_text = "Use a revenue chart if supported by this content."
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.return_value = PresentationPlan(
        screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
    )
    assert propose_visual_revision(draft, feedback, classified, model) == draft.presentation_plan


def test_visual_revision_provider_failure_propagates_without_mutation(visual_revision):

    draft, feedback, classified = visual_revision
    before = draft.model_dump()
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.side_effect = RuntimeError("Provider failed")
    with pytest.raises(RuntimeError, match="Provider failed"):
        propose_visual_revision(draft, feedback, classified, model)
    assert draft.model_dump() == before
    model.with_structured_output.return_value.invoke.assert_called_once()


@pytest.fixture
def wording_revision(draft):
    """Synthetic source text is returned by a mocked exact-ID store lookup."""
    screen = draft.lesson.screens[1]
    screen.key_teaching_points = ["The recorded mass was 20 kg."]
    draft.presentation_plan.screens[1] = ScreenPresentation(
        screen_number=2,
        presentation_type="composition",
        blocks=[VisualBlock(kind="statistic", point_indices=[1], values=["20 kg"])],
    )
    draft = TrainingDraft.model_validate(draft.model_dump())
    feedback = TrainingFeedback(
        draft_id=draft.draft_id, feedback_text="Make the sentence easier to read.", screen_number=2
    )
    classified = interpretation("wording_improvement", [2])
    store = MagicMock(spec=PGVectorStore)
    store.get_by_ids.return_value = [
        Document(
            page_content=screen.key_teaching_points[0], metadata=screen.citations[0].model_dump()
        )
    ]
    return draft, feedback, classified, store


@pytest.fixture
def wording_model():
    model = MagicMock(spec=ChatOpenAI)
    model.with_structured_output.return_value.invoke.side_effect = [
        AdaptedContent(key_teaching_points=["A mass of 20 kg was recorded."]),
        MeaningReview(
            meaning_preserved=True,
            omitted_facts=[],
            altered_facts=[],
            added_claims=[],
            reason="Same measured mass, with all facts preserved.",
        ),
        GroundingReview(
            points=[
                PointReview(
                    point_id="0",
                    source_conditions=[],
                    missing_conditions=[],
                    evidence_sufficient=True,
                    supported=True,
                    reason="The same mass is explicitly recorded in the source.",
                )
            ]
        ),
    ]
    return model


def test_wording_revision_uses_both_checks_and_preserves_saved_draft(
    wording_revision, wording_model, tmp_path
):
    draft, feedback, classified, store = wording_revision
    saved = save_training_draft(
        draft.lesson,
        draft.presentation_plan,
        draft.training_request,
        str(draft.knowledge_base_id),
        draft_id=str(draft.draft_id),
        directory=tmp_path,
    )
    loaded = load_training_draft(str(saved.draft_id), directory=tmp_path)
    before = loaded.model_dump()
    path = tmp_path / f"{saved.draft_id}.json"
    original_bytes = path.read_bytes()
    lesson, plan = propose_wording_revision(loaded, feedback, classified, store, wording_model)

    assert lesson.screens[1].key_teaching_points == ["A mass of 20 kg was recorded."]
    assert lesson.screens[0] == loaded.lesson.screens[0]
    assert lesson.screens[1].citations == loaded.lesson.screens[1].citations
    assert lesson.screens[1].title == loaded.lesson.screens[1].title
    assert lesson.model_dump(exclude={"screens"}) == loaded.lesson.model_dump(exclude={"screens"})
    assert plan.screens[0] == loaded.presentation_plan.screens[0]
    assert plan.screens[1].presentation_type == "explanation"
    assert loaded.model_dump() == before
    assert path.read_bytes() == original_bytes
    assert load_training_draft(str(saved.draft_id), directory=tmp_path) == saved
    store.get_by_ids.assert_called_once()
    store.similarity_search.assert_not_called()
    assert [call.args[0] for call in wording_model.with_structured_output.call_args_list] == [
        AdaptedContent,
        MeaningReview,
        GroundingReview,
    ]
    messages = wording_model.with_structured_output.return_value.invoke.call_args_list
    proposal_input = json.loads(messages[0].args[0][1][1])
    assert proposal_input["wording_feedback"] == feedback.feedback_text
    assert proposal_input["teaching_points"] == loaded.lesson.screens[1].key_teaching_points
    assert proposal_input["target_audience"] == loaded.lesson.target_audience
    grounding_input = json.loads(messages[2].args[0][1][1])
    assert grounding_input[0]["evidence"][0]["text"] == "The recorded mass was 20 kg."
    # Returned values are isolated from the original in-memory snapshot too.
    lesson.screens[0].citations.clear()
    assert loaded.model_dump() == before


def test_wording_revision_retains_valid_explanation_layout(wording_revision, wording_model):
    draft, feedback, classified, store = wording_revision
    draft.presentation_plan.screens[1] = ScreenPresentation(
        screen_number=2, presentation_type="explanation"
    )
    _, plan = propose_wording_revision(draft, feedback, classified, store, wording_model)
    assert plan == draft.presentation_plan


@pytest.mark.parametrize(
    "issue", ["meaning", "grounding", "missing_condition", "incomplete_review"]
)
def test_failed_wording_verification_rejects_the_revision(wording_revision, wording_model, issue):
    draft, feedback, classified, store = wording_revision
    before = draft.model_dump()
    responses = list(wording_model.with_structured_output.return_value.invoke.side_effect)
    if issue == "meaning":
        responses[1].altered_facts = ["The recorded mass was changed."]
    elif issue == "grounding":
        responses[2].points[0].supported = False
    elif issue == "missing_condition":
        responses[2].points[0].missing_conditions = ["An applicable condition is omitted."]
    else:
        responses[2].points = []
    wording_model.with_structured_output.return_value.invoke.side_effect = responses
    with pytest.raises(ValueError, match="meaning and source-grounding verification"):
        propose_wording_revision(draft, feedback, classified, store, wording_model)
    assert draft.model_dump() == before
    assert wording_model.with_structured_output.return_value.invoke.call_count == (
        2 if issue == "meaning" else 3
    )


@pytest.mark.parametrize("issue", ["missing_chunk", "wrong_version", "empty_text", "no_citations"])
def test_wording_revision_blocks_missing_evidence_before_llm(
    wording_revision, wording_model, issue
):
    draft, feedback, classified, store = wording_revision
    if issue == "missing_chunk":
        store.get_by_ids.return_value = []
    elif issue == "wrong_version":
        store.get_by_ids.return_value[0].metadata["pdf_sha256"] = "b" * 64
    elif issue == "empty_text":
        store.get_by_ids.return_value[0].page_content = " "
    else:
        draft.lesson.screens[1].citations = []
    before = draft.model_dump()
    with pytest.raises(ValueError):
        propose_wording_revision(draft, feedback, classified, store, wording_model)
    wording_model.with_structured_output.assert_not_called()
    assert draft.model_dump() == before


@pytest.mark.parametrize(
    "issue",
    ["mixed", "visual", "unclear", "whole_training", "scope", "wrong_draft", "unknown_screen"],
)
def test_wording_revision_rejects_nonwording_or_invalid_scope(
    wording_revision, wording_model, issue
):
    draft, feedback, classified, store = wording_revision
    if issue == "mixed":
        classified = FeedbackInterpretation(
            classification="multiple_improvements",
            changes=[
                classified.changes[0],
                interpretation("visual_presentation_improvement", [2]).changes[0],
            ],
            clarification_question=None,
        )
    elif issue == "visual":
        classified = interpretation("visual_presentation_improvement", [2])
    elif issue == "unclear":
        classified = FeedbackInterpretation(
            classification="unclear_or_unsupported",
            changes=[],
            clarification_question="What wording?",
        )
    elif issue == "whole_training":
        feedback.screen_number = None
    elif issue == "scope":
        classified = interpretation("wording_improvement", [1])
    elif issue == "wrong_draft":
        feedback.draft_id = uuid4()
    else:
        feedback.screen_number = 3
    with pytest.raises(ValueError):
        propose_wording_revision(draft, feedback, classified, store, wording_model)
    store.get_by_ids.assert_not_called()
    wording_model.with_structured_output.assert_not_called()


def test_unchanged_wording_is_not_mistaken_for_verified_revision(wording_revision, wording_model):
    draft, feedback, classified, store = wording_revision
    wording_model.with_structured_output.return_value.invoke.side_effect = [
        AdaptedContent(key_teaching_points=draft.lesson.screens[1].key_teaching_points)
    ]
    with pytest.raises(ValueError, match="No wording change"):
        propose_wording_revision(draft, feedback, classified, store, wording_model)
    wording_model.with_structured_output.return_value.invoke.assert_called_once()


def test_wording_revision_retains_compatible_numeric_visual(wording_revision, wording_model):
    draft, feedback, classified, store = wording_revision
    responses = list(wording_model.with_structured_output.return_value.invoke.side_effect)
    responses[0] = AdaptedContent(key_teaching_points=["The reported mass was 20 kg."])
    wording_model.with_structured_output.return_value.invoke.side_effect = responses
    lesson, plan = propose_wording_revision(draft, feedback, classified, store, wording_model)
    assert lesson.screens[1].key_teaching_points == ["The reported mass was 20 kg."]
    assert plan == draft.presentation_plan


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_wording_provider_failures_do_not_change_draft(wording_revision, wording_model, stage):
    draft, feedback, classified, store = wording_revision
    before = draft.model_dump()
    responses = list(wording_model.with_structured_output.return_value.invoke.side_effect)
    responses[stage] = OpenAIError("Provider unavailable")
    wording_model.with_structured_output.return_value.invoke.side_effect = responses
    with pytest.raises((OpenAIError, ValueError)):
        propose_wording_revision(draft, feedback, classified, store, wording_model)
    assert draft.model_dump() == before
    assert wording_model.with_structured_output.return_value.invoke.call_count == stage + 1
