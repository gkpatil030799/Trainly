"""Test presentation planning with technical lesson content and mocked model calls."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from trainly.lesson import Lesson, training_plan_to_lesson
from trainly.presentation import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    PresentationPlan,
    ScreenPresentation,
    VisualBlock,
    chart_value,
    comparison_pairs,
    comparison_plot_values,
    numeric_options,
    plan_presentation,
    resolve_screen_presentation,
    takeaway_option,
    visual_options,
)
from trainly.training_design import SlideOutline, SourceCitation, TrainingPlan, TrainingRequest


@pytest.fixture
def lesson():
    citation = SourceCitation(
        source_id="technical-fixture",
        edition="revision-a",
        pdf_sha256="a" * 64,
        chunk_id="technical-fixture:1",
        source_pages=[2],
        section_headings=["Orientation"],
        source_item_refs=["#/texts/1"],
    )
    return Lesson(
        title="Technical fixture orientation",
        target_audience="Technical staff",
        learning_objectives=["Recognize the supplied fixture guidance."],
        screens=[
            SlideOutline(title=title, key_teaching_points=[text], citations=[citation])
            for title, text in [
                ("Overview", "The fixture has a labeled connector."),
                ("Schedule", "Inspect at 09:00 and again at 12:00."),
                ("Sequence", "First inspect the label; then locate the connector."),
                ("Comparison", "Connector A is round; connector B is square."),
            ]
        ],
        status="incomplete",
        evidence_gaps=["No maintenance procedure supplied."],
    )


@pytest.fixture
def model():
    return MagicMock(spec=ChatOpenAI)


def test_one_structured_call_references_screens_without_changing_lesson(lesson, model):
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=index, presentation_type=presentation_type)
            for index, presentation_type in enumerate(["explanation"] * 4, start=1)
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = expected
    before = lesson.model_dump()

    result = plan_presentation(lesson, model)

    assert result == expected
    model.with_structured_output.assert_called_once_with(
        PresentationPlan, method="json_schema", strict=True
    )
    model.with_structured_output.return_value.invoke.assert_called_once()
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    assert messages[0] == ("system", SYSTEM_PROMPT)
    assert json.loads(messages[1][1]) == {
        "prompt_version": PROMPT_VERSION,
        "lesson": before,
        "visual_options": [
            {"screen_number": i, "points": visual_options(screen.key_teaching_points)}
            for i, screen in enumerate(lesson.screens, start=1)
        ],
    }
    assert lesson.model_dump() == before
    assert PresentationPlan.model_validate_json(result.model_dump_json()) == result
    for reference, screen in zip(result.screens, lesson.screens, strict=True):
        assert lesson.screens[reference.screen_number - 1] is screen
        assert set(reference.model_dump()) == {
            "screen_number",
            "presentation_type",
            "point_indices",
            "comparison_groups",
            "shared_point_indices",
            "blocks",
        }


@pytest.mark.parametrize("estimated_duration", [8, None])
def test_original_training_context_is_distinct_from_lesson_estimates(
    lesson, model, estimated_duration
):
    request = TrainingRequest(
        topic="Connector orientation — identification & inspection",
        target_audience=lesson.target_audience,
        duration_minutes=35,
        selected_sources=[
            lesson.screens[0]
            .citations[0]
            .model_dump(include={"source_id", "edition", "pdf_sha256"})
        ],
    )
    lesson.estimated_duration_minutes = estimated_duration
    before_lesson = lesson.model_dump()
    before_request = request.model_dump()
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=i, presentation_type="explanation")
            for i in range(1, len(lesson.screens) + 1)
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = expected

    result = plan_presentation(lesson, model, training_request=request)

    model.with_structured_output.return_value.invoke.assert_called_once()
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    payload = json.loads(messages[1][1])
    assert payload["training_context"] == {
        "topic": request.topic,
        "requested_duration_minutes": 35,
    }
    assert request.topic != lesson.title
    assert payload["lesson"] == before_lesson
    assert payload["lesson"]["estimated_duration_minutes"] == estimated_duration
    assert payload["visual_options"] == [
        {"screen_number": i, "points": visual_options(screen.key_teaching_points)}
        for i, screen in enumerate(lesson.screens, start=1)
    ]
    assert "user's target, not the lesson's estimated duration" in messages[0][1]
    assert lesson.model_dump() == before_lesson
    assert request.model_dump() == before_request
    assert result == expected


@pytest.mark.parametrize("with_training_request", [False, True])
def test_context_aware_planning_instructions_reach_model(lesson, model, with_training_request):
    """Verify prompt delivery, not the model's choice of suitable visuals."""
    request = (
        TrainingRequest(
            topic="Connector orientation",
            target_audience=lesson.target_audience,
            duration_minutes=15,
            selected_sources=lesson.screens[0].citations,
        )
        if with_training_request
        else None
    )
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=i, presentation_type="explanation")
            for i in range(1, len(lesson.screens) + 1)
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = expected
    before = lesson.model_dump()

    result = plan_presentation(lesson, model, training_request=request)

    model.with_structured_output.return_value.invoke.assert_called_once()
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    prompt = " ".join(messages[0][1].split())
    for guidance in (
        "identify its teaching goal from lesson.learning_objectives",
        "Use lesson.target_audience and its stated knowledge level",
        "Use training_context.topic, when available, to guide relevant emphasis",
        "Use training_context.requested_duration_minutes to guide presentation density",
        "not to generate new screens, omit content or change lesson timing",
        "If training_context is absent, use supplied lesson context without guessing",
        "Choose visuals from explicit information relationships, not PDF categories",
        "Prefer meaningful visual communication over repetitive text cards",
        "only when supported by the verified content and offered visual_options",
        "Use explanation when visuals provide no learning benefit; do not force variety",
        "Keep original teaching points and citations unchanged",
    ):
        assert guidance in prompt
    payload = json.loads(messages[1][1])
    assert ("training_context" in payload) == with_training_request
    assert payload["lesson"] == before
    assert lesson.model_dump() == before
    assert result == expected


def test_context_guidance_preserves_existing_visual_safety_instructions():
    prompt = " ".join(SYSTEM_PROMPT.split())
    for constraint in (
        "Do not add, remove, combine or rewrite screens",
        "Do not invent chronology, procedural order, alternatives or causal relationships",
        "Consider all teaching points and their conditions, exceptions and qualifications",
        "Preserve complete original teaching content once per point",
        "If a type would require unsupported information, choose explanation instead",
        "do not generate teaching text or citations",
        "Never generate a number, period, unit, percentage change or new factual label",
        "Use only the offered options for that point",
        "Copy each label verbatim from that value's context",
        "Keep important warnings visible with explanation",
    ):
        assert constraint in prompt


@pytest.mark.parametrize(
    "title,points",
    [
        (
            "Steps 7–8 — Inspect and validate the fixture",
            [
                "Step 7: Connect the fixture to its labeled port.",
                "Inspect the connection; use settings supported by the fixture model.",
                "Step 8: Investigate failed checks before declaring the fixture ready.",
            ],
        ),
        (
            "Fixture validation guidance",
            [
                "Check the label matches the connector.",
                "The sample readings are illustrative, not universal acceptance limits.",
                "Review discrepancies before presenting the fixture as ready.",
            ],
        ),
    ],
)
def test_process_guardrails_reach_planner_without_rewriting_risky_screens(
    lesson, model, title, points
):
    """Check prompt delivery and preservation, not a mocked model's semantic judgment."""
    lesson.screens = [lesson.screens[0].model_copy(deep=True)]
    lesson.screens[0].title = title
    lesson.screens[0].key_teaching_points = points
    before = lesson.model_dump()
    model.with_structured_output.return_value.invoke.return_value = PresentationPlan(
        screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
    )

    plan_presentation(lesson, model)

    model.with_structured_output.return_value.invoke.assert_called_once()
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    prompt = messages[0][1]
    assert "each complete point must represent one distinct action" in prompt
    assert "meaningful sequence" in prompt
    assert "renderer automatically labels points Step 1–N" in prompt
    assert "conflict with instructional step numbers already in the title or points" in prompt
    assert "Prefer explanation for mixed procedural guidance, validation checks" in prompt
    assert json.loads(messages[1][1])["lesson"] == before
    assert lesson.model_dump() == before


@pytest.mark.parametrize("references", [[1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 2, 4], [2, 1, 3, 4]])
def test_missing_extra_duplicate_or_reordered_screens_are_rejected(lesson, model, references):
    model.with_structured_output.return_value.invoke.return_value = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=number, presentation_type="explanation")
            for number in references
        ]
    )

    with pytest.raises(ValueError, match="every lesson screen once, in order"):
        plan_presentation(lesson, model)
    model.with_structured_output.return_value.invoke.assert_called_once()


@pytest.mark.parametrize(
    "change",
    [
        {"screen_number": 0},
        {"screen_number": True},
        {"screen_number": "1"},
        {"presentation_type": "quiz"},
        {"teaching_content": "Unapproved rewrite"},
        {"citations": []},
    ],
)
def test_screen_schema_rejects_invalid_types_and_content_fields(change):
    with pytest.raises(ValidationError):
        ScreenPresentation.model_validate(
            {"screen_number": 1, "presentation_type": "explanation", **change}
        )


def test_empty_presentation_plan_is_rejected():
    with pytest.raises(ValidationError):
        PresentationPlan(screens=[])


@pytest.mark.parametrize("response", [None, {}, "not structured output"])
def test_unvalidated_model_output_is_rejected(lesson, model, response):
    model.with_structured_output.return_value.invoke.return_value = response
    with pytest.raises(ValueError, match="validated PresentationPlan"):
        plan_presentation(lesson, model)
    model.with_structured_output.return_value.invoke.assert_called_once()


def test_provider_failure_propagates_without_custom_retry(lesson, model):
    model.with_structured_output.return_value.invoke.side_effect = RuntimeError("Provider failure")
    with pytest.raises(RuntimeError, match="Provider failure"):
        plan_presentation(lesson, model)
    model.with_structured_output.return_value.invoke.assert_called_once()


@pytest.mark.parametrize(
    "kind,indices,groups,shared,count,valid",
    [
        ("timeline", [1, 2], [], [], 2, True),
        ("step_by_step_process", [1, 2], [], [], 2, True),
        ("comparison", [], [[1], [2]], [], 2, True),
        ("comparison", [], [[1], [3]], [2], 3, True),
        ("timeline", [], [], [], 2, False),
        ("timeline", [2, 1], [], [], 2, False),
        ("timeline", [1, 1], [], [], 2, False),
        ("timeline", [1, 3], [], [], 2, False),
        ("timeline", [1], [], [], 1, False),
        ("step_by_step_process", [1], [], [], 2, False),
        ("step_by_step_process", [2, 1], [], [], 2, False),
        ("comparison", [], [[1], [2]], [2], 3, False),
        ("comparison", [], [[1]], [2], 2, False),
        ("comparison", [], [[1], []], [2], 2, False),
        ("comparison", [], [[1], [3]], [], 3, False),
        ("comparison", [], [[1], [2]], [4, 3], 4, False),
        ("comparison", [], [[2, 1], [3]], [], 3, False),
        ("comparison", [1, 2], [[1], [2]], [], 2, False),
    ],
)
def test_complete_structures_or_explanation_fallback(kind, indices, groups, shared, count, valid):
    reference = ScreenPresentation(
        screen_number=1,
        presentation_type=kind,
        point_indices=indices,
        comparison_groups=groups,
        shared_point_indices=shared,
    )
    before = reference.model_dump()
    result = resolve_screen_presentation(reference, 1, count)
    assert result.presentation_type == (kind if valid else "explanation")
    if valid:
        assert result == reference
    else:
        assert result.point_indices == result.comparison_groups == result.shared_point_indices == []
    assert reference.model_dump() == before


def test_existing_plans_load_but_do_not_invent_specialized_structures():
    plan = PresentationPlan.model_validate_json(
        '{"screens":[{"screen_number":1,"presentation_type":"timeline"}]}'
    )
    assert resolve_screen_presentation(plan.screens[0], 1, 2).presentation_type == "explanation"
    assert resolve_screen_presentation(None, 1, 2).presentation_type == "explanation"


def test_same_planning_call_returns_valid_groups_and_order_without_content_changes(lesson, model):
    lesson.screens = [lesson.screens[0].model_copy(deep=True) for _ in range(3)]
    lesson.screens[0].key_teaching_points = [
        "At 09:00 inspect the label.",
        "At 12:00 inspect the connector.",
    ]
    lesson.screens[1].key_teaching_points = [
        "First disconnect the fixture.",
        "Then inspect its label.",
    ]
    lesson.screens[2].key_teaching_points = [
        "Connector A is round.",
        "Connector B is square.",
        "Keep both dry.",
    ]
    before = lesson.model_dump()
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type="timeline", point_indices=[1, 2]),
            ScreenPresentation(
                screen_number=2, presentation_type="step_by_step_process", point_indices=[1, 2]
            ),
            ScreenPresentation(
                screen_number=3,
                presentation_type="comparison",
                comparison_groups=[[1], [2]],
                shared_point_indices=[3],
            ),
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = expected
    assert plan_presentation(lesson, model) == expected
    model.with_structured_output.return_value.invoke.assert_called_once()
    assert lesson.model_dump() == before


def test_incomplete_ai_layout_falls_back_without_retry_or_content_loss(lesson, model):
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=i, presentation_type="timeline", point_indices=[2])
            for i in range(1, 5)
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = expected
    before = lesson.model_dump()
    result = plan_presentation(lesson, model)
    assert all(screen.presentation_type == "explanation" for screen in result.screens)
    model.with_structured_output.return_value.invoke.assert_called_once()
    assert lesson.model_dump() == before


def test_saved_compositions_preserve_content_metadata_and_citations(model):
    examples = json.loads(Path("tests/fixtures/slide_composition_examples.json").read_text())[
        "cases"
    ]
    for example in examples:
        lesson = Lesson.model_validate(example["lesson"])
        expected = PresentationPlan.model_validate(example["presentation_plan"])
        before = lesson.model_dump()
        model.with_structured_output.return_value.invoke.return_value = expected
        assert plan_presentation(lesson, model) == expected
        assert lesson.model_dump() == before
        assert PresentationPlan.model_validate_json(expected.model_dump_json()) == expected


def test_three_financial_comparisons_can_share_one_point(model):
    case = json.loads(Path("tests/fixtures/slide_composition_examples.json").read_text())["cases"][
        0
    ]
    lesson = Lesson.model_validate(case["lesson"])
    plan = PresentationPlan.model_validate(case["presentation_plan"])
    pairs = comparison_pairs(lesson.screens[0].key_teaching_points[1])
    assert len(pairs) == 3
    plan.screens[0].blocks[1:2] = [
        VisualBlock(kind="bar_comparison", point_indices=[2], values=pair) for pair in pairs
    ]
    before = lesson.model_dump()
    model.with_structured_output.return_value.invoke.return_value = plan

    result = plan_presentation(lesson, model)

    assert result == plan
    assert [block.values for block in result.screens[0].blocks[1:4]] == pairs
    assert lesson.model_dump() == before
    model.with_structured_output.return_value.invoke.assert_called_once()
    prompt = model.with_structured_output.return_value.invoke.call_args.args[0][0][1]
    assert "Only consecutive numeric blocks" in prompt
    assert "Select distinct offered values across the group" in prompt
    assert "Each comparison still uses one offered pair" in prompt


@pytest.mark.parametrize("kind", ["statistic", "value_comparison", "bar_comparison"])
def test_numeric_group_can_mix_different_technical_measurements(kind):
    point = "Latency was 25 ms in 2026 vs 30 ms in 2025; throughput was 40 rows in 2026."
    reference = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[
            VisualBlock(kind=kind, point_indices=[1], values=["25 ms in 2026", "30 ms in 2025"]),
            VisualBlock(kind="statistic", point_indices=[1], values=["40 rows in 2026"]),
            VisualBlock(kind="explanation", point_indices=[2]),
        ],
    )
    points = [point, "Keep the original technical qualification."]
    before = reference.model_dump()

    result = resolve_screen_presentation(reference, 1, 2, points)

    assert result == reference
    assert reference.model_dump() == before


@pytest.mark.parametrize(
    "selections",
    [
        [["25 ms in 2026"], ["25 ms in 2026"]],
        [["30 rows in 2026"], ["25 ms in 2026"]],
        [["25 ms in 2026", "30 rows in 2026"], ["30 rows in 2026"]],
        [["25 ms in 2026"], ["99 rows in 2026"]],
    ],
)
@pytest.mark.parametrize("labels", [[], ["Unsupported label"]])
def test_repeated_numeric_blocks_reject_duplicate_reordered_or_unsupported_values(
    selections, labels
):
    point = "Latency was 25 ms in 2026, throughput was 30 rows in 2026."
    reference = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[
            VisualBlock(kind="statistic", point_indices=[1], values=v, labels=labels)
            for v in selections
        ],
    )

    assert resolve_screen_presentation(reference, 1, 1, [point]).presentation_type == "explanation"


@pytest.mark.parametrize("kind", ["explanation", "takeaway"])
def test_numeric_reference_exception_does_not_allow_repeated_nonnumeric_content(kind):
    point = "Latency was 25 ms in 2026, throughput was 30 rows in 2026."
    reference = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[
            VisualBlock(
                kind=kind, point_indices=[1], takeaway=point if kind == "takeaway" else None
            ),
            VisualBlock(kind="statistic", point_indices=[1], values=["25 ms in 2026"]),
        ],
    )

    assert resolve_screen_presentation(reference, 1, 1, [point]).presentation_type == "explanation"


@pytest.mark.parametrize(
    "references",
    [
        [(1, "25 ms in 2026"), (1, "30 rows in 2026")],
        [(1, "25 ms in 2026"), (2, "50 rows in 2026"), (1, "30 rows in 2026")],
        [(2, "50 rows in 2026"), (1, "25 ms in 2026")],
        [(2, "50 rows in 2026")],
    ],
)
@pytest.mark.parametrize("labels", [[], ["Unsupported label"]])
def test_numeric_groups_still_require_complete_original_point_order(references, labels):
    points = [
        "Latency was 25 ms in 2026, throughput was 30 rows in 2026.",
        "Output was 50 rows in 2026.",
    ]
    reference = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[
            VisualBlock(
                kind="statistic",
                point_indices=[index],
                values=[value],
                labels=labels,
            )
            for index, value in references
        ],
    )

    assert resolve_screen_presentation(reference, 1, 2, points).presentation_type == "explanation"


@pytest.mark.parametrize(
    "point, first_kind, first_values, second_values",
    [
        (
            "Latency was 25 ms in 2026, throughput was 30 rows in 2026, "
            "output was 40 rows in 2026.",
            "bar_comparison",
            ["25 ms in 2026", "30 rows in 2026"],
            ["40 rows in 2026"],
        ),
        (
            "Latency was 25 ms in 2026 vs 30 ms in 2025 only during calibration.",
            "statistic",
            ["25 ms in 2026"],
            ["30 ms in 2025"],
        ),
    ],
)
def test_numeric_groups_keep_relationship_and_qualification_safeguards(
    point, first_kind, first_values, second_values
):
    reference = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[
            VisualBlock(kind=first_kind, point_indices=[1], values=first_values),
            VisualBlock(kind="statistic", point_indices=[1], values=second_values),
        ],
    )
    assert resolve_screen_presentation(reference, 1, 1, [point]).presentation_type == "explanation"


@pytest.mark.parametrize(
    "values",
    [
        ["$99 million (2026)"],  # invented amount
        ["$12 billion (2026)"],  # changed scale
        ["$12 million (2025)"],  # reassigned period
        ["12% growth"],  # unsupported calculation
        ["$12 million (2026)", "$12 million (2026)"],
        ["$10 million (2025)", "$12 million (2026)"],  # reordered comparison
    ],
)
def test_invalid_values_fall_back_to_complete_explanation(values):
    points = ["Output was $12 million (2026) vs $10 million (2025)."]
    plan = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[VisualBlock(kind="statistic", point_indices=[1], values=values)],
    )
    assert resolve_screen_presentation(plan, 1, 1, points).presentation_type == "explanation"


@pytest.mark.parametrize("indices", [[1], [2, 1], [1, 1, 2], [1, 3]])
def test_composition_requires_complete_ordered_point_mapping(indices):
    plan = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[VisualBlock(kind="explanation", point_indices=indices)],
    )
    points = ["Original first point.", "Original second point."]
    assert resolve_screen_presentation(plan, 1, 2, points).presentation_type == "explanation"


@pytest.mark.parametrize(
    "point",
    [
        "Management expects output of 12 million (2026).",
        "The target is 12 million (2026).",
        "For example, output is 12 million (2026).",
        "If demand holds, output is 12 million (2026).",
        "Output was not 12 million (2026).",
        "Output was 12 million in 2026, excluding returned items.",
        "Output was 12 million during 2026.",  # ambiguous period attachment
        "Output was 12 million in Q1.",
        "Output was 12 million users.",  # incomplete compound unit
        "Output was 12 million (2026), allocation was 7 million users vs 5 million (2025).",
    ],
)
def test_uncertain_or_unbound_quantities_are_not_statistic_options(point):
    assert numeric_options(point) == []


@pytest.mark.parametrize(
    "point",
    [
        "Output was $12 million (2026) vs €10 million (2025).",
        "Output was 12 million (2026) vs 10 billion (2025).",
        "Output was 12 million (2026) and 10 million (2025).",
        "Output was 12 million (2026) vs input of 10 million (2025).",
        "Output was 12 million (2026) vs 10 million (2026).",
    ],
)
def test_comparisons_require_same_measure_unit_currency_and_distinct_explicit_periods(point):
    assert comparison_pairs(point) == []


def test_signed_values_and_qualifications_are_retained():
    point = "Cash used was $(12) million (2026) vs $(10) million (2025)."
    assert comparison_pairs(point) == [["$(12) million (2026)", "$(10) million (2025)"]]
    assert numeric_options(point)[0]["amount"] == "$(12)"
    assert numeric_options("Latency was 25 ms in 2026.")[0]["unit"] == "ms"
    qualified = "Choose the simpler model; only when its grain meets the reporting need."
    assert takeaway_option(qualified) == qualified


def test_visuals_are_revalidated_after_adaptation_and_need_current_content():
    original = ["Output was 12 million (2026) vs 10 million (2025)."]
    plan = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[
            VisualBlock(
                kind="value_comparison",
                point_indices=[1],
                values=["12 million (2026)", "10 million (2025)"],
            )
        ],
    )
    assert resolve_screen_presentation(plan, 1, 1, original) == plan
    assert resolve_screen_presentation(plan, 1, 1).presentation_type == "explanation"
    changed = ["Output was 12 million units in 2026, compared with 10 million in 2025."]
    assert resolve_screen_presentation(plan, 1, 1, changed).presentation_type == "explanation"


def test_takeaway_cannot_omit_known_qualification_or_add_content():
    point = "Use the simpler model; only when the requirements allow it."
    plan = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[VisualBlock(kind="takeaway", point_indices=[1], takeaway="Use the simpler model")],
    )
    assert resolve_screen_presentation(plan, 1, 1, [point]).presentation_type == "explanation"


def test_visual_schema_forbids_generated_markup_and_zero_based_references():
    with pytest.raises(ValidationError):
        VisualBlock(kind="statistic", point_indices=[0])
    with pytest.raises(ValidationError):
        VisualBlock.model_validate({"kind": "takeaway", "point_indices": [1], "html": "<b>X</b>"})


def test_ambiguous_duplicate_measure_strings_are_not_offered():
    assert numeric_options("Input was 12 rows; output was 12 rows.") == []


def test_legacy_layout_cannot_silently_ignore_composition_blocks():
    plan = ScreenPresentation(
        screen_number=1,
        presentation_type="timeline",
        point_indices=[1, 2],
        blocks=[VisualBlock(kind="explanation", point_indices=[1, 2])],
    )
    assert resolve_screen_presentation(plan, 1, 2).presentation_type == "explanation"


@pytest.mark.parametrize("kind", ["statistic", "value_comparison", "bar_comparison"])
def test_short_labels_are_bound_to_selected_source_context(lesson, model, kind):
    lesson.screens = lesson.screens[:1]
    points = ["The measurement shows latency was 25 ms in 2026 vs 30 ms in 2025."]
    lesson.screens[0].key_teaching_points = points
    before = lesson.model_dump()
    block = VisualBlock(
        kind=kind,
        point_indices=[1],
        values=["25 ms in 2026", "30 ms in 2025"],
        labels=["latency", "latency"],
    )
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type="composition", blocks=[block])
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = expected
    assert plan_presentation(lesson, model) == expected
    model.with_structured_output.return_value.invoke.assert_called_once()
    prompt = model.with_structured_output.return_value.invoke.call_args.args[0][0][1]
    assert "bar_comparison" in prompt and "Copy each label verbatim" in prompt
    assert "prefer one concise label per selected value" in prompt
    assert "naming the actual measure" in prompt
    assert "Keep essential scope and qualifiers" in prompt
    assert "Never guess a label" in prompt
    assert lesson.model_dump() == before


@pytest.mark.parametrize(
    "case_id, labels_by_block",
    [
        ("income_statement", {1: ["total revenue", "operating income", "net income"]}),
        (
            "revenue_comparison",
            {0: ["Azure", "Azure"], 1: ["Microsoft Cloud revenue", "Microsoft Cloud revenue"]},
        ),
        (
            "cash_flow",
            {
                0: ["net cash from operations", "net cash from operations"],
                1: ["net cash used in investing"],
                2: ["net cash used in financing"],
            },
        ),
    ],
)
def test_saved_financial_labels_preserve_layout_and_verified_content(
    model, case_id, labels_by_block
):
    cases = json.loads(Path("tests/fixtures/slide_composition_examples.json").read_text())["cases"]
    case = next(case for case in cases if case["case_id"] == case_id)
    lesson = Lesson.model_validate(case["lesson"])
    original = PresentationPlan.model_validate(case["presentation_plan"])
    labelled = original.model_copy(deep=True)
    for index, labels in labels_by_block.items():
        labelled.screens[0].blocks[index].labels = labels
    before = lesson.model_dump()
    model.with_structured_output.return_value.invoke.return_value = labelled

    result = plan_presentation(lesson, model)

    assert result == labelled
    assert lesson.model_dump() == before
    without_labels = result.model_copy(deep=True)
    for block in without_labels.screens[0].blocks:
        block.labels = []
    assert without_labels == original
    model.with_structured_output.return_value.invoke.assert_called_once()


@pytest.mark.parametrize(
    "labels",
    [
        ["operating income", "operating income", "net income"],
        ["total revenue growth", "operating income", "net income"],
        ["total revenue"],
    ],
)
def test_saved_financial_statistic_discards_unsupported_labels(labels):
    case = json.loads(Path("tests/fixtures/slide_composition_examples.json").read_text())["cases"][
        0
    ]
    lesson = Lesson.model_validate(case["lesson"])
    reference = PresentationPlan.model_validate(case["presentation_plan"]).screens[0]
    reference.blocks[1].labels = labels
    points = lesson.screens[0].key_teaching_points
    before = reference.model_dump()

    result = resolve_screen_presentation(reference, 1, len(points), points)

    expected = reference.model_copy(deep=True)
    expected.blocks[1].labels = []
    assert result == expected
    assert reference.model_dump() == before


@pytest.mark.parametrize(
    "labels",
    [
        ["throughput", "throughput"],  # not the selected measure
        ["latency"],  # incomplete mapping
        ["latency", "measurement shows latency"],  # conflicting chart titles
        ["tency", "tency"],  # fragment of a word
        ["25", "30"],  # not a meaningful label
        ["latency improved", "latency improved"],  # invented conclusion
    ],
)
def test_invalid_chart_labels_use_defaults_without_rejecting_composition(labels):
    point = "The measurement shows latency was 25 ms in 2026 vs 30 ms in 2025."
    plan = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[
            VisualBlock(
                kind="bar_comparison",
                point_indices=[1],
                values=["25 ms in 2026", "30 ms in 2025"],
                labels=labels,
            )
        ],
    )
    before = plan.model_dump()
    result = resolve_screen_presentation(plan, 1, 1, [point])
    expected = plan.model_copy(deep=True)
    expected.blocks[0].labels = []
    assert result == expected
    assert plan.model_dump() == before


@pytest.mark.parametrize("kind", ["statistic", "value_comparison", "bar_comparison"])
def test_planning_uses_default_labels_and_preserves_lesson(lesson, model, kind):
    lesson.screens = lesson.screens[:1]
    lesson.screens[0].key_teaching_points = ["Latency was 25 ms in 2026 vs 30 ms in 2025."]
    raw = PresentationPlan(
        screens=[
            ScreenPresentation(
                screen_number=1,
                presentation_type="composition",
                blocks=[
                    VisualBlock(
                        kind=kind,
                        point_indices=[1],
                        values=["25 ms in 2026", "30 ms in 2025"],
                        labels=["Unsupported label"],
                    )
                ],
            )
        ]
    )
    before = lesson.model_dump()
    raw_before = raw.model_dump()
    model.with_structured_output.return_value.invoke.return_value = raw

    result = plan_presentation(lesson, model)

    expected = raw.model_copy(deep=True)
    expected.screens[0].blocks[0].labels = []
    assert result == expected
    assert lesson.model_dump() == before
    assert raw.model_dump() == raw_before
    model.with_structured_output.return_value.invoke.assert_called_once()


@pytest.mark.parametrize(
    "point,values",
    [
        ("Output was 12 ms in 2026 vs 10 kg in 2025.", ["12 ms in 2026", "10 kg in 2025"]),
        ("Output was 12 ms in 2026 vs 10 ms in 2026.", ["12 ms in 2026", "10 ms in 2026"]),
        (
            "Output was $12 million (2026) vs €10 million (2025).",
            ["$12 million (2026)", "€10 million (2025)"],
        ),
        ("Output was 12 ms in 2026 vs 10 ms in 2025.", ["13 ms in 2026", "10 ms in 2025"]),
        ("Output was 9,2,3 ms in 2026 vs 10 ms in 2025.", ["9,2,3 ms in 2026", "10 ms in 2025"]),
    ],
)
@pytest.mark.parametrize("labels", [[], ["Unsupported label"]])
def test_bar_charts_reuse_exact_comparison_safeguards(point, values, labels):
    plan = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[
            VisualBlock(kind="bar_comparison", point_indices=[1], values=values, labels=labels)
        ],
    )
    assert resolve_screen_presentation(plan, 1, 1, [point]).presentation_type == "explanation"


@pytest.mark.parametrize(
    "text,expected", [("$1,234.50", 1234.5), ("$(12)", -12), ("-25", -25), ("€0.5", 0.5), ("0", 0)]
)
def test_chart_numbers_preserve_source_sign_and_scale(text, expected):
    assert chart_value(text) == expected


@pytest.mark.parametrize("text", ["NaN", "Infinity", "1,2", "(12", "12)", "9007199254740992"])
def test_unsupported_chart_numbers_are_rejected(text):
    with pytest.raises(ValueError):
        chart_value(text)


@pytest.mark.parametrize("sign", ["-$", "−$", "+$", "$ "])
def test_unsupported_sign_or_currency_notation_is_not_partially_extracted(sign):
    point = f"Output was {sign}12 million (2026) vs {sign}10 million (2025)."
    assert numeric_options(point) == []


def test_labels_do_not_migrate_to_an_unrelated_measure():
    point = "Latency was 25 ms in 2026, throughput was 30 rows in 2026."
    plan = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[
            VisualBlock(
                kind="statistic", point_indices=[1], values=["25 ms in 2026"], labels=["throughput"]
            )
        ],
    )
    result = resolve_screen_presentation(plan, 1, 1, [point])
    assert result.presentation_type == "composition"
    assert result.blocks[0].labels == []
    assert result.blocks[0].values == ["25 ms in 2026"]


@pytest.mark.parametrize("case_index", [0, 1, 2, 3, 4])
def test_proposed_comparison_is_independent_of_numeric_options(case_index, monkeypatch):
    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][case_index]
    block = VisualBlock.model_validate(case["block"])
    points = case["screen"]["key_teaching_points"]
    point = points[block.point_indices[0] - 1]
    assert comparison_pairs(point) == []
    blocks = [VisualBlock(kind="explanation", point_indices=[i]) for i in range(1, len(points) + 1)]
    blocks[block.point_indices[0] - 1] = block
    reference = ScreenPresentation(screen_number=1, presentation_type="composition", blocks=blocks)
    before = reference.model_dump()
    monkeypatch.setattr(
        "trainly.presentation.numeric_options",
        MagicMock(side_effect=AssertionError("New comparison validation must be independent")),
    )

    result = resolve_screen_presentation(reference, 1, len(points), points)

    assert result == reference
    assert reference.model_dump() == before
    options = comparison_plot_values(point, result.blocks[block.point_indices[0] - 1])
    assert [option["amount"] for option in options] == block.values
    assert [option["period"] for option in options] == block.comparison.periods


@pytest.mark.parametrize("case_index", [0, 1, 2, 3, 4])
def test_existing_planning_call_can_propose_comparison_without_offered_pair(
    lesson, model, case_index
):
    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][case_index]
    lesson.screens = [SlideOutline.model_validate(case["screen"])]
    points = lesson.screens[0].key_teaching_points
    block = VisualBlock.model_validate(case["block"])
    blocks = [VisualBlock(kind="explanation", point_indices=[i]) for i in range(1, len(points) + 1)]
    blocks[block.point_indices[0] - 1] = block
    response = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type="composition", blocks=blocks)
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = response
    before = lesson.model_dump()

    result = plan_presentation(lesson, model)

    assert result == response
    invocation = model.with_structured_output.return_value.invoke
    invocation.assert_called_once()
    payload = json.loads(invocation.call_args.args[0][1][1])
    assert (
        payload["visual_options"][0]["points"][block.point_indices[0] - 1]["comparison_pairs"] == []
    )
    assert "even when visual_options offers no pair" in invocation.call_args.args[0][0][1]
    assert lesson.model_dump() == before


@pytest.mark.parametrize(
    "changes",
    [
        {"values": ["$127,578", "$102,346"]},
        {"values": ["$(127,577)", "$102,346"]},
        {"values": ["$102,346", "$127,577"]},
        {"values": ["$127,577", "€102,346"]},
        {"measure": "operating income"},
        {"unit": "billion"},
        {"periods": ["Q3 2025", "Q3 2026"]},
        {"periods": ["Q3 2026", "Q3 2024"]},
        {"periods": ["Q3 2026", "Q3 2026"]},
        {"periods": ["2026", "Q3 2025"]},
        {"periods": ["Q3 2026"]},
        {"supporting_text": "revenues were $127,577 million"},
    ],
)
def test_proposed_comparison_rejects_incorrect_associations(changes):
    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][0]
    data = case["block"]
    if "values" in changes:
        data.update(changes)
    else:
        data["comparison"].update(changes)
    reference = ScreenPresentation(
        screen_number=1, presentation_type="composition", blocks=[VisualBlock.model_validate(data)]
    )
    point = case["screen"]["key_teaching_points"][1]
    reference.blocks[0].point_indices = [1]

    assert resolve_screen_presentation(reference, 1, 1, [point]).presentation_type == "explanation"


@pytest.mark.parametrize(
    "point",
    [
        "In 2026, latency was 25 ms, compared with throughput of 30 ms in 2025.",
        "In 2026, latency was 25 ms, compared with 30 seconds in 2025.",
        "In 2026, latency was 25 ms, compared with 30 ms in 2025, excluding setup time.",
        "In 2026, latency may have been 25 ms, compared with 30 ms in 2025.",
        "Latency observations: 25 ms in 2026; throughput: 30 ms in 2025.",
    ],
)
def test_numbers_appearing_in_evidence_do_not_establish_a_comparison(point):
    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][1]
    data = case["block"]
    data["comparison"]["supporting_text"] = point
    reference = ScreenPresentation(
        screen_number=1, presentation_type="composition", blocks=[VisualBlock.model_validate(data)]
    )
    assert resolve_screen_presentation(reference, 1, 1, [point]).presentation_type == "explanation"


@pytest.mark.parametrize("kind", ["statistic", "value_comparison", "explanation", "takeaway"])
def test_explicit_comparison_cannot_be_ignored_by_another_block_kind(kind):
    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][1]
    block = VisualBlock.model_validate(case["block"])
    block.kind = kind
    reference = ScreenPresentation(screen_number=1, presentation_type="composition", blocks=[block])
    assert (
        resolve_screen_presentation(
            reference, 1, 1, case["screen"]["key_teaching_points"]
        ).presentation_type
        == "explanation"
    )


@pytest.mark.parametrize("duplicate", [True, False])
def test_proposed_comparison_keeps_coverage_and_duplicate_guards(duplicate):
    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][1]
    block = VisualBlock.model_validate(case["block"])
    blocks = [block, block.model_copy(deep=True)] if duplicate else [block]
    points = case["screen"]["key_teaching_points"]
    if not duplicate:
        points.append("Keep the original separate technical qualification.")
    reference = ScreenPresentation(screen_number=1, presentation_type="composition", blocks=blocks)
    assert (
        resolve_screen_presentation(reference, 1, len(points), points).presentation_type
        == "explanation"
    )


def test_saved_process_checks_cannot_become_an_unsupported_numeric_visual(model):
    case = json.loads(
        Path("tests/fixtures/dimensional_modeling_learning_experience_cases.json").read_text()
    )["cases"][3]
    lesson = training_plan_to_lesson(
        TrainingPlan.model_validate(case["input_training_plan"]), case["request"]["target_audience"]
    )
    lesson.screens = [lesson.screens[4]]
    before = lesson.model_dump()
    model.with_structured_output.return_value.invoke.return_value = PresentationPlan(
        screens=[
            ScreenPresentation(
                screen_number=1,
                presentation_type="composition",
                blocks=[
                    VisualBlock(kind="explanation", point_indices=[1, 2]),
                    VisualBlock(
                        kind="bar_comparison", point_indices=[3], values=["6 units", "110 units"]
                    ),
                    VisualBlock(kind="explanation", point_indices=[4, 5]),
                ],
            )
        ]
    )
    result = plan_presentation(lesson, model)
    assert result.screens[0].presentation_type == "explanation"
    assert lesson.model_dump() == before


@pytest.mark.parametrize("case_index", [2, 3, 4])
@pytest.mark.parametrize(
    "field,value",
    [
        ("values", ["26", "30"]),
        ("values", ["-25", "30"]),
        ("values", ["$25", "€30"]),
        ("measure", "unrelated measure"),
        ("unit", "kg"),
        ("periods", ["2025", "2026"]),
        ("periods", ["2026", "2024"]),
        ("supporting_text", "A shorter supporting excerpt."),
    ],
)
def test_flexible_comparisons_keep_exact_value_unit_measure_period_binding(
    case_index, field, value
):
    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][case_index]
    block = VisualBlock.model_validate(case["block"])
    if field == "values":
        block.values = value
    else:
        setattr(block.comparison, field, value)
    block.point_indices = [1]
    point = case["screen"]["key_teaching_points"][case["block"]["point_indices"][0] - 1]
    plan = ScreenPresentation(screen_number=1, presentation_type="composition", blocks=[block])
    assert resolve_screen_presentation(plan, 1, 1, [point]).presentation_type == "explanation"


@pytest.mark.parametrize("unit", ["B", "mg/L", "%", "°C"])
def test_proposed_units_are_copied_without_conversion_and_need_no_whitelist(unit):
    point = f"For 2026, output was 25{unit}, versus 30{unit} in 2025."
    block = VisualBlock(
        kind="bar_comparison",
        point_indices=[1],
        values=["25", "30"],
        comparison={
            "measure": "output",
            "unit": unit,
            "periods": ["2026", "2025"],
            "supporting_text": point,
        },
    )
    assert comparison_pairs(point) == []
    plan = ScreenPresentation(screen_number=1, presentation_type="composition", blocks=[block])
    assert resolve_screen_presentation(plan, 1, 1, [point]).presentation_type == "composition"
    assert [v["unit"] for v in comparison_plot_values(point, block)] == [unit, unit]


@pytest.mark.parametrize(
    "point",
    [
        "For 2026, concentration was 25 mg/L; throughput was 30 mg/L in 2025.",
        "For 2026, concentration was 25 mg/L (compared with 30 kg in 2025).",
        "For 2026, concentration was 25 mg/L (compared with 30 mg/L in 2025), excluding samples.",
        "For 2026, concentration was 25 mg/L (compared with 30 mg/L in 2025). "
        "Values exclude samples.",
        "For 2026, concentration may be 25 mg/L (compared with 30 mg/L in 2025).",
    ],
)
def test_flexible_comparison_does_not_ignore_conditions_or_combine_unrelated_numbers(point):
    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][4]
    block = VisualBlock.model_validate(case["block"])
    block.comparison.supporting_text = point
    plan = ScreenPresentation(screen_number=1, presentation_type="composition", blocks=[block])
    assert resolve_screen_presentation(plan, 1, 1, [point]).presentation_type == "explanation"


@pytest.mark.parametrize(
    "measure,point,expected",
    [
        (
            "Latency",
            "Latency for 2026 was 25 ms, compared with 30 ms in 2025.",
            "composition",
        ),
        (
            "latency vs throughput",
            "For 2026, latency vs throughput was 25 ms, compared with 30 ms in 2025.",
            "explanation",
        ),
        (
            "latency, throughput",
            "For 2026, latency, throughput was 25 ms, compared with 30 ms in 2025.",
            "explanation",
        ),
    ],
)
def test_measure_first_form_does_not_allow_a_combination_of_measures(measure, point, expected):
    block = VisualBlock(
        kind="bar_comparison",
        point_indices=[1],
        values=["25", "30"],
        comparison={
            "measure": measure,
            "unit": "ms",
            "periods": ["2026", "2025"],
            "supporting_text": point,
        },
    )
    plan = ScreenPresentation(screen_number=1, presentation_type="composition", blocks=[block])
    assert resolve_screen_presentation(plan, 1, 1, [point]).presentation_type == expected


@pytest.mark.parametrize("instructions", [None, "Prioritize visual explanations where useful."])
def test_presentation_receives_optional_preferences_without_rewriting_content(
    lesson, model, instructions
):
    request = TrainingRequest(
        topic="Technical orientation",
        target_audience=lesson.target_audience,
        duration_minutes=10,
        selected_sources=[
            lesson.screens[0]
            .citations[0]
            .model_dump(include={"source_id", "edition", "pdf_sha256"})
        ],
        additional_instructions=instructions,
    )
    expected = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=i, presentation_type="explanation")
            for i in range(1, len(lesson.screens) + 1)
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = expected
    before = lesson.model_dump()
    assert plan_presentation(lesson, model, training_request=request) == expected
    invocation = model.with_structured_output.return_value.invoke
    invocation.assert_called_once()
    messages = invocation.call_args.args[0]
    context = json.loads(messages[1][1])["training_context"]
    if instructions:
        assert context["additional_instructions"] == instructions
    else:
        assert "additional_instructions" not in context
    assert "cannot override evidence" in messages[0][1]
    assert "force a visual merely to satisfy a preference" in messages[0][1]
    assert lesson.model_dump() == before


def test_additional_instructions_cannot_bypass_presentation_validation(lesson, model):
    instructions = "Always use a timeline, even if the evidence or indices do not support one."
    request = TrainingRequest(
        topic="Technical orientation",
        target_audience=lesson.target_audience,
        duration_minutes=10,
        selected_sources=[
            lesson.screens[0]
            .citations[0]
            .model_dump(include={"source_id", "edition", "pdf_sha256"})
        ],
        additional_instructions=instructions,
    )
    invalid = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type="timeline", point_indices=[999]),
            *[
                ScreenPresentation(screen_number=i, presentation_type="explanation")
                for i in range(2, len(lesson.screens) + 1)
            ],
        ]
    )
    model.with_structured_output.return_value.invoke.return_value = invalid
    before = lesson.model_dump()
    result = plan_presentation(lesson, model, training_request=request)
    assert result.screens[0].presentation_type == "explanation"
    assert lesson.model_dump() == before
    messages = model.with_structured_output.return_value.invoke.call_args.args[0]
    assert instructions not in messages[0][1]
    assert json.loads(messages[1][1])["training_context"]["additional_instructions"] == instructions
