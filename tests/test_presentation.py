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
    numeric_options,
    plan_presentation,
    resolve_screen_presentation,
    takeaway_option,
    visual_options,
)
from trainly.training_design import SlideOutline, SourceCitation, TrainingPlan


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
    assert lesson.model_dump() == before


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
def test_invalid_chart_labels_fall_back(labels):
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
    assert resolve_screen_presentation(plan, 1, 1, [point]).presentation_type == "explanation"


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
def test_bar_charts_reuse_exact_comparison_safeguards(point, values):
    plan = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[VisualBlock(kind="bar_comparison", point_indices=[1], values=values)],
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
    assert resolve_screen_presentation(plan, 1, 1, [point]).presentation_type == "explanation"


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
