"""Validate read-only loading and per-client navigation with NiceGUI's native test user."""

import asyncio
import json
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from trainly.learner_ui import (
    comparison_chart_options,
    learner_page,
    load_lesson,
    show_lesson_preview,
)
from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan, ScreenPresentation, VisualBlock, comparison_pairs
from trainly.training_design import SlideOutline, SourceCitation


@pytest.fixture
def lesson_file(tmp_path, monkeypatch):
    citation = SourceCitation(
        source_id="technical",
        edition="a",
        pdf_sha256="a" * 64,
        chunk_id="technical:1",
        title="Technical guide",
        source_pages=[2, 3],
        source_item_refs=["#/texts/0"],
    )
    lesson = Lesson(
        title="Technical orientation",
        target_audience="Technical staff",
        learning_objectives=["Identify the fixture."],
        status="incomplete",
        evidence_gaps=["No maintenance guidance supplied."],
        screens=[
            SlideOutline(
                title="Preparation",
                key_teaching_points=["Inspect only labeled fixtures."],
                citations=[citation],
            ),
            SlideOutline(
                title="Inspection",
                key_teaching_points=["Keep the original <literal> qualification."],
                citations=[citation],
            ),
        ],
    )
    path = tmp_path / "lesson.json"
    path.write_text(lesson.model_dump_json())
    monkeypatch.setenv("TRAINLY_LESSON_PATH", str(path))
    return path, lesson


def test_load_preserves_all_lesson_content_and_citations(lesson_file):
    path, lesson = lesson_file
    assert load_lesson(path).model_dump() == lesson.model_dump()


def test_preview_overview_starts_collapsed_and_preserves_information_and_warnings(lesson_file):
    _, lesson = lesson_file
    before = lesson.model_dump()

    async def scenario():
        async with user_simulation(root=lambda: show_lesson_preview(lesson)) as user:
            await user.open("/")
            await user.should_see("DRAFT")
            await user.should_see("Incomplete lesson · human review required")
            for title, information in (
                ("Learning Objectives", lesson.learning_objectives),
                ("Evidence Gaps", lesson.evidence_gaps),
            ):
                section = user.find(kind=ui.expansion, content=title)
                assert not next(iter(section.elements)).value
                section.trigger("update:model-value", True)
                assert next(iter(section.elements)).value
                for text in information:
                    await user.should_see(text)
                section.trigger("update:model-value", False)
                assert not next(iter(section.elements)).value

    asyncio.run(scenario())
    assert lesson.model_dump() == before


@pytest.mark.parametrize("case_index", range(4))
def test_composition_renders_saved_values_full_details_and_sources(case_index):
    case = json.loads(Path("tests/fixtures/slide_composition_examples.json").read_text())["cases"][
        case_index
    ]
    lesson = Lesson.model_validate(case["lesson"])
    plan = PresentationPlan.model_validate(case["presentation_plan"])
    before = lesson.model_dump()

    async def scenario():
        async with user_simulation(root=lambda: show_lesson_preview(lesson, plan)) as user:
            await user.open("/")
            await user.should_see(marker="composition-layout")
            await user.should_not_see(marker="presentation-type")
            for block in plan.screens[0].blocks:
                if block.kind in {"statistic", "value_comparison"}:
                    await user.should_see(marker=f"{block.kind}-block")
                elif block.kind == "takeaway":
                    await user.should_see(block.takeaway)
            # Native simulation checks presence; the browser prototype also opens details.
            for point in lesson.screens[0].key_teaching_points:
                await user.should_see(point)
            for citation in lesson.screens[0].citations:
                await user.should_see(citation.chunk_id)
                await user.should_see(citation.pdf_sha256)

    asyncio.run(scenario())
    assert lesson.model_dump() == before
    assert plan == PresentationPlan.model_validate(case["presentation_plan"])


def test_echarts_renders_signed_source_values_and_preserves_details_and_citations(lesson_file):
    _, lesson = lesson_file
    lesson.screens = lesson.screens[:1]
    point = "The excerpt shows output was $(12) million (2026) vs $(10) million (2025)."
    lesson.screens[0].key_teaching_points = [point]
    before = lesson.model_dump()
    block = VisualBlock(
        kind="bar_comparison",
        point_indices=[1],
        values=["$(12) million (2026)", "$(10) million (2025)"],
        labels=["output", "output"],
    )
    plan = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type="composition", blocks=[block])
        ]
    )
    options = comparison_chart_options(point, block)
    assert options["xAxis"]["data"] == ["(2026)", "(2025)"]
    assert options["yAxis"]["name"] == "$ million"
    assert options["yAxis"]["scale"] is False
    assert [item["value"] for item in options["series"][0]["data"]] == [-12, -10]
    assert [item["label"]["formatter"] for item in options["series"][0]["data"]] == [
        "$(12)",
        "$(10)",
    ]

    async def scenario():
        async with user_simulation(root=lambda: show_lesson_preview(lesson, plan)) as user:
            await user.open("/")
            await user.should_see(marker="value-chart")
            await user.should_see("output")
            await user.should_see("The excerpt shows output was")  # scope stays visible
            await user.should_see(point)
            await user.should_see(lesson.screens[0].citations[0].pdf_sha256)
            chart = next(iter(user.find(marker="value-chart").elements))
            assert chart.options == options

    asyncio.run(scenario())
    assert lesson.model_dump() == before


@pytest.mark.parametrize("kind", ["statistic", "value_comparison", "bar_comparison"])
def test_preview_discards_invalid_labels_and_keeps_numeric_content(lesson_file, kind):
    _, lesson = lesson_file
    lesson.screens = lesson.screens[:1]
    point = "The measurement shows latency was 25 ms in 2026 vs 30 ms in 2025."
    lesson.screens[0].key_teaching_points = [point]
    plan = PresentationPlan(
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
    plan_before = plan.model_dump()

    async def scenario():
        async with user_simulation(root=lambda: show_lesson_preview(lesson, plan)) as user:
            await user.open("/")
            await user.should_see(marker="composition-layout")
            await user.should_not_see("Unsupported label")
            await user.should_see("The measurement shows latency was")
            await user.should_see(point)
            originals = user.find(marker="original-point").elements
            assert [element.text for element in originals] == [point]
            codes = sorted(user.find(ui.code).elements, key=lambda element: element.id)
            assert [json.loads(code.content) for code in codes] == [
                citation.model_dump() for citation in lesson.screens[0].citations
            ]
            if kind == "bar_comparison":
                chart = next(iter(user.find(marker="value-chart").elements))
                default_block = plan.screens[0].blocks[0].model_copy(update={"labels": []})
                assert chart.options == comparison_chart_options(point, default_block)
            else:
                values = sorted(user.find(marker="stat-value").elements, key=lambda e: e.id)
                assert [element.text for element in values] == ["25", "30"]
                await user.should_see("in 2026")
                await user.should_see("in 2025")

    asyncio.run(scenario())
    assert lesson.model_dump() == before
    assert plan.model_dump() == plan_before


def test_saved_financial_statistic_labels_keep_values_context_and_sources():
    case = json.loads(Path("tests/fixtures/slide_composition_examples.json").read_text())["cases"][
        0
    ]
    lesson = Lesson.model_validate(case["lesson"])
    plan = PresentationPlan.model_validate(case["presentation_plan"])
    plan.screens[0].blocks[1].labels = ["total revenue", "operating income", "net income"]
    before = lesson.model_dump()

    async def scenario():
        async with user_simulation(root=lambda: show_lesson_preview(lesson, plan)) as user:
            await user.open("/")
            labels = sorted(user.find(marker="numeric-label").elements, key=lambda item: item.id)
            assert [label.text for label in labels] == [
                "total revenue",
                "operating income",
                "net income",
            ]
            values = sorted(user.find(marker="stat-value").elements, key=lambda item: item.id)
            assert [value.text for value in values] == ["$92,279", "$45,915", "$36,629"]
            await user.should_see("million")
            await user.should_see("(2026)")
            await user.should_see("with operating income")
            for point in lesson.screens[0].key_teaching_points:
                await user.should_see(point)
            for citation in lesson.screens[0].citations:
                await user.should_see(citation.chunk_id)

    asyncio.run(scenario())
    assert lesson.model_dump() == before


def test_three_financial_charts_render_one_original_point_and_unchanged_citations():
    case = json.loads(Path("tests/fixtures/slide_composition_examples.json").read_text())["cases"][
        0
    ]
    lesson = Lesson.model_validate(case["lesson"])
    plan = PresentationPlan.model_validate(case["presentation_plan"])
    points = lesson.screens[0].key_teaching_points
    plan.screens[0].blocks[1:2] = [
        VisualBlock(kind="bar_comparison", point_indices=[2], values=pair)
        for pair in comparison_pairs(points[1])
    ]
    before = lesson.model_dump()

    async def scenario():
        async with user_simulation(root=lambda: show_lesson_preview(lesson, plan)) as user:
            await user.open("/")
            assert len(user.find(marker="value-chart").elements) == 3
            assert len(user.find(marker="supporting-detail").elements) == 1
            details = next(iter(user.find(marker="supporting-detail").elements))
            panels = next(iter(user.find(marker="numeric-panels").elements))
            assert details.id < panels.id
            assert len(panels.default_slot.children) == 3
            assert details.id < min(chart.id for chart in user.find(marker="value-chart").elements)
            originals = user.find(marker="original-point").elements
            assert [element.text for element in originals] == [points[1]]
            for point in points:
                exact_labels = [
                    element for element in user.find(ui.label).elements if element.text == point
                ]
                assert len(exact_labels) == 1
            codes = sorted(user.find(ui.code).elements, key=lambda element: element.id)
            assert [json.loads(code.content) for code in codes] == [
                citation.model_dump() for citation in lesson.screens[0].citations
            ]

    asyncio.run(scenario())
    assert lesson.model_dump() == before


def test_mixed_numeric_blocks_share_details_and_keep_other_points_and_metadata(lesson_file):
    _, lesson = lesson_file
    lesson.screens = lesson.screens[:1]
    points = [
        "Latency was 25 ms in 2026 vs 30 ms in 2025; throughput was 40 rows in 2026.",
        "Keep the original <literal> qualification.",
    ]
    lesson.screens[0].key_teaching_points = points
    plan = PresentationPlan(
        screens=[
            ScreenPresentation(
                screen_number=1,
                presentation_type="composition",
                blocks=[
                    VisualBlock(
                        kind="bar_comparison",
                        point_indices=[1],
                        values=["25 ms in 2026", "30 ms in 2025"],
                    ),
                    VisualBlock(kind="statistic", point_indices=[1], values=["40 rows in 2026"]),
                    VisualBlock(kind="explanation", point_indices=[2]),
                ],
            )
        ]
    )
    before = lesson.model_dump()

    async def scenario():
        async with user_simulation(root=lambda: show_lesson_preview(lesson, plan)) as user:
            await user.open("/")
            assert len(user.find(marker="value-chart").elements) == 1
            assert len(user.find(marker="stat-value").elements) == 1
            assert len(user.find(marker="supporting-detail").elements) == 1
            panels = next(iter(user.find(marker="numeric-panels").elements))
            assert len(panels.default_slot.children) == 2
            assert next(iter(user.find(marker="supporting-detail").elements)).id < panels.id
            assert [e.text for e in user.find(marker="original-point").elements] == [points[0]]
            await user.should_see(points[1])
            code = next(iter(user.find(ui.code).elements))
            assert json.loads(code.content) == lesson.screens[0].citations[0].model_dump()

    asyncio.run(scenario())
    assert lesson.model_dump() == before


def test_stale_numeric_visual_renders_all_current_wording(lesson_file):
    _, lesson = lesson_file
    lesson.screens = lesson.screens[:1]
    lesson.screens[0].key_teaching_points = ["Current content has no verified numerical value."]
    plan = PresentationPlan.model_validate(
        {
            "screens": [
                {
                    "screen_number": 1,
                    "presentation_type": "composition",
                    "blocks": [
                        {"kind": "statistic", "point_indices": [1], "values": ["99 million (2026)"]}
                    ],
                }
            ]
        }
    )

    async def scenario():
        async with user_simulation(root=lambda: show_lesson_preview(lesson, plan)) as user:
            await user.open("/")
            await user.should_see(marker="explanation-layout")
            await user.should_not_see(marker="stat-value")
            await user.should_see(lesson.screens[0].key_teaching_points[0])

    asyncio.run(scenario())


@pytest.mark.parametrize("content", ["not json", '{"title":"Incomplete schema"}'])
def test_invalid_lesson_json_is_rejected(tmp_path, content):
    path = tmp_path / "invalid.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_lesson(path)


def test_navigation_sidebar_and_separate_clients_preserve_content(lesson_file):
    _, lesson = lesson_file
    before = lesson.model_dump()

    async def scenario():
        async with user_simulation(root=learner_page) as first:
            await first.open("/")
            await first.should_see("DRAFT")
            await first.should_see("Screen 1 of 2")
            await first.should_see(lesson.screens[0].key_teaching_points[0])
            await first.should_see("Source: Technical guide · PDF pages 2, 3")
            first.find(marker="next").click()
            await first.should_see("Screen 2 of 2")
            await first.should_see("100%")
            await first.should_see(lesson.screens[1].key_teaching_points[0])
            second = User(first.http_client)
            await second.open("/")
            await second.should_see("Screen 1 of 2")
            await first.should_see("Screen 2 of 2")
            first.find(marker="screen-1").click()
            await first.should_see("Screen 1 of 2")
            first.find(marker="screen-2").click()
            await first.should_see("Screen 2 of 2")
            first.find(marker="previous").click()
            await first.should_see("Screen 1 of 2")

    asyncio.run(scenario())
    assert lesson.model_dump() == before


def test_missing_file_shows_clear_configuration_message(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAINLY_LESSON_PATH", str(tmp_path / "missing.json"))

    async def scenario():
        async with user_simulation(root=learner_page) as user:
            await user.open("/")
            await user.should_see(
                "Lesson unavailable. Set TRAINLY_LESSON_PATH to a valid Lesson JSON file."
            )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "types", [("explanation", "timeline"), ("step_by_step_process", "comparison")]
)
def test_preview_maps_presentation_types_and_preserves_lesson(lesson_file, types):
    path, lesson = lesson_file
    for screen in lesson.screens:
        screen.key_teaching_points.append("Second complete technical fixture point.")
    before = lesson.model_dump()
    file_before = path.read_bytes()
    plan = PresentationPlan(
        screens=[
            ScreenPresentation(
                screen_number=index,
                presentation_type=kind,
                point_indices=[1, 2] if kind in {"timeline", "step_by_step_process"} else [],
                comparison_groups=[[1], [2]] if kind == "comparison" else [],
            )
            for index, kind in enumerate(types, start=1)
        ]
    )
    plan_before = plan.model_dump()

    def preview():
        show_lesson_preview(lesson, plan)

    async def scenario():
        async with user_simulation(root=preview) as first:
            await first.open("/")
            await first.should_see(
                marker={"step_by_step_process": "process"}.get(types[0], types[0]) + "-layout"
            )
            if types[0] == "explanation":
                await first.should_see(marker="explanation-layout")
            else:
                await first.should_not_see(marker="explanation-layout")
            await first.should_see(lesson.screens[0].key_teaching_points[0])
            await first.should_see("Source: Technical guide · PDF pages 2, 3")
            first.find(marker="next").click()
            await first.should_see(
                marker={"step_by_step_process": "process"}.get(types[1], types[1]) + "-layout"
            )
            await first.should_not_see(marker="explanation-layout")
            await first.should_see(lesson.screens[1].key_teaching_points[0])
            second = User(first.http_client)
            await second.open("/")
            await second.should_see(
                marker={"step_by_step_process": "process"}.get(types[0], types[0]) + "-layout"
            )
            await first.should_see(
                marker={"step_by_step_process": "process"}.get(types[1], types[1]) + "-layout"
            )
            first.find(marker="previous").click()
            await first.should_see(
                marker={"step_by_step_process": "process"}.get(types[0], types[0]) + "-layout"
            )

    asyncio.run(scenario())
    assert lesson.model_dump() == before
    assert plan.model_dump() == plan_before
    assert path.read_bytes() == file_before


@pytest.mark.parametrize("references", [None, [], [1], [2, 1], [1, 1], [1, 2, 3]])
def test_preview_missing_or_mismatched_plan_falls_back_without_assigning_types(
    lesson_file, references
):
    _, lesson = lesson_file
    plan = (
        None
        if references is None
        else {
            "screens": [
                {"screen_number": number, "presentation_type": "timeline"} for number in references
            ]
        }
    )

    def preview():
        show_lesson_preview(lesson, plan)

    async def scenario():
        async with user_simulation(root=preview) as user:
            await user.open("/")
            await user.should_see(
                "Presentation plan unavailable or invalid. Showing text-only content."
            )
            await user.should_not_see("Presentation: timeline")
            await user.should_see(marker="explanation-layout")
            await user.should_see(lesson.screens[0].key_teaching_points[0])
            await user.should_see("DRAFT")
            user.find(marker="next").click()
            await user.should_see(lesson.screens[1].key_teaching_points[0])

    asyncio.run(scenario())


def test_explanation_cards_preserve_exact_points_citations_and_client_navigation(lesson_file):
    _, lesson = lesson_file
    lesson.screens[0].key_teaching_points = [
        "Inspect only labeled fixtures.",
        "If the label is intact, use the fixture; sealed units are exempt.",
        "Preserve <literal> text and 2 hours.\nDo not remove this condition.",
    ]
    lesson.screens[1].key_teaching_points.append(
        "Then retain the complete technical fixture point."
    )
    before = lesson.model_dump()
    plan = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type="explanation"),
            ScreenPresentation(screen_number=2, presentation_type="timeline", point_indices=[1, 2]),
        ]
    )

    def preview():
        show_lesson_preview(lesson, plan)

    async def scenario():
        async with user_simulation(root=preview) as first:
            await first.open("/")
            await first.should_see(marker="explanation-layout")
            labels = sorted(
                first.find(marker="explanation-point").elements, key=lambda element: element.id
            )
            assert [label.text for label in labels] == lesson.screens[0].key_teaching_points
            assert len(first.find(ui.card).elements) >= len(labels)
            await first.should_see("50%")
            await first.should_see("DRAFT")
            source = first.find(
                kind=ui.expansion, content="Source: Technical guide · PDF pages 2, 3"
            )
            assert not next(iter(source.elements)).value
            source.trigger("update:model-value", True)
            assert next(iter(source.elements)).value
            await first.should_see('"chunk_id": "technical:1"')
            await first.should_see('"source_item_refs"')
            first.find(marker="next").click()
            await first.should_see("100%")
            await first.should_not_see(marker="explanation-layout")
            await first.should_see(lesson.screens[1].key_teaching_points[0])
            second = User(first.http_client)
            await second.open("/")
            await second.should_see(marker="explanation-layout")
            await first.should_not_see(marker="explanation-layout")
            first.find(marker="previous").click()
            await first.should_see(marker="explanation-layout")
            assert [
                label.text
                for label in sorted(
                    first.find(marker="explanation-point").elements, key=lambda element: element.id
                )
            ] == lesson.screens[0].key_teaching_points

    asyncio.run(scenario())
    assert lesson.model_dump() == before


@pytest.mark.parametrize(
    "kind,points,indices,groups,shared",
    [
        (
            "explanation",
            ["Keep the fixture dry.", "Inspect only labeled fixtures.", "Sealed units are exempt."],
            [],
            [],
            [],
        ),
        (
            "comparison",
            [
                "Connector A is round, except its sealed cap.",
                "Connector B is square.",
                "Keep both connectors dry.",
            ],
            [],
            [[1], [2]],
            [3],
        ),
        (
            "step_by_step_process",
            [
                "First disconnect the fixture.",
                "Then inspect its label, unless sealed.",
                "Finally reconnect the fixture.",
            ],
            [1, 2, 3],
            [],
            [],
        ),
        (
            "timeline",
            [
                "At 09:00 inspect the fixture.",
                "At 10:00 inspect the label.",
                "At 11:00 record the inspection.",
            ],
            [1, 2, 3],
            [],
            [],
        ),
    ],
)
def test_all_templates_preserve_points_sources_navigation_and_client_isolation(
    lesson_file, kind, points, indices, groups, shared
):
    _, lesson = lesson_file
    lesson.screens[0].key_teaching_points = points
    before = lesson.model_dump()
    plan = PresentationPlan(
        screens=[
            ScreenPresentation(
                screen_number=1,
                presentation_type=kind,
                point_indices=indices,
                comparison_groups=groups,
                shared_point_indices=shared,
            ),
            ScreenPresentation(screen_number=2, presentation_type="explanation"),
        ]
    )
    marker = {
        "explanation": "explanation",
        "comparison": "comparison",
        "step_by_step_process": "process",
        "timeline": "timeline",
    }[kind]

    def preview():
        show_lesson_preview(lesson, plan)

    async def scenario():
        async with user_simulation(root=preview) as first:
            await first.open("/")
            await first.should_see(marker=f"{marker}-layout")
            labels = sorted(
                first.find(marker=f"{marker}-point").elements, key=lambda element: element.id
            )
            assert [label.text for label in labels] == points
            await first.should_see("Source: Technical guide · PDF pages 2, 3")
            if kind == "comparison":
                for number, text in enumerate(points[:2], 1):
                    group = next(iter(first.find(marker=f"comparison-group-{number}").elements))
                    assert [
                        element.text
                        for element in group.descendants()
                        if isinstance(element, ui.label)
                    ][1:] == [text]
                await first.should_see(marker="comparison-shared")
            if kind == "step_by_step_process":
                stepper = next(iter(first.find(marker="process-layout").elements))
                assert stepper.value == "1"
                first.find("Next step").click()
                assert stepper.value == "2"
            first.find(marker="next").click()
            await first.should_see("Screen 2 of 2")
            await first.should_see(lesson.screens[1].key_teaching_points[0])
            second = User(first.http_client)
            await second.open("/")
            await second.should_see("Screen 1 of 2")
            await first.should_see("Screen 2 of 2")
            first.find(marker="previous").click()
            await first.should_see(marker=f"{marker}-layout")

    asyncio.run(scenario())
    assert lesson.model_dump() == before


@pytest.mark.parametrize("kind", ["comparison", "step_by_step_process", "timeline"])
def test_legacy_specialized_screen_uses_explanation_without_losing_text(lesson_file, kind):
    _, lesson = lesson_file
    plan = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type=kind),
            ScreenPresentation(screen_number=2, presentation_type="explanation"),
        ]
    )

    def preview():
        show_lesson_preview(lesson, plan)

    async def scenario():
        async with user_simulation(root=preview) as user:
            await user.open("/")
            await user.should_see("Showing complete teaching content.")
            await user.should_see(marker="explanation-layout")
            await user.should_see(lesson.screens[0].key_teaching_points[0])
            await user.should_see("Source: Technical guide · PDF pages 2, 3")

    asyncio.run(scenario())


@pytest.mark.parametrize("case_index", [0, 1])
@pytest.mark.parametrize("valid", [True, False])
def test_discovered_comparison_renders_or_safely_keeps_original_content(case_index, valid):
    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][case_index]
    screen = SlideOutline.model_validate(case["screen"])
    lesson = Lesson(
        title=screen.title,
        target_audience=case["target_audience"],
        learning_objectives=["Review the supplied comparison."],
        screens=[screen],
        status="incomplete",
        evidence_gaps=["Offline visual validation only."],
    )
    block = VisualBlock.model_validate(case["block"])
    block.labels = ["Unsupported optional label"]
    if not valid:
        block.comparison.measure = "unrelated measure"
    blocks = [
        VisualBlock(kind="explanation", point_indices=[i])
        for i in range(1, len(screen.key_teaching_points) + 1)
    ]
    blocks[block.point_indices[0] - 1] = block
    plan = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type="composition", blocks=blocks)
        ]
    )
    before = lesson.model_dump()
    before_plan = plan.model_dump()

    async def scenario():
        async with user_simulation(root=lambda: show_lesson_preview(lesson, plan)) as user:
            await user.open("/")
            await user.should_see("DRAFT")
            await user.should_not_see("Unsupported optional label")
            if valid:
                chart = next(iter(user.find(marker="value-chart").elements))
                assert chart.options["xAxis"]["data"] == block.comparison.periods
                assert [item["value"] for item in chart.options["series"][0]["data"]] == [
                    float(value.lstrip("$").replace(",", "")) for value in block.values
                ]
                assert (
                    next(iter(user.find(marker="numeric-label").elements)).text
                    == block.comparison.measure
                )
            else:
                await user.should_not_see(marker="value-chart")
                await user.should_see("Showing complete teaching content.")
            for point in screen.key_teaching_points:
                labels = [
                    element for element in user.find(ui.label).elements if element.text == point
                ]
                assert len(labels) == 1
            codes = sorted(user.find(ui.code).elements, key=lambda element: element.id)
            assert [json.loads(code.content) for code in codes] == [
                citation.model_dump() for citation in screen.citations
            ]

    asyncio.run(scenario())
    assert lesson.model_dump() == before
    assert plan.model_dump() == before_plan


@pytest.mark.parametrize(
    "measure,unit,values,expected",
    [
        ("offset", "ms", ["-25", "-30"], [-25, -30]),
        ("balance", "million", ["$(25)", "$(30)"], [-25, -30]),
        ("latency", "ms", ["25", "25"], [25, 25]),
    ],
)
def test_discovered_chart_keeps_exact_signs_and_separate_periods(measure, unit, values, expected):
    point = f"In 2026, {measure} was {values[0]} {unit}, compared with {values[1]} {unit} in 2025."
    block = VisualBlock.model_validate(
        {
            "kind": "bar_comparison",
            "point_indices": [1],
            "values": values,
            "comparison": {
                "measure": measure,
                "unit": unit,
                "periods": ["2026", "2025"],
                "supporting_text": point,
            },
        }
    )
    options = comparison_chart_options(point, block)
    assert options["xAxis"]["data"] == ["2026", "2025"]
    assert [item["value"] for item in options["series"][0]["data"]] == expected
    assert [item["label"]["formatter"] for item in options["series"][0]["data"]] == values


@pytest.mark.parametrize("case_index", [2, 3, 4])
def test_flexible_evidence_comparisons_render_with_exact_original_wording_and_citations(case_index):
    from trainly.presentation import chart_value

    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][case_index]
    screen = SlideOutline.model_validate(case["screen"])
    block = VisualBlock.model_validate(case["block"])
    blocks = [
        block if i == block.point_indices[0] else VisualBlock(kind="explanation", point_indices=[i])
        for i in range(1, len(screen.key_teaching_points) + 1)
    ]
    plan = PresentationPlan(
        screens=[
            ScreenPresentation(screen_number=1, presentation_type="composition", blocks=blocks)
        ]
    )
    lesson = Lesson(
        title=screen.title,
        target_audience=case["target_audience"],
        learning_objectives=["Review the original evidence."],
        screens=[screen],
        status="incomplete",
        evidence_gaps=["Offline visual validation only."],
    )
    original = lesson.model_dump()

    async def scenario():
        async with user_simulation(root=lambda: show_lesson_preview(lesson, plan)) as user:
            await user.open("/")
            chart = next(iter(user.find(marker="value-chart").elements))
            assert chart.options["xAxis"]["data"] == block.comparison.periods
            assert [item["value"] for item in chart.options["series"][0]["data"]] == [
                chart_value(value) for value in block.values
            ]
            for point in screen.key_teaching_points:
                assert sum(e.text == point for e in user.find(ui.label).elements) == 1
            codes = sorted(user.find(ui.code).elements, key=lambda e: e.id)
            assert [json.loads(code.content) for code in codes] == [
                citation.model_dump() for citation in screen.citations
            ]
            await user.should_see("DRAFT")

    asyncio.run(scenario())
    assert lesson.model_dump() == original
