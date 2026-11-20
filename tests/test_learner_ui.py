"""Validate read-only loading and per-client navigation with NiceGUI's native test user."""

import asyncio

import pytest
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from trainly.learner_ui import learner_page, load_lesson, show_lesson_preview
from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan, ScreenPresentation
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
            await first.should_see(f"Presentation: {types[0].replace('_', ' ')}")
            if types[0] == "explanation":
                await first.should_see(marker="explanation-layout")
            else:
                await first.should_not_see(marker="explanation-layout")
            await first.should_see(lesson.screens[0].key_teaching_points[0])
            await first.should_see("Source: Technical guide · PDF pages 2, 3")
            first.find(marker="next").click()
            await first.should_see(f"Presentation: {types[1].replace('_', ' ')}")
            await first.should_not_see(marker="explanation-layout")
            await first.should_see(lesson.screens[1].key_teaching_points[0])
            second = User(first.http_client)
            await second.open("/")
            await second.should_see(f"Presentation: {types[0].replace('_', ' ')}")
            await first.should_see(f"Presentation: {types[1].replace('_', ' ')}")
            first.find(marker="previous").click()
            await first.should_see(f"Presentation: {types[0].replace('_', ' ')}")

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
            await user.should_see(
                "Using Explanation: presentation structure is incomplete or invalid."
            )
            await user.should_see(marker="explanation-layout")
            await user.should_see(lesson.screens[0].key_teaching_points[0])
            await user.should_see("Source: Technical guide · PDF pages 2, 3")

    asyncio.run(scenario())
