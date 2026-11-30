"""Draft snapshots persist independently of clients, providers and source catalogs."""

import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from trainly.lesson import Lesson
from trainly.presentation import PresentationPlan, ScreenPresentation, VisualBlock
from trainly.training_design import SlideOutline, SourceCitation, SourceVersion, TrainingRequest
from trainly.training_drafts import (
    TrainingDraft,
    list_training_drafts,
    load_training_draft,
    save_training_draft,
    save_training_revision,
)


@pytest.fixture
def snapshot():
    source = SourceVersion(source_id="technical", edition="", pdf_sha256="a" * 64)
    citation = SourceCitation(
        **source.model_dump(),
        chunk_id="technical:1",
        title="Synthetic technical fixture",
        source_pages=[3],
        section_headings=["Safety"],
        source_item_refs=["#/texts/2"],
    )
    lesson = Lesson(
        title="Technical orientation",
        target_audience="Technicians",
        learning_objectives=["Read the supplied instruction."],
        screens=[
            SlideOutline(
                title="Instruction",
                key_teaching_points=["Inspect only labelled fixtures."],
                citations=[citation],
            )
        ],
        status="incomplete",
        evidence_gaps=["No maintenance evidence."],
        estimated_duration_minutes=None,
    )
    request = TrainingRequest(
        topic="Technical orientation",
        target_audience=lesson.target_audience,
        duration_minutes=10,
        selected_sources=[
            source,
            SourceVersion(source_id="another-selected-source", edition="v2", pdf_sha256="b" * 64),
        ],
    )
    plan = PresentationPlan(
        screens=[ScreenPresentation(screen_number=1, presentation_type="explanation")]
    )
    return lesson, plan, request, str(uuid4())


def test_save_load_preserves_every_nested_field_and_unknown_duration(snapshot, tmp_path):
    draft = save_training_draft(*snapshot, directory=tmp_path, knowledge_base_name="Technical KB")
    loaded = load_training_draft(str(draft.draft_id), directory=tmp_path)
    assert loaded == draft
    assert loaded.lesson == snapshot[0]
    assert loaded.presentation_plan == snapshot[1]
    assert loaded.training_request == snapshot[2]
    assert str(loaded.knowledge_base_id) == snapshot[3]
    assert loaded.created_at.tzinfo is not None
    assert loaded.lesson.status == "incomplete"
    assert loaded.lesson.estimated_duration_minutes is None
    assert list(tmp_path.glob("*.tmp")) == []


def test_reload_in_a_new_python_process_needs_only_saved_json(snapshot, tmp_path):
    draft = save_training_draft(*snapshot, directory=tmp_path)
    code = (
        "from pathlib import Path; from trainly.training_drafts import load_training_draft; "
        "import sys; draft=load_training_draft(sys.argv[1],directory=Path(sys.argv[2])); "
        "print(draft.model_dump_json())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(draft.draft_id), str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(Path("src").resolve())},
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == draft.model_dump(mode="json")


def test_repeat_save_uses_one_id_and_preserves_creation_time(snapshot, tmp_path):
    identifier = str(uuid4())
    first = save_training_draft(*snapshot, directory=tmp_path, draft_id=identifier)
    second = save_training_draft(*snapshot, directory=tmp_path, draft_id=identifier)
    assert first == second
    assert len(list(tmp_path.glob("*.json"))) == 1
    different = snapshot[0].model_copy(update={"title": "Different draft"})
    with pytest.raises(ValueError, match="different content"):
        save_training_draft(different, *snapshot[1:], directory=tmp_path, draft_id=identifier)
    assert load_training_draft(identifier, directory=tmp_path) == first


def test_independent_generations_have_distinct_ids(snapshot, tmp_path):
    first = save_training_draft(*snapshot, directory=tmp_path)
    second = save_training_draft(*snapshot, directory=tmp_path)
    drafts, unreadable = list_training_drafts(directory=tmp_path)
    assert first.draft_id != second.draft_id
    assert set(d.draft_id for d in drafts) == {first.draft_id, second.draft_id}
    assert unreadable == []


def test_corrupt_files_are_reported_without_hiding_valid_drafts(snapshot, tmp_path):
    draft = save_training_draft(*snapshot, directory=tmp_path)
    bad = tmp_path / f"{uuid4()}.json"
    bad.write_text("{broken")
    drafts, errors = list_training_drafts(directory=tmp_path)
    assert drafts == [draft]
    assert errors == [bad.name]
    with pytest.raises(ValueError):
        load_training_draft(bad.stem, directory=tmp_path)
    with pytest.raises(FileNotFoundError):
        load_training_draft(str(uuid4()), directory=tmp_path)
    assert list_training_drafts(directory=tmp_path / "missing") == ([], [])


@pytest.mark.parametrize("identifier", ["../secret", "/tmp/file", "not-a-uuid"])
def test_invalid_draft_ids_never_form_file_paths(tmp_path, identifier):
    with pytest.raises(ValueError):
        load_training_draft(identifier, directory=tmp_path)


def test_wrong_record_id_and_version_metadata_are_rejected(snapshot, tmp_path):
    draft = save_training_draft(*snapshot, directory=tmp_path)
    path = tmp_path / f"{draft.draft_id}.json"
    record = draft.model_dump(mode="json")
    record["draft_id"] = str(uuid4())
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="filename"):
        load_training_draft(str(draft.draft_id), directory=tmp_path)
    record["draft_id"] = str(draft.draft_id)
    record["lesson"]["screens"][0]["citations"][0]["pdf_sha256"] = "c" * 64
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="selected versions"):
        load_training_draft(str(draft.draft_id), directory=tmp_path)


def test_invalid_layout_is_rejected_instead_of_saving_a_different_rendering(snapshot, tmp_path):
    plan = snapshot[1].model_copy(deep=True)
    plan.screens[0].presentation_type = "comparison"
    with pytest.raises(ValueError, match="validated presentation"):
        save_training_draft(snapshot[0], plan, *snapshot[2:], directory=tmp_path)
    assert list(tmp_path.glob("*.json")) == []


def test_interrupted_atomic_write_leaves_no_partial_draft(snapshot, tmp_path, monkeypatch):
    def fail_replace(self, target):
        raise OSError("Simulated publish failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="publish failure"):
        save_training_draft(*snapshot, directory=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_composition_layout_and_citations_survive_round_trip(tmp_path):
    case = json.loads(Path("tests/fixtures/numeric_comparison_proposals.json").read_text())[
        "cases"
    ][4]
    screen = SlideOutline.model_validate(case["screen"])
    lesson = Lesson(
        title=screen.title,
        target_audience=case["target_audience"],
        learning_objectives=["Review the supplied comparison."],
        screens=[screen],
        status="incomplete",
        evidence_gaps=["Synthetic offline fixture."],
    )
    citation = screen.citations[0]
    request = TrainingRequest(
        topic="Concentration",
        target_audience=case["target_audience"],
        duration_minutes=5,
        selected_sources=[
            SourceVersion(
                source_id=citation.source_id,
                edition=citation.edition,
                pdf_sha256=citation.pdf_sha256,
            )
        ],
    )
    plan = PresentationPlan(
        screens=[
            ScreenPresentation(
                screen_number=1,
                presentation_type="composition",
                blocks=[VisualBlock.model_validate(case["block"])],
            )
        ]
    )
    draft = save_training_draft(lesson, plan, request, str(uuid4()), directory=tmp_path)
    reopened = load_training_draft(str(draft.draft_id), directory=tmp_path)
    assert reopened.presentation_plan == plan
    assert reopened.lesson == lesson
    assert reopened.training_request == request


def test_additional_instructions_persist_and_older_files_still_load(snapshot, tmp_path):
    lesson, plan, original_request, knowledge_base_id = snapshot
    request = TrainingRequest.model_validate(
        {
            **original_request.model_dump(),
            "additional_instructions": "Prioritize supported visuals.",
        }
    )
    draft = save_training_draft(lesson, plan, request, knowledge_base_id, directory=tmp_path)
    loaded = load_training_draft(str(draft.draft_id), directory=tmp_path)
    assert loaded.training_request.additional_instructions == request.additional_instructions
    assert loaded.lesson == lesson
    assert loaded.presentation_plan == plan

    legacy = save_training_draft(*snapshot, directory=tmp_path)
    path = tmp_path / f"{legacy.draft_id}.json"
    data = json.loads(path.read_text())
    data["training_request"].pop("additional_instructions")
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    reopened = load_training_draft(str(legacy.draft_id), directory=tmp_path)
    assert reopened.training_request.additional_instructions is None
    assert reopened.lesson == legacy.lesson
    assert (
        save_training_draft(*snapshot, directory=tmp_path, draft_id=str(legacy.draft_id))
        == reopened
    )
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["wording", "visual"])
def test_accept_revision_preserves_parent_sources_and_reopens_after_restart(
    snapshot, tmp_path, kind
):
    parent = save_training_draft(*snapshot, directory=tmp_path, knowledge_base_name="Technical KB")
    parent_path = tmp_path / f"{parent.draft_id}.json"
    original_bytes = parent_path.read_bytes()
    lesson = parent.lesson.model_copy(deep=True)
    plan = parent.presentation_plan.model_copy(deep=True)
    if kind == "wording":
        # This fixture represents a proposal already approved by the mocked verifiers.
        lesson.screens[0].key_teaching_points = ["Inspect fixtures only if they are labelled."]
    else:
        plan.screens[0] = ScreenPresentation(
            screen_number=1,
            presentation_type="composition",
            blocks=[VisualBlock(kind="explanation", point_indices=[1])],
        )
    identifier = str(uuid4())
    child = save_training_revision(
        str(parent.draft_id),
        lesson,
        plan,
        "Clarify the selected screen.",
        1,
        draft_id=identifier,
        directory=tmp_path,
    )
    assert child.parent_draft_id == parent.draft_id
    assert child.version_number == 2
    assert child.accepted_feedback == "Clarify the selected screen."
    assert child.revised_screen_number == 1
    assert child.lesson == lesson
    assert child.presentation_plan == plan
    assert child.training_request == parent.training_request
    assert child.knowledge_base_id == parent.knowledge_base_id
    assert child.knowledge_base_name == parent.knowledge_base_name
    assert child.lesson.status == parent.lesson.status == "incomplete"
    assert child.lesson.evidence_gaps == parent.lesson.evidence_gaps
    assert child.lesson.screens[0].citations == parent.lesson.screens[0].citations
    assert parent_path.read_bytes() == original_bytes
    assert (
        save_training_revision(
            str(parent.draft_id),
            lesson,
            plan,
            "Clarify the selected screen.",
            1,
            draft_id=identifier,
            directory=tmp_path,
        )
        == child
    )
    assert len(list(tmp_path.glob("*.json"))) == 2
    code = (
        "from pathlib import Path; import sys; "
        "from trainly.training_drafts import load_training_draft; "
        "print(load_training_draft(sys.argv[1],directory=Path(sys.argv[2])).model_dump_json())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, identifier, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(Path("src").resolve())},
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == child.model_dump(mode="json")


def test_revision_chain_increments_from_parent_and_keeps_history(snapshot, tmp_path):
    parent = save_training_draft(*snapshot, directory=tmp_path)
    lesson = parent.lesson.model_copy(deep=True)
    lesson.screens[0].key_teaching_points = ["Inspect fixtures only if they are labelled."]
    child = save_training_revision(
        str(parent.draft_id),
        lesson,
        parent.presentation_plan,
        "Simplify the wording.",
        1,
        draft_id=str(uuid4()),
        directory=tmp_path,
    )
    plan = child.presentation_plan.model_copy(deep=True)
    plan.screens[0] = ScreenPresentation(
        screen_number=1,
        presentation_type="composition",
        blocks=[VisualBlock(kind="explanation", point_indices=[1])],
    )
    grandchild = save_training_revision(
        str(child.draft_id),
        child.lesson,
        plan,
        "Use an explanation panel.",
        1,
        draft_id=str(uuid4()),
        directory=tmp_path,
    )
    assert grandchild.parent_draft_id == child.draft_id
    assert grandchild.version_number == 3
    drafts, errors = list_training_drafts(directory=tmp_path)
    assert {draft.draft_id for draft in drafts} == {
        parent.draft_id,
        child.draft_id,
        grandchild.draft_id,
    }
    assert errors == []


@pytest.mark.parametrize(
    "issue",
    [
        "status",
        "gaps",
        "objectives",
        "citations",
        "unrelated",
        "invalid_plan",
        "parent_id",
        "empty_feedback",
        "no_change",
    ],
)
def test_invalid_acceptance_never_writes_over_original(snapshot, tmp_path, issue):
    parent = save_training_draft(*snapshot, directory=tmp_path)
    lesson = parent.lesson.model_copy(deep=True)
    lesson.screens[0].key_teaching_points = ["Inspect fixtures only if they are labelled."]
    plan = parent.presentation_plan.model_copy(deep=True)
    identifier = str(uuid4())
    feedback = "Clarify the wording."
    if issue == "status":
        lesson.status = "draft"
    elif issue == "gaps":
        lesson.evidence_gaps = []
    elif issue == "objectives":
        lesson.learning_objectives = ["A changed objective."]
    elif issue == "citations":
        lesson.screens[0].citations[0] = (
            lesson.screens[0].citations[0].model_copy(update={"source_pages": [99]})
        )
    elif issue == "unrelated":
        # Screen 2 is outside the accepted feedback scope.
        record = parent.model_dump()
        record["lesson"]["screens"].append(record["lesson"]["screens"][0].copy())
        record["presentation_plan"]["screens"].append(
            ScreenPresentation(screen_number=2, presentation_type="explanation").model_dump()
        )
        parent = TrainingDraft.model_validate(record)
        (tmp_path / f"{parent.draft_id}.json").write_text(parent.model_dump_json())
        lesson = parent.lesson.model_copy(deep=True)
        lesson.screens[1].key_teaching_points = ["An unrelated change."]
        plan = parent.presentation_plan.model_copy(deep=True)
    elif issue == "invalid_plan":
        plan.screens[0].presentation_type = "comparison"
    elif issue == "parent_id":
        identifier = str(parent.draft_id)
    elif issue == "empty_feedback":
        feedback = " "
    else:
        lesson = parent.lesson.model_copy(deep=True)
    original_bytes = (tmp_path / f"{parent.draft_id}.json").read_bytes()
    with pytest.raises(ValueError):
        save_training_revision(
            str(parent.draft_id), lesson, plan, feedback, 1, draft_id=identifier, directory=tmp_path
        )
    assert (tmp_path / f"{parent.draft_id}.json").read_bytes() == original_bytes
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_acceptance_write_failure_can_retry_same_proposal_id(snapshot, tmp_path, monkeypatch):
    parent = save_training_draft(*snapshot, directory=tmp_path)
    lesson = parent.lesson.model_copy(deep=True)
    lesson.screens[0].key_teaching_points = ["Inspect fixtures only if they are labelled."]
    identifier = str(uuid4())
    replace = Path.replace

    def fail(self, target):
        raise OSError("Simulated storage failure")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        save_training_revision(
            str(parent.draft_id),
            lesson,
            parent.presentation_plan,
            "Simplify.",
            1,
            draft_id=identifier,
            directory=tmp_path,
        )
    assert list(tmp_path.glob("*.tmp")) == []
    assert len(list(tmp_path.glob("*.json"))) == 1
    monkeypatch.setattr(Path, "replace", replace)
    child = save_training_revision(
        str(parent.draft_id),
        lesson,
        parent.presentation_plan,
        "Simplify.",
        1,
        draft_id=identifier,
        directory=tmp_path,
    )
    assert str(child.draft_id) == identifier
    with pytest.raises(ValueError, match="different content"):
        save_training_revision(
            str(parent.draft_id),
            lesson,
            parent.presentation_plan,
            "Different feedback.",
            1,
            draft_id=identifier,
            directory=tmp_path,
        )


def test_legacy_draft_without_version_fields_loads_as_v1(snapshot, tmp_path):
    draft = save_training_draft(*snapshot, directory=tmp_path)
    path = tmp_path / f"{draft.draft_id}.json"
    data = draft.model_dump(mode="json")
    for name in ("parent_draft_id", "version_number", "accepted_feedback", "revised_screen_number"):
        data.pop(name)
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    assert load_training_draft(str(draft.draft_id), directory=tmp_path) == draft
    assert save_training_draft(*snapshot, directory=tmp_path, draft_id=str(draft.draft_id)) == draft
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "updates",
    [
        {"version_number": 2},
        {"accepted_feedback": "Unexpected root feedback."},
        {"parent_draft_id": "self"},
        {"parent_draft_id": str(uuid4()), "version_number": 1},
    ],
)
def test_inconsistent_version_metadata_is_rejected(snapshot, tmp_path, updates):
    parent = save_training_draft(*snapshot, directory=tmp_path)
    data = parent.model_dump()
    if updates.get("parent_draft_id") == "self":
        updates = {**updates, "parent_draft_id": parent.draft_id}
    with pytest.raises(ValueError):
        TrainingDraft.model_validate({**data, **updates})
