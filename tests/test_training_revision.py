"""Test the bounded feedback pass using technical fixtures and mocked model responses."""

import json
from unittest.mock import MagicMock

import pytest
from langchain_openai import ChatOpenAI

from trainly import training_agent, training_tools
from trainly.training_design import SourceCitation, TrainingPlan, TrainingRequest
from trainly.training_revision import apply_training_revisions, collect_revision_feedback
from trainly.training_validation import GroundingReview, PointReview, prepare_review


@pytest.fixture
def training_request():
    return TrainingRequest(
        topic="Technical preparation",
        target_audience="Technicians",
        duration_minutes=10,
        selected_sources=[dict(source_id="technical", edition="a", pdf_sha256="a" * 64)],
    )


@pytest.fixture
def evidence(training_request):
    chunk = {
        **training_request.selected_sources[0].model_dump(),
        "chunk_id": "technical:1",
        "text": "Use a tray or a rack. Protect exposed parts from dust.",
        "title": "Technical fixture",
        "source_pages": [2],
        "url": "https://example.com/technical.pdf",
        "source_item_refs": ["#/texts/1"],
    }
    return {("technical", "a", "a" * 64, "technical:1"): chunk}


@pytest.fixture
def plan(evidence):
    chunk = next(iter(evidence.values()))
    citation = {k: chunk[k] for k in SourceCitation.model_fields if k in chunk}
    return TrainingPlan.model_validate(
        {
            "title": "Technical draft",
            "overview": "For review",
            "learning_objectives": ["Prepare"],
            "modules": [
                {
                    "title": "Preparation",
                    "estimated_duration_minutes": 10,
                    "slides": [
                        {
                            "title": "Methods",
                            "key_teaching_points": [
                                "Use a tray or a rack; protect exposed parts from dust.",
                                "A tray is mandatory and racks are forbidden.",
                            ],
                            "citations": [citation],
                        }
                    ],
                }
            ],
            "evidence_gaps": ["No inspection guidance was retrieved."],
        }
    )


def review(first=True, second=False):
    return GroundingReview(
        points=[
            PointReview(
                point_id=f"0:0:{index}",
                source_conditions=["Use a tray or a rack."],
                missing_conditions=[] if supported else ["The rack option must remain available."],
                evidence_sufficient=True,
                supported=supported,
                reason="Supported" if supported else "The claim turns an option into a requirement",
            )
            for index, supported in enumerate([first, second])
        ]
    )


@pytest.fixture
def proposal(plan):
    revised = plan.model_copy(deep=True)
    revised.modules[0].slides[0].key_teaching_points[1] = (
        "Use a tray or a rack, with exposed parts protected from dust."
    )
    return revised


@pytest.fixture
def model():
    return MagicMock(spec=ChatOpenAI, model_name="technical-mock", reasoning_effort=None)


def test_feedback_retains_rejected_text_reasons_and_original_excerpts(plan, evidence):
    slides = prepare_review(plan, evidence)
    feedback = collect_revision_feedback(slides, review())
    assert set(feedback) == {"0:0:1"}
    assert feedback["0:0:1"]["text"] == plan.modules[0].slides[0].key_teaching_points[1]
    assert feedback["0:0:1"]["feedback"] == review().points[1].model_dump()
    assert feedback["0:0:1"]["source_excerpts"] == list(evidence.values())
    assert len(collect_revision_feedback(prepare_review(plan, {}), GroundingReview(points=[]))) == 2


def test_only_rejected_slots_change_and_supported_text_and_citations_are_preserved(plan, proposal):
    original = plan.model_dump()
    proposal.modules[0].slides[0].key_teaching_points[0] = "Unapproved rewrite of a passing point."
    proposal.modules[0].slides[0].citations = []
    proposal.modules[0].estimated_duration_minutes = 999
    proposal.title = "Unapproved replacement title"
    revised = apply_training_revisions(plan, proposal, {"0:0:1"})
    assert (
        revised.modules[0].slides[0].key_teaching_points[0]
        == original["modules"][0]["slides"][0]["key_teaching_points"][0]
    )
    assert (
        revised.modules[0].slides[0].key_teaching_points[1]
        == proposal.modules[0].slides[0].key_teaching_points[1]
    )
    assert revised.modules[0].slides[0].citations == plan.modules[0].slides[0].citations
    assert revised.modules[0].estimated_duration_minutes == 10
    assert revised.title == plan.title
    assert plan.model_dump() == original


@pytest.mark.parametrize("level", ["module", "slide", "point"])
def test_changed_structure_is_rejected_without_mutating_original(plan, proposal, level):
    original = plan.model_dump()
    if level == "module":
        proposal.modules.append(proposal.modules[0].model_copy(deep=True))
    elif level == "slide":
        proposal.modules[0].slides.append(proposal.modules[0].slides[0].model_copy(deep=True))
    else:
        proposal.modules[0].slides[0].key_teaching_points.append("Extra point")
    with pytest.raises(ValueError, match="preserve module, slide and point counts"):
        apply_training_revisions(plan, proposal, {"0:0:1"})
    assert plan.model_dump() == original


def test_one_revision_and_one_reverification_preserve_audit_and_make_no_retrieval_calls(
    monkeypatch, training_request, evidence, plan, proposal, model, tmp_path
):
    original = plan.model_dump()
    generate = MagicMock(return_value=(plan, evidence))
    monkeypatch.setattr(training_agent, "generate_training_draft", generate)
    retrieve = MagicMock(side_effect=AssertionError("Revision cannot retrieve"))
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    model.with_structured_output.return_value.invoke.side_effect = [
        review(),
        proposal,
        review(second=True),
    ]
    audit_path = tmp_path / "audit.json"
    result = training_agent.design_training(
        training_request, MagicMock(), model, audit_path=audit_path
    )
    assert len(result.modules[0].slides[0].key_teaching_points) == 2
    assert (
        result.modules[0].slides[0].key_teaching_points[0]
        == plan.modules[0].slides[0].key_teaching_points[0]
    )
    assert result.modules[0].estimated_duration_minutes == 10
    assert result.overview.startswith("Incomplete draft:")
    assert result.learning_objectives == plan.learning_objectives
    assert [call.args[0] for call in model.with_structured_output.call_args_list] == [
        GroundingReview,
        TrainingPlan,
        GroundingReview,
    ]
    generate.assert_called_once()
    retrieve.assert_not_called()
    audit = json.loads(audit_path.read_text())
    assert audit["revision_attempts"] == 1
    assert audit["original_plan"] == original
    assert audit["evidence"] == list(evidence.values())
    assert audit["initial_review"] == review().model_dump()
    assert audit["final_review"] == review(second=True).model_dump()
    assert audit["final_plan"] == result.model_dump()
    assert plan.model_dump() == original
    revision_messages = model.with_structured_output.return_value.invoke.call_args_list[1].args[0]
    payload = json.loads(revision_messages[1][1])
    assert payload["available_evidence"] == list(evidence.values())
    assert set(payload["rejected_points"]) == {"0:0:1"}


def test_no_revision_if_all_points_pass(
    monkeypatch, training_request, evidence, plan, model, tmp_path
):
    monkeypatch.setattr(
        training_agent, "generate_training_draft", MagicMock(return_value=(plan, evidence))
    )
    model.with_structured_output.return_value.invoke.return_value = review(second=True)
    result = training_agent.design_training(
        training_request, MagicMock(), model, audit_path=tmp_path / "audit.json"
    )
    model.with_structured_output.return_value.invoke.assert_called_once()
    assert result.modules[0].estimated_duration_minutes == 10
    assert json.loads((tmp_path / "audit.json").read_text())["revision_attempts"] == 0


def test_remaining_rejections_are_removed_without_another_revision(
    monkeypatch, training_request, evidence, plan, proposal, model, tmp_path
):
    monkeypatch.setattr(
        training_agent, "generate_training_draft", MagicMock(return_value=(plan, evidence))
    )
    model.with_structured_output.return_value.invoke.side_effect = [review(), proposal, review()]
    result = training_agent.design_training(
        training_request, MagicMock(), model, audit_path=tmp_path / "audit.json"
    )
    assert len(result.modules[0].slides[0].key_teaching_points) == 1
    assert any(
        proposal.modules[0].slides[0].key_teaching_points[1] in gap for gap in result.evidence_gaps
    )
    assert model.with_structured_output.return_value.invoke.call_count == 3


def test_initially_empty_verified_content_can_be_repaired_before_filtering(
    monkeypatch, training_request, evidence, plan, proposal, model, tmp_path
):
    monkeypatch.setattr(
        training_agent, "generate_training_draft", MagicMock(return_value=(plan, evidence))
    )
    proposal.modules[0].slides[0].key_teaching_points[0] = "Use a tray or a rack."
    model.with_structured_output.return_value.invoke.side_effect = [
        review(False, False),
        proposal,
        review(True, True),
    ]
    result = training_agent.design_training(
        training_request, MagicMock(), model, audit_path=tmp_path / "audit.json"
    )
    assert len(result.modules[0].slides[0].key_teaching_points) == 2
    assert model.with_structured_output.return_value.invoke.call_count == 3


def test_missing_evidence_skips_revision_and_preserves_failed_run(
    monkeypatch, training_request, plan, model, tmp_path
):
    monkeypatch.setattr(
        training_agent, "generate_training_draft", MagicMock(return_value=(plan, {}))
    )
    with pytest.raises(ValueError, match="No supported training plan"):
        training_agent.design_training(
            training_request, MagicMock(), model, audit_path=tmp_path / "audit.json"
        )
    model.with_structured_output.assert_not_called()
    audit = json.loads((tmp_path / "audit.json").read_text())
    assert audit["revision_attempts"] == 0
    assert audit["evidence"] == []
    assert audit["original_plan"] == plan.model_dump()


@pytest.mark.parametrize("bad_response", [None, {}, RuntimeError("Provider unavailable")])
def test_invalid_or_failed_revision_is_not_retried_and_initial_audit_survives(
    monkeypatch, training_request, evidence, plan, model, tmp_path, bad_response
):
    monkeypatch.setattr(
        training_agent, "generate_training_draft", MagicMock(return_value=(plan, evidence))
    )
    model.with_structured_output.return_value.invoke.side_effect = [review(), bad_response]
    with pytest.raises((ValueError, RuntimeError)):
        training_agent.design_training(
            training_request, MagicMock(), model, audit_path=tmp_path / "audit.json"
        )
    assert model.with_structured_output.return_value.invoke.call_count == 2
    audit = json.loads((tmp_path / "audit.json").read_text())
    assert audit["revision_attempts"] == 1
    assert audit["initial_review"] == review().model_dump()
    assert "final_plan" not in audit


def test_fabricated_revision_citations_cannot_expand_evidence(
    monkeypatch, training_request, evidence, plan, proposal, model, tmp_path
):
    monkeypatch.setattr(
        training_agent, "generate_training_draft", MagicMock(return_value=(plan, evidence))
    )
    proposal.modules[0].slides[0].citations = [
        SourceCitation(
            source_id="unselected",
            edition="b",
            pdf_sha256="b" * 64,
            chunk_id="invented",
        )
    ]
    model.with_structured_output.return_value.invoke.side_effect = [
        review(),
        proposal,
        review(True, True),
    ]
    result = training_agent.design_training(
        training_request, MagicMock(), model, audit_path=tmp_path / "audit.json"
    )
    assert result.modules[0].slides[0].citations == plan.modules[0].slides[0].citations
    audit = json.loads((tmp_path / "audit.json").read_text())
    assert audit["evidence"] == list(evidence.values())
    assert any("Unretrieved citation" in gap for gap in result.evidence_gaps)


def test_reverification_can_reject_a_previously_passing_point_without_bypassing_checks(
    monkeypatch, training_request, evidence, plan, proposal, model, tmp_path
):
    monkeypatch.setattr(
        training_agent, "generate_training_draft", MagicMock(return_value=(plan, evidence))
    )
    model.with_structured_output.return_value.invoke.side_effect = [
        review(),
        proposal,
        review(first=False, second=True),
    ]
    result = training_agent.design_training(
        training_request, MagicMock(), model, audit_path=tmp_path / "audit.json"
    )
    points = result.modules[0].slides[0].key_teaching_points
    assert points == [proposal.modules[0].slides[0].key_teaching_points[1]]
    assert any(
        plan.modules[0].slides[0].key_teaching_points[0] in gap for gap in result.evidence_gaps
    )
    assert model.with_structured_output.return_value.invoke.call_count == 3


@pytest.mark.parametrize(
    "change", [{"evidence_sufficient": False}, {"missing_conditions": ["Missing scope"]}]
)
def test_positive_support_verdict_does_not_hide_reported_evidence_gaps(plan, evidence, change):
    initial = review(second=True)
    initial.points[0] = initial.points[0].model_copy(update=change)
    feedback = collect_revision_feedback(prepare_review(plan, evidence), initial)
    assert set(feedback) == {"0:0:0"}


@pytest.mark.parametrize("level", ["module", "slide", "point"])
def test_changed_revision_structure_keeps_only_initially_verified_content(
    monkeypatch, training_request, evidence, plan, proposal, model, tmp_path, level
):
    original = plan.model_dump()
    if level == "module":
        proposal.modules.append(proposal.modules[0].model_copy(deep=True))
    elif level == "slide":
        proposal.modules[0].slides.append(proposal.modules[0].slides[0].model_copy(deep=True))
    else:
        proposal.modules[0].slides[0].key_teaching_points.pop()
    generate = MagicMock(return_value=(plan, evidence))
    monkeypatch.setattr(training_agent, "generate_training_draft", generate)
    model.with_structured_output.return_value.invoke.side_effect = [review(), proposal]
    audit_path = tmp_path / "audit.json"

    result = training_agent.design_training(
        training_request, MagicMock(), model, audit_path=audit_path
    )

    slide = result.modules[0].slides[0]
    assert slide.key_teaching_points == [plan.modules[0].slides[0].key_teaching_points[0]]
    assert slide.citations == plan.modules[0].slides[0].citations
    assert result.overview.startswith("Incomplete draft:")
    assert result.modules[0].estimated_duration_minutes is None
    assert any(plan.modules[0].slides[0].key_teaching_points[1] in g for g in result.evidence_gaps)
    assert plan.model_dump() == original
    generate.assert_called_once()
    # No retry or re-verification: the rejected proposal never changed the draft.
    assert model.with_structured_output.return_value.invoke.call_count == 2
    audit = json.loads(audit_path.read_text())
    assert audit["revision_attempts"] == 1
    assert audit["proposed_plan"] == proposal.model_dump()
    assert audit["revision_error"] == "Revision must preserve module, slide and point counts"
    assert audit["final_review"] == audit["initial_review"] == review().model_dump()
    assert audit["final_plan"] == result.model_dump()
    assert "revised_plan" not in audit


def test_invalid_revision_does_not_allow_a_plan_with_no_verified_content(
    monkeypatch, training_request, evidence, plan, proposal, model, tmp_path
):
    monkeypatch.setattr(
        training_agent, "generate_training_draft", MagicMock(return_value=(plan, evidence))
    )
    proposal.modules[0].slides[0].key_teaching_points.pop()
    model.with_structured_output.return_value.invoke.side_effect = [review(False, False), proposal]
    audit_path = tmp_path / "audit.json"
    with pytest.raises(ValueError, match="No supported training plan"):
        training_agent.design_training(training_request, MagicMock(), model, audit_path=audit_path)
    audit = json.loads(audit_path.read_text())
    assert "revision_error" in audit
    assert "final_plan" not in audit
    assert model.with_structured_output.return_value.invoke.call_count == 2
