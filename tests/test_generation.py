"""Check generation with technical evidence and mocked LangChain responses."""

import copy
import json
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from trainly import generation


@pytest.fixture
def chunks():
    return [
        {
            "title": "Technical fixture",
            "edition": "test",
            "source_pages": [2],
            "chunk_id": "technical:1",
            "source_id": "technical",
            "pdf_sha256": "a" * 64,
            "text": "Disconnect the fixture before cleaning.",
            "section_headings": ["Cleaning"],
            "url": "https://example.com/technical.pdf",
            "context_uncertain": False,
            "missing_page_references": False,
            "source_item_refs": ["#/texts/0"],
            "batch_file": "technical/pages-0001-0025.json",
        }
    ]


@pytest.fixture
def model():
    chat = MagicMock(spec=ChatOpenAI)
    chat.model_name = "configured-test-model"
    chat.temperature = 0
    chat.max_tokens = 600
    chat.invoke.return_value = AIMessage(
        content="Disconnect the fixture before cleaning. [S1]",
        usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
    )
    return chat


def test_formats_evidence_and_preserves_original_citation_metadata(chunks):
    before = copy.deepcopy(chunks)
    evidence, sources = generation.format_evidence(chunks)
    assert json.loads(evidence)[0]["text"] == chunks[0]["text"]
    assert json.loads(evidence)[0]["label"] == "[S1]"
    for key, value in sources["[S1]"].items():
        assert value == chunks[0][key]
    assert chunks == before


def test_generation_passes_question_and_evidence_as_data_without_retrieving(
    chunks, model, monkeypatch
):
    retrieve = MagicMock(side_effect=AssertionError("Generation must not retrieve"))
    monkeypatch.setattr(generation, "retrieve_chunks", retrieve)
    evidence, _ = generation.format_evidence(chunks)
    response = generation.generate_answer("How is the fixture cleaned?", evidence, model)
    assert response is model.invoke.return_value
    system, human = model.invoke.call_args.args[0]
    assert system == ("system", generation.SYSTEM_PROMPT)
    assert "How is the fixture cleaned?" in human[1]
    assert evidence in human[1]
    retrieve.assert_not_called()


def test_workflow_reuses_retrieval_filters_and_returns_source_backed_answer(
    chunks, model, monkeypatch
):
    retrieve = MagicMock(return_value=chunks)
    monkeypatch.setattr(generation, "retrieve_chunks", retrieve)
    store = MagicMock()
    result = generation.answer_question(
        "How is the fixture cleaned?", store, model, top_k=3, edition="test"
    )
    retrieve.assert_called_once_with("How is the fixture cleaned?", store, top_k=3, edition="test")
    assert result["answer"] == "Disconnect the fixture before cleaning. [S1]"
    assert result["sources"][0]["chunk_id"] == chunks[0]["chunk_id"]
    assert result["sources"][0]["title"] == chunks[0]["title"]
    assert result["sources"][0]["source_pages"] == [2]
    assert result["usage"]["total_tokens"] == 30
    assert result["requested_model"] == "configured-test-model"
    assert not result["insufficient_evidence"]


def test_empty_retrieval_returns_insufficient_evidence_without_model_call(model, monkeypatch):
    monkeypatch.setattr(generation, "retrieve_chunks", MagicMock(return_value=[]))
    result = generation.answer_question("Technical question?", MagicMock(), model)
    assert result["answer"] == generation.INSUFFICIENT_ANSWER
    assert result["sources"] == [] and result["insufficient_evidence"]
    assert not result["llm_called"]
    model.invoke.assert_not_called()


def test_irrelevant_evidence_allows_model_to_acknowledge_missing_information(
    chunks, model, monkeypatch
):
    monkeypatch.setattr(generation, "retrieve_chunks", MagicMock(return_value=chunks))
    model.invoke.return_value = AIMessage(
        content="The retrieved evidence is insufficient to answer the question about payroll. "
        "No payroll policy is included."
    )
    result = generation.answer_question("What is the payroll policy?", MagicMock(), model)
    assert result["insufficient_evidence"] and result["sources"] == []


def test_citation_mapping_rejects_unknown_sources_and_deduplicates_labels(chunks):
    _, sources = generation.format_evidence(chunks)
    assert len(generation.resolve_sources("Technical statement. [S1] [S1]", sources)) == 1
    with pytest.raises(ValueError, match="not provided"):
        generation.resolve_sources("Invented citation. [S99]", sources)


@pytest.mark.parametrize("answer", ["", "A factual answer without citations."])
def test_empty_or_uncited_answers_are_not_presented_as_grounded(chunks, model, monkeypatch, answer):
    monkeypatch.setattr(generation, "retrieve_chunks", MagicMock(return_value=chunks))
    model.invoke.return_value = AIMessage(content=answer)
    with pytest.raises(ValueError):
        generation.answer_question("Technical question?", MagicMock(), model)


def test_uncertainty_is_preserved_and_provider_errors_propagate(chunks, model, monkeypatch):
    chunks[0]["context_uncertain"] = True
    monkeypatch.setattr(generation, "retrieve_chunks", MagicMock(return_value=chunks))
    result = generation.answer_question("Technical question?", MagicMock(), model)
    assert result["context_uncertain"] and result["sources"][0]["context_uncertain"]
    model.invoke.side_effect = RuntimeError("Model unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        generation.answer_question("Technical question?", MagicMock(), model)


def test_answer_workflow_uses_semantic_default_12_without_override(model, monkeypatch):
    retrieve = MagicMock(return_value=[])
    monkeypatch.setattr(generation, "retrieve_chunks", retrieve)
    store = MagicMock()
    generation.answer_question("Technical question?", store, model)
    retrieve.assert_called_once_with("Technical question?", store, top_k=12, edition=None)
    model.invoke.assert_not_called()
