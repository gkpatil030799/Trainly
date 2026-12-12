"""Check tool restrictions without invoking an LLM or generation layer."""

import json
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from trainly import training_tools
from trainly.training_design import SourceVersion
from trainly.training_validation import source_citation


@pytest.fixture
def selected():
    return [SourceVersion(source_id="technical-a", edition="revision-a", pdf_sha256="a" * 64)]


@pytest.fixture
def chunks(selected):
    return [
        {
            **selected[0].model_dump(),
            "title": "Technical fixture",
            "text": "Fixture evidence.",
            "chunk_id": "technical:1",
            "source_pages": [2],
            "section_headings": ["Technical"],
            "source_item_refs": ["#/texts/0"],
            "batch_file": "technical/pages-0001-0025.json",
            "context_uncertain": True,
            "missing_page_references": False,
        }
    ]


def test_tool_uses_existing_retrieval_and_preserves_all_citation_metadata(
    monkeypatch, selected, chunks
):
    retrieve = MagicMock(return_value=chunks)
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    store = MagicMock()
    search = training_tools.create_retrieval_tool(store, selected)
    assert set(search.args) == {"query", "top_k", "continue_from"}
    assert search.invoke({"query": "Technical question?", "top_k": 3}) == chunks
    retrieve.assert_called_once_with(
        "Technical question?", store, top_k=3, source_versions=[selected[0].model_dump()]
    )


def test_tool_call_messages_keep_source_data_serializable(monkeypatch, selected, chunks):
    monkeypatch.setattr(training_tools, "retrieve_chunks", MagicMock(return_value=chunks))
    search = training_tools.create_retrieval_tool(MagicMock(), selected)
    result = search.invoke(
        {
            "type": "tool_call",
            "id": "technical-call",
            "name": search.name,
            "args": {"query": "Technical question?"},
        }
    )
    assert isinstance(result, ToolMessage)
    assert json.loads(result.content) == chunks
    assert result.artifact == chunks


@pytest.mark.parametrize(
    "change",
    [
        {"source_id": "another-document"},
        {"edition": "revision-b"},
        {"pdf_sha256": "b" * 64},
    ],
)
def test_mismatched_backend_results_fail_closed(monkeypatch, selected, chunks, change):
    monkeypatch.setattr(
        training_tools, "retrieve_chunks", MagicMock(return_value=[{**chunks[0], **change}])
    )
    search = training_tools.create_retrieval_tool(MagicMock(), selected)
    with pytest.raises(ValueError, match="unselected document version"):
        search.invoke({"query": "Technical question?"})


def test_mutating_original_selection_does_not_change_bound_restrictions(
    monkeypatch, selected, chunks
):
    retrieve = MagicMock(return_value=chunks)
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    search = training_tools.create_retrieval_tool(MagicMock(), selected)
    expected = selected[0].model_dump()
    selected.clear()
    search.invoke({"query": "Technical question?"})
    assert retrieve.call_args.kwargs["source_versions"] == [expected]


def test_tool_arguments_cannot_override_document_selection(monkeypatch, selected, chunks):
    retrieve = MagicMock(return_value=chunks)
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    search = training_tools.create_retrieval_tool(MagicMock(), selected)
    try:
        search.invoke({"query": "Technical question?", "source_versions": []})
    except ValidationError:
        retrieve.assert_not_called()
    else:
        assert retrieve.call_args.kwargs["source_versions"] == [selected[0].model_dump()]


def test_empty_selection_is_rejected_and_empty_results_remain_empty(monkeypatch, selected):
    with pytest.raises(ValueError, match="at least one"):
        training_tools.create_retrieval_tool(MagicMock(), [])
    monkeypatch.setattr(training_tools, "retrieve_chunks", MagicMock(return_value=[]))
    search = training_tools.create_retrieval_tool(MagicMock(), selected)
    assert search.invoke({"query": "Technical question?"}) == []


def test_continuation_reuses_exact_source_citation_without_embedding_query(
    monkeypatch, selected, chunks
):
    retrieve = MagicMock()
    following = MagicMock(return_value=chunks)
    monkeypatch.setattr(training_tools, "retrieve_chunks", retrieve)
    monkeypatch.setattr(training_tools, "retrieve_following_chunks", following)
    store = MagicMock()
    search = training_tools.create_retrieval_tool(store, selected)
    anchor = source_citation(chunks[0])
    result = search.invoke({"continue_from": anchor.model_dump(), "top_k": 3})
    assert result == chunks
    following.assert_called_once_with(anchor, store, top_k=3)
    retrieve.assert_not_called()


@pytest.mark.parametrize(
    "field,value", [("source_id", "other"), ("edition", "other"), ("pdf_sha256", "b" * 64)]
)
def test_continuation_cannot_change_selected_source_version(
    monkeypatch, selected, chunks, field, value
):
    following = MagicMock()
    monkeypatch.setattr(training_tools, "retrieve_following_chunks", following)
    search = training_tools.create_retrieval_tool(MagicMock(), selected)
    anchor = source_citation(chunks[0]).model_dump()
    anchor[field] = value
    with pytest.raises(ValueError, match="selected document version"):
        search.invoke({"continue_from": anchor})
    following.assert_not_called()


@pytest.mark.parametrize("continuation,expected", [(False, 12), (True, 5)])
def test_omitted_tool_limit_uses_the_correct_retrieval_mode_default(
    monkeypatch, selected, chunks, continuation, expected
):
    semantic = MagicMock(return_value=chunks)
    following = MagicMock(return_value=chunks)
    monkeypatch.setattr(training_tools, "retrieve_chunks", semantic)
    monkeypatch.setattr(training_tools, "retrieve_following_chunks", following)
    store = MagicMock()
    search = training_tools.create_retrieval_tool(store, selected)
    args = (
        {"continue_from": source_citation(chunks[0]).model_dump()}
        if continuation
        else {"query": "Technical question?"}
    )
    assert search.invoke(args) == chunks
    if continuation:
        following.assert_called_once_with(source_citation(chunks[0]), store, top_k=expected)
        semantic.assert_not_called()
    else:
        semantic.assert_called_once_with(
            "Technical question?", store, top_k=expected, source_versions=[selected[0].model_dump()]
        )
        following.assert_not_called()
    description = " ".join(search.description.split())
    assert "semantic searches return up to 12 chunks" in description
    assert "continuation reads return up to 5 chunks" in description


@pytest.mark.parametrize("top_k", [1, 5, 12, 15])
@pytest.mark.parametrize("continuation", [False, True])
def test_explicit_tool_limits_are_preserved(monkeypatch, selected, chunks, top_k, continuation):
    semantic = MagicMock(return_value=chunks)
    following = MagicMock(return_value=chunks)
    monkeypatch.setattr(training_tools, "retrieve_chunks", semantic)
    monkeypatch.setattr(training_tools, "retrieve_following_chunks", following)
    search = training_tools.create_retrieval_tool(MagicMock(), selected)
    args = {"top_k": top_k, "query": "Technical question?"}
    if continuation:
        args["continue_from"] = source_citation(chunks[0]).model_dump()
    assert search.invoke(args) == chunks
    called = following if continuation else semantic
    assert called.call_args.kwargs["top_k"] == top_k
    (semantic if continuation else following).assert_not_called()
