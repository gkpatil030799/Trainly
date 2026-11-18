"""Exercise the Streamlit chat UI without making provider or database requests."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from trainly import chatbot


@pytest.fixture
def reply():
    return {
        "answer": "Disconnect the technical fixture before cleaning. [S1]",
        "sources": [
            {
                "label": "[S1]",
                "title": "Technical fixture",
                "edition": "test",
                "source_pages": [2],
                "section_headings": ["Cleaning"],
                "chunk_id": "technical:1",
                "url": "https://example.com/technical.pdf",
            }
        ],
        "insufficient_evidence": False,
        "context_uncertain": False,
        "missing_page_references": False,
    }


@pytest.fixture
def chat_app(monkeypatch, reply):
    monkeypatch.setenv("TRAINLY_VECTOR_SCHEMA", "test_schema")
    monkeypatch.setenv("TRAINLY_CHAT_MODEL", "test_model")
    monkeypatch.setenv("TRAINLY_EDITION", "test")
    ask = MagicMock(return_value=reply)
    monkeypatch.setattr(chatbot, "ask_question", ask)
    app = AppTest.from_string("from trainly.chatbot import main\nmain()")
    return app, ask


def test_chat_displays_answer_and_original_source_citations(chat_app):
    app, ask = chat_app
    app.run()
    app.chat_input[0].set_value("How is the fixture cleaned?").run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert "Disconnect the technical fixture" in " ".join(node.value for node in app.markdown)
    assert "[S1] Technical fixture" in " ".join(node.value for node in app.markdown)
    captions = " ".join(node.value for node in app.caption)
    assert "PDF pages: 2" in captions and "Edition: test" in captions
    assert "technical:1" in captions
    ask.assert_called_once_with("How is the fixture cleaned?", "test_schema", "test_model", "test")


def test_history_survives_reruns_but_only_new_question_is_sent_to_rag(chat_app):
    app, ask = chat_app
    app.run()
    app.chat_input[0].set_value("First question?").run()
    app.run()
    assert ask.call_count == 1 and len(app.chat_message) == 2
    app.chat_input[0].set_value("Second question?").run()
    assert [call.args[0] for call in ask.call_args_list] == ["First question?", "Second question?"]
    assert len(app.chat_message) == len(app.session_state["messages"]) == 4
    fresh = AppTest.from_string("from trainly.chatbot import main\nmain()").run()
    assert fresh.session_state["messages"] == []


def test_insufficient_evidence_and_uncertainty_remain_visible(chat_app, reply):
    app, _ = chat_app
    reply.update(
        answer="The retrieved evidence is insufficient to answer this question.",
        sources=[],
        insufficient_evidence=True,
        context_uncertain=True,
    )
    app.run().chat_input[0].set_value("Unrelated question?").run()
    assert not app.exception
    assert app.info and app.warning
    assert not app.expander


def test_request_failure_shows_safe_error_and_is_retained_in_history(chat_app):
    app, ask = chat_app
    ask.side_effect = ValueError("sensitive connection details")
    app.run().chat_input[0].set_value("Technical question?").run()
    assert not app.exception
    assert app.error and "sensitive" not in app.error[0].value
    assert len(app.session_state["messages"]) == 2
    app.run()
    assert ask.call_count == 1 and app.error


def test_missing_schema_shows_configuration_error_without_asking_rag(chat_app, monkeypatch):
    app, ask = chat_app
    monkeypatch.delenv("TRAINLY_VECTOR_SCHEMA")
    app.run()
    assert app.error and not app.chat_input
    ask.assert_not_called()


@pytest.mark.parametrize("fails", [False, True])
def test_question_uses_existing_rag_and_closes_engine_on_success_or_failure(
    monkeypatch, reply, fails
):
    engine = MagicMock()
    engine.close = AsyncMock()
    monkeypatch.setattr(chatbot, "create_engine", MagicMock(return_value=engine))
    store = MagicMock()
    create_store = MagicMock(return_value=store)
    monkeypatch.setattr(chatbot, "create_vector_store", create_store)
    model = MagicMock()
    monkeypatch.setattr(chatbot, "ChatOpenAI", MagicMock(return_value=model))
    answer = MagicMock(return_value=reply)
    monkeypatch.setattr(chatbot, "answer_question", answer)
    if fails:
        answer.side_effect = ValueError("Generation failed")
        with pytest.raises(ValueError):
            chatbot.ask_question("Technical question?", "test_schema", "test_model", "test")
    else:
        assert (
            chatbot.ask_question("Technical question?", "test_schema", "test_model", "test")
            == reply
        )
    create_store.assert_called_once_with(engine, "test_schema")
    answer.assert_called_once_with("Technical question?", store, model, edition="test")
    engine.close.assert_awaited_once()
