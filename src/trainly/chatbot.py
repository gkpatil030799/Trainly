"""A minimal Streamlit interface for the existing Trainly RAG workflow."""

import asyncio
import logging
import os
from typing import cast

import streamlit as st
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from psycopg import Error as DatabaseError
from sqlalchemy.exc import SQLAlchemyError

from trainly.generation import answer_question
from trainly.retrieval import create_engine, create_vector_store

logger = logging.getLogger(__name__)


def ask_question(
    question: str,
    schema_name: str,
    model_name: str,
    edition: str | None,
) -> dict[str, object]:
    """Call the existing RAG workflow and release the request's database resources."""
    engine = create_engine()
    try:
        store = create_vector_store(engine, schema_name)
        model = ChatOpenAI(
            model=model_name, temperature=0, max_completion_tokens=600, timeout=30, max_retries=1
        )
        return answer_question(question, store, model, edition=edition)
    finally:
        asyncio.run(engine.close())


def show_sources(sources: list[dict[str, object]]) -> None:
    """Display citations using the metadata returned by generation."""
    if not sources:
        return
    with st.expander("Sources"):
        for source in sources:
            pages = cast(list[int] | None, source.get("source_pages")) or []
            page_text = ", ".join(str(page) for page in pages) or "Not recorded"
            st.write(f"{source['label']} {source.get('title') or 'Title not recorded'}")
            st.caption(
                f"Edition: {source.get('edition') or 'Not recorded'} · PDF pages: {page_text}"
            )
            headings = cast(list[str], source.get("section_headings") or [])
            if headings:
                st.caption("Section: " + "; ".join(headings))
            st.caption(f"Chunk: {source['chunk_id']}")
            if source.get("url"):
                st.link_button("Open source document", str(source["url"]))


def show_message(message: dict[str, object]) -> None:
    """Render one stored message, including answer status and citations."""
    with st.chat_message(str(message["role"])):
        if message.get("error"):
            st.error(str(message["error"]))
        elif message["role"] == "user":
            st.write(message["content"])
        else:
            result = cast(dict[str, object], message["result"])
            st.markdown(str(result["answer"]))
            if result.get("insufficient_evidence"):
                st.info("The retrieved evidence may not fully answer this question.")
            if result.get("context_uncertain") or result.get("missing_page_references"):
                st.warning("Some source context or page references are incomplete.")
            show_sources(cast(list[dict[str, object]], result["sources"]))


def main() -> None:
    st.title("Trainly document chat")
    st.caption(
        "Ask about your documents. Questions are independent; history stays in this session."
    )
    schema_name = os.getenv("TRAINLY_VECTOR_SCHEMA")
    if not schema_name:
        st.error("Set TRAINLY_VECTOR_SCHEMA to the schema containing your existing document index.")
        return
    history = cast(list[dict[str, object]], st.session_state.setdefault("messages", []))
    for message in history:
        show_message(message)
    question = st.chat_input("Ask a question about your documents")
    if not question or not question.strip():
        return
    user_message: dict[str, object] = {"role": "user", "content": question}
    history.append(user_message)
    show_message(user_message)
    with st.spinner("Searching documents and preparing an answer…"):
        try:
            result = ask_question(
                question,
                schema_name,
                os.getenv("TRAINLY_CHAT_MODEL", "gpt-4.1-mini-2025-04-14"),
                os.getenv("TRAINLY_EDITION") or None,
            )
            reply: dict[str, object] = {"role": "assistant", "result": result}
        except (OpenAIError, DatabaseError, SQLAlchemyError, ValueError, KeyError) as error:
            logger.warning("Document chat request failed: %s", type(error).__name__)
            reply = {
                "role": "assistant",
                "error": "Unable to answer right now. Check your database "
                "and API configuration, then try again.",
            }
    history.append(reply)
    show_message(reply)


if __name__ == "__main__":
    main()
