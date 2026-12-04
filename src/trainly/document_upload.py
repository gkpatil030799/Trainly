"""Connect a registered upload to existing processing and knowledge-base membership."""

import asyncio

from openai import OpenAI

from trainly.knowledge_base_documents import assign_document_to_knowledge_base
from trainly.knowledge_bases import list_knowledge_bases
from trainly.pipeline import process_uploaded_document, setup_vector_store
from trainly.retrieval import create_engine
from trainly.tracing import trace_operation


@trace_operation("document.process-and-associate")
def process_and_associate_upload(
    source_id: str, knowledge_base_id: str, schema_name: str
) -> dict[str, object]:
    """Run in a worker thread; only associate after processing returns successfully."""
    if not any(
        record["knowledge_base_id"] == knowledge_base_id for record in list_knowledge_bases()
    ):
        raise ValueError("The selected knowledge base no longer exists")
    engine = create_engine()
    try:
        store = setup_vector_store(engine, schema_name)
        with OpenAI() as client:
            result = process_uploaded_document(source_id, store, client)
        assign_document_to_knowledge_base(knowledge_base_id, source_id)
        return result
    finally:
        asyncio.run(engine.close())
