"""Evidence retrieval bound to the user's selected document versions."""

from langchain_core.tools import BaseTool, tool
from langchain_postgres import PGVectorStore

from trainly.retrieval import retrieve_chunks
from trainly.training_design import SourceVersion


def create_retrieval_tool(store: PGVectorStore, selected_sources: list[SourceVersion]) -> BaseTool:
    """Bind source restrictions in Python; tool arguments cannot change the selection."""
    if not selected_sources:
        raise ValueError("Select at least one document version")
    versions = [
        {"source_id": source.source_id, "edition": source.edition, "pdf_sha256": source.pdf_sha256}
        for source in selected_sources
    ]
    allowed = {(source.source_id, source.edition, source.pdf_sha256) for source in selected_sources}

    @tool(response_format="content_and_artifact")
    def retrieve_training_evidence(
        query: str, top_k: int = 5
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        """Find evidence only in selected document versions.

        Use focused queries for the topic, then targeted follow-up queries for
        missing definitions, conditions or referenced provisions before drafting.
        """
        chunks = retrieve_chunks(query, store, top_k=top_k, source_versions=versions)
        if any(
            (chunk.get("source_id"), chunk.get("edition"), chunk.get("pdf_sha256")) not in allowed
            for chunk in chunks
        ):
            raise ValueError("Retrieved evidence includes an unselected document version")
        return chunks, chunks

    return retrieve_training_evidence
