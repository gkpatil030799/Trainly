"""Evidence retrieval bound to the user's selected document versions."""

from langchain_core.tools import BaseTool, tool
from langchain_postgres import PGVectorStore

from trainly.config import DEFAULT_CONTINUATION_TOP_K, DEFAULT_SEMANTIC_TOP_K
from trainly.retrieval import retrieve_chunks, retrieve_following_chunks
from trainly.training_design import SourceCitation, SourceVersion


def create_retrieval_tool(store: PGVectorStore, selected_sources: list[SourceVersion]) -> BaseTool:
    """Bind source restrictions in Python; tool arguments cannot change the selection."""
    if not selected_sources:
        raise ValueError("Select at least one document version")
    versions = [
        {"source_id": source.source_id, "edition": source.edition, "pdf_sha256": source.pdf_sha256}
        for source in selected_sources
    ]
    allowed = {(source.source_id, source.edition, source.pdf_sha256) for source in selected_sources}

    @tool(
        response_format="content_and_artifact",
        description=f"""Find evidence only in selected document versions.

        When top_k is omitted, semantic searches return up to {DEFAULT_SEMANTIC_TOP_K}
        chunks; continuation reads return up to {DEFAULT_CONTINUATION_TOP_K} chunks.
        Explicit top_k values override the corresponding default.
        Use focused queries for the topic, then targeted follow-up queries for
        missing definitions, conditions or referenced provisions before drafting.
        For complete timelines or ordered lists, supply continue_from with an
        exact source citation to read the NEXT top_k chunks in source order.
        This follows stored links without a semantic search; query is used only
        when continue_from is omitted. Inspect section boundaries in the results.
        """,
    )
    def retrieve_training_evidence(
        query: str = "",
        top_k: int | None = None,
        continue_from: SourceCitation | None = None,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        """Retrieve evidence with the selected mode's default or an explicit limit."""
        if continue_from is not None:
            if (
                continue_from.source_id,
                continue_from.edition,
                continue_from.pdf_sha256,
            ) not in allowed:
                raise ValueError("Continuation requires a selected document version")
            chunks = retrieve_following_chunks(
                continue_from,
                store,
                top_k=DEFAULT_CONTINUATION_TOP_K if top_k is None else top_k,
            )
        else:
            chunks = retrieve_chunks(
                query,
                store,
                top_k=DEFAULT_SEMANTIC_TOP_K if top_k is None else top_k,
                source_versions=versions,
            )
        if any(
            (chunk.get("source_id"), chunk.get("edition"), chunk.get("pdf_sha256")) not in allowed
            for chunk in chunks
        ):
            raise ValueError("Retrieved evidence includes an unselected document version")
        return chunks, chunks

    return retrieve_training_evidence
