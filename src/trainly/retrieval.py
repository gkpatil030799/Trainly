"""Import existing vectors and retrieve chunks using official LangChain APIs."""

import json
import os
from collections.abc import Mapping
from typing import cast
from uuid import NAMESPACE_URL, uuid5

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_postgres.v2.indexes import DistanceStrategy
from sqlalchemy import URL

from trainly.config import DEFAULT_CONTINUATION_TOP_K, DEFAULT_SEMANTIC_TOP_K, retrieval_mode
from trainly.embeddings import DIMENSIONS, MODEL, AsyncTracedEmbeddingClient, TracedEmbeddingClient
from trainly.hybrid_retrieval import register_store, retrieve_hybrid
from trainly.tracing import trace_operation
from trainly.training_design import SourceCitation
from trainly.training_validation import citation_key, source_citation

TABLE_NAME = "trainly_vectors"


def chunk_vector_id(chunk: Mapping[str, object]) -> str:
    identity = [chunk["source_id"], chunk["pdf_sha256"], chunk["chunk_id"]]
    return str(uuid5(NAMESPACE_URL, json.dumps(identity)))


def create_engine() -> PGEngine:
    url = URL.create(
        "postgresql+psycopg",
        username=os.getenv("POSTGRES_USER", "trainly"),
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "trainly"),
    )
    return PGEngine.from_connection_string(url=url)


def initialize_vector_table(engine: PGEngine, schema_name: str) -> None:
    engine.init_vectorstore_table(
        table_name=TABLE_NAME, vector_size=DIMENSIONS, schema_name=schema_name
    )


def create_vector_store(
    engine: PGEngine, schema_name: str, embedding_service: Embeddings | None = None
) -> PGVectorStore:
    if embedding_service is None:
        embedding_service = OpenAIEmbeddings(model=MODEL, dimensions=DIMENSIONS)
        embedding_service.client = TracedEmbeddingClient(embedding_service.client)
        embedding_service.async_client = AsyncTracedEmbeddingClient(embedding_service.async_client)
    store = PGVectorStore.create_sync(
        engine=engine,
        table_name=TABLE_NAME,
        schema_name=schema_name,
        embedding_service=embedding_service,
        distance_strategy=DistanceStrategy.COSINE_DISTANCE,
    )
    register_store(store, engine, schema_name, TABLE_NAME)
    return store


@trace_operation("document.index")
def import_embeddings(store: PGVectorStore, chunks: list[dict[str, object]]) -> list[str]:
    texts, vectors, metadata, ids = [], [], [], []
    for chunk in chunks:
        if chunk["embedding_model"] != MODEL:
            raise ValueError("Stored embedding model does not match the query model")
        vector = chunk["embedding"]
        if not isinstance(vector, list) or len(vector) != DIMENSIONS:
            raise ValueError("Stored embedding must contain 1,536 dimensions")
        ids.append(chunk_vector_id(chunk))
        texts.append(cast(str, chunk["text"]))
        vectors.append(cast(list[float], vector))
        metadata.append(
            {key: value for key, value in chunk.items() if key not in ("text", "embedding")}
        )
    return store.add_embeddings(texts=texts, embeddings=vectors, metadatas=metadata, ids=ids)


@trace_operation("retrieval.exact")
def retrieve_cited_chunks(
    citations: list[SourceCitation], store: PGVectorStore
) -> list[dict[str, object]]:
    """Fetch exact stored chunks and require every requested document-version identity."""
    requested = {citation_key(citation): citation for citation in citations}
    if not requested:
        return []
    ids = [chunk_vector_id(citation.model_dump()) for citation in requested.values()]
    documents = store.get_by_ids(ids)
    chunks = {}
    for document in documents:
        key = citation_key(source_citation(document.metadata))
        if key not in requested or key in chunks:
            raise ValueError("Stored chunk does not match the requested citation identities")
        if not document.page_content.strip():
            raise ValueError("The cited stored chunk has no source text")
        chunks[key] = {**document.metadata, "text": document.page_content}
    if set(chunks) != set(requested):
        raise ValueError("One or more cited document-version chunks are missing from the index")
    return [chunks[key] for key in requested]


@trace_operation("retrieval.continue")
def retrieve_following_chunks(
    anchor: SourceCitation,
    store: PGVectorStore,
    top_k: int = DEFAULT_CONTINUATION_TOP_K,
) -> list[dict[str, object]]:
    """Read the next indexed source chunks using verified links, without embeddings."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("Top-K must be a positive integer")
    current = retrieve_cited_chunks([anchor], store)[0]
    if type(current.get("chunk_order")) is not int or cast(int, current["chunk_order"]) < 1:
        raise ValueError("Source continuation unavailable: indexed chunk order is missing")
    seen = {anchor.chunk_id}
    chunks = []
    for _ in range(top_k):
        if "next_chunk_id" not in current:
            raise ValueError("Source continuation unavailable: indexed chunk links are missing")
        next_id = current["next_chunk_id"]
        if next_id is None:
            break
        if not isinstance(next_id, str) or not next_id.strip() or next_id in seen:
            raise ValueError("Invalid or cyclic source continuation link")
        citation = SourceCitation(
            source_id=anchor.source_id,
            edition=anchor.edition,
            pdf_sha256=anchor.pdf_sha256,
            chunk_id=next_id,
        )
        following = retrieve_cited_chunks([citation], store)[0]
        if (
            following.get("previous_chunk_id") != current["chunk_id"]
            or type(current.get("chunk_order")) is not int
            or type(following.get("chunk_order")) is not int
            or cast(int, following["chunk_order"]) != cast(int, current["chunk_order"]) + 1
        ):
            raise ValueError("Inconsistent indexed source continuation links")
        chunks.append(following)
        seen.add(next_id)
        current = following
    return chunks


@trace_operation("retrieval.search")
def retrieve_chunks(
    question: str,
    store: PGVectorStore,
    top_k: int = DEFAULT_SEMANTIC_TOP_K,
    edition: str | None = None,
    *,
    source_versions: list[dict[str, str]] | None = None,
) -> list[dict[str, object]]:
    """Search with exact source restrictions using the configured retrieval mode."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("Top-K must be a positive integer")
    if not question.strip():
        raise ValueError("Question must not be empty")
    filters: dict[str, object] = {"embedding_model": MODEL}
    if edition is not None:
        filters["edition"] = edition
    if source_versions is not None:
        if not source_versions:
            return []
        selected = [
            {
                "source_id": version["source_id"],
                "edition": version["edition"],
                "pdf_sha256": version["pdf_sha256"],
            }
            for version in source_versions
        ]
        filters = {"$and": [filters, {"$or": selected}]}
    if retrieval_mode() == "hybrid":
        return retrieve_hybrid(question, store, top_k, filters)
    matches = store.similarity_search_with_relevance_scores(question, k=top_k, filter=filters)
    return [
        {**document.metadata, "text": document.page_content, "similarity": score}
        for document, score in matches
    ]
