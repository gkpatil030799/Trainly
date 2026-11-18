"""Import existing vectors and retrieve chunks using official LangChain APIs."""

import json
import os
from typing import cast
from uuid import NAMESPACE_URL, uuid5

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_postgres.v2.indexes import DistanceStrategy
from sqlalchemy import URL

from trainly.embeddings import DIMENSIONS, MODEL

TABLE_NAME = "trainly_vectors"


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
    return PGVectorStore.create_sync(
        engine=engine,
        table_name=TABLE_NAME,
        schema_name=schema_name,
        embedding_service=embedding_service,
        distance_strategy=DistanceStrategy.COSINE_DISTANCE,
    )


def import_embeddings(store: PGVectorStore, chunks: list[dict[str, object]]) -> list[str]:
    texts, vectors, metadata, ids = [], [], [], []
    for chunk in chunks:
        if chunk["embedding_model"] != MODEL:
            raise ValueError("Stored embedding model does not match the query model")
        vector = chunk["embedding"]
        if not isinstance(vector, list) or len(vector) != DIMENSIONS:
            raise ValueError("Stored embedding must contain 1,536 dimensions")
        identity = [chunk["source_id"], chunk["pdf_sha256"], chunk["chunk_id"]]
        ids.append(str(uuid5(NAMESPACE_URL, json.dumps(identity))))
        texts.append(cast(str, chunk["text"]))
        vectors.append(cast(list[float], vector))
        metadata.append(
            {key: value for key, value in chunk.items() if key not in ("text", "embedding")}
        )
    return store.add_embeddings(texts=texts, embeddings=vectors, metadatas=metadata, ids=ids)


def retrieve_chunks(
    question: str,
    store: PGVectorStore,
    top_k: int = 5,
    edition: str | None = None,
    *,
    source_versions: list[dict[str, str]] | None = None,
) -> list[dict[str, object]]:
    """Search with optional exact source/edition/PDF-hash restrictions before Top-K."""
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
    matches = store.similarity_search_with_relevance_scores(question, k=top_k, filter=filters)
    return [
        {**document.metadata, "text": document.page_content, "similarity": score}
        for document, score in matches
    ]
