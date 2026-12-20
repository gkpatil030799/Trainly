"""Weighted RRF with a bounded, database-validated process-local BM25 cache."""

import hashlib
import json
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from threading import RLock
from typing import cast
from weakref import WeakKeyDictionary

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_postgres import PGEngine, PGVectorStore
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from trainly.config import (
    BM25_CACHE_MAX_ENTRIES,
    HYBRID_CANDIDATES,
    HYBRID_RRF_C,
    HYBRID_WEIGHTS,
)
from trainly.tracing import trace_config, trace_metadata

Signature = tuple[int, str]
CacheKey = tuple[str, str, str, str]


@dataclass(frozen=True)
class StoreScope:
    engine: PGEngine
    schema: str
    table: str


# A cache never retains a closed store/engine. A later store for the same database
# can reuse the corpus only after checking its own connection's current signature.
_scopes: WeakKeyDictionary[PGVectorStore, StoreScope] = WeakKeyDictionary()
_cache: OrderedDict[CacheKey, tuple[Signature, BM25Retriever | None]] = OrderedDict()
_lock = RLock()


def register_store(store: PGVectorStore, engine: PGEngine, schema: str, table: str) -> None:
    with _lock:
        _scopes[store] = StoreScope(engine, schema, table)


def _filter_parameters(filters: Mapping[str, object]) -> dict[str, str | None]:
    """Translate only the equality/OR shape produced by retrieve_chunks()."""
    base = filters
    versions = None
    if "$and" in filters:
        clauses = cast(list[dict[str, object]], filters["$and"])
        base = clauses[0]
        selected = cast(list[dict[str, str]], clauses[1]["$or"])
        by_identity = {json.dumps(v, sort_keys=True): v for v in selected}
        versions = [by_identity[key] for key in sorted(by_identity)]
    return {
        "base": json.dumps(base, sort_keys=True),
        "versions": json.dumps(versions, sort_keys=True) if versions is not None else None,
    }


def _table(scope: StoreScope) -> str:
    # PGEngine 0.0.19 exposes its SQLAlchemy pool through _pool. Keep that small
    # adapter here; semantic retrieval itself uses public PGVectorStore APIs.
    quote = scope.engine._pool.dialect.identifier_preparer.quote_identifier
    return f"{quote(scope.schema)}.{quote(scope.table)}"


_WHERE = """CAST(v.langchain_metadata AS jsonb) @> CAST(:base AS jsonb)
    AND (CAST(:versions AS jsonb) IS NULL OR EXISTS (
        SELECT 1 FROM jsonb_array_elements(CAST(:versions AS jsonb)) AS selected
        WHERE CAST(v.langchain_metadata AS jsonb) @> selected
    ))"""


async def _signature(
    connection: AsyncConnection, table: str, parameters: dict[str, str | None]
) -> Signature:
    result = await connection.execute(
        text(f"""SELECT count(*) AS size,
            md5(COALESCE(string_agg(concat_ws(':', v.tableoid::text,
                v.langchain_id::text, v.xmin::text, v.ctid::text), ','
                ORDER BY v.langchain_id), '')) AS version
            FROM {table} AS v WHERE {_WHERE}"""),
        parameters,
    )
    row = result.mappings().one()
    return cast(int, row["size"]), cast(str, row["version"])


async def _snapshot(
    scope: StoreScope, parameters: dict[str, str | None], known: Signature | None
) -> tuple[Signature, list[Document] | None]:
    async with scope.engine._pool.connect() as connection:
        connection = await connection.execution_options(
            isolation_level="REPEATABLE READ", postgresql_readonly=True
        )
        async with connection.begin():
            table = _table(scope)
            signature = await _signature(connection, table, parameters)
            if signature == known:
                return signature, None
            result = await connection.execute(
                text(f"""SELECT v.langchain_id::text AS id, v.content,
                    v.langchain_metadata AS metadata FROM {table} AS v WHERE {_WHERE}
                    ORDER BY v.langchain_metadata->>'source_id',
                        (v.langchain_metadata->>'chunk_order')::int,
                        v.langchain_metadata->>'chunk_id', v.langchain_id"""),
                parameters,
            )
            documents = []
            for row in result.mappings():
                metadata = cast(dict[str, object], row["metadata"])
                content = cast(str, row["content"])
                if not isinstance(metadata.get("chunk_id"), str) or not metadata["chunk_id"]:
                    raise ValueError("Indexed BM25 evidence requires a chunk_id")
                if not content.strip():
                    raise ValueError("Indexed BM25 evidence has empty source text")
                documents.append(Document(id=row["id"], page_content=content, metadata=metadata))
            return signature, documents


def _cached_bm25(
    store: PGVectorStore, filters: Mapping[str, object]
) -> tuple[StoreScope, CacheKey, Signature, BM25Retriever | None]:
    parameters = _filter_parameters(filters)
    with _lock:
        scope = _scopes.get(store)
        if scope is None:
            raise ValueError("Hybrid retrieval requires a store from create_vector_store()")
        database = hashlib.sha256(
            scope.engine._pool.url.render_as_string(hide_password=False).encode()
        ).hexdigest()
        key = (database, scope.schema, scope.table, json.dumps(parameters, sort_keys=True))
        cached = _cache.get(key)
        signature, documents = scope.engine._run_as_sync(
            _snapshot(scope, parameters, cached[0] if cached else None)
        )
        hit = cached is not None and cached[0] == signature
        if hit:
            retriever = cast(tuple[Signature, BM25Retriever | None], cached)[1]
        else:
            _cache.pop(key, None)
            # The experiment used LangChain's default str.split preprocessing.
            retriever = (
                BM25Retriever.from_documents(documents, k=HYBRID_CANDIDATES) if documents else None
            )
            _cache[key] = (signature, retriever)
        _cache.move_to_end(key)
        while len(_cache) > BM25_CACHE_MAX_ENTRIES:
            _cache.popitem(last=False)
    trace_metadata(bm25_cache_hit=hit, bm25_corpus_chunks=signature[0])
    return scope, key, signature, retriever


def _unique(documents: list[Document]) -> list[Document]:
    unique: dict[str, Document] = {}
    for document in documents:
        unique.setdefault(document.metadata["chunk_id"], document)
    return list(unique.values())


def _fuse(question: str, semantic: list[Document], keyword: list[Document]) -> list[Document]:
    return EnsembleRetriever(
        retrievers=[RunnableLambda(lambda _: semantic), RunnableLambda(lambda _: keyword)],
        weights=list(HYBRID_WEIGHTS),
        c=HYBRID_RRF_C,
        id_key="chunk_id",
    ).invoke(question, config=trace_config())


async def _missing_scores(
    scope: StoreScope, filters: Mapping[str, object], ids: list[str], embedding: list[float]
) -> dict[str, float]:
    parameters: dict[str, object] = {
        **_filter_parameters(filters),
        "ids": ids,
        "embedding": json.dumps(embedding),
    }
    async with scope.engine._pool.connect() as connection:
        result = await connection.execute(
            text(f"""SELECT v.langchain_id::text AS id,
                1 - (v.embedding <=> CAST(:embedding AS vector)) AS similarity
                FROM {_table(scope)} AS v WHERE {_WHERE}
                AND v.langchain_id::text = ANY(CAST(:ids AS text[]))"""),
            parameters,
        )
        return {cast(str, row["id"]): float(row["similarity"]) for row in result.mappings()}


async def _current_signature(scope: StoreScope, filters: Mapping[str, object]) -> Signature:
    async with scope.engine._pool.connect() as connection:
        return await _signature(connection, _table(scope), _filter_parameters(filters))


def _check_unchanged(
    scope: StoreScope, key: CacheKey, signature: Signature, filters: Mapping[str, object]
) -> None:
    if scope.engine._run_as_sync(_current_signature(scope, filters)) == signature:
        return
    with _lock:
        cached = _cache.get(key)
        if cached and cached[0] == signature:
            _cache.pop(key)
    raise RuntimeError("The indexed corpus changed during retrieval; retry the search")


def retrieve_hybrid(
    question: str, store: PGVectorStore, top_k: int, filters: dict[str, object]
) -> list[dict[str, object]]:
    scope, key, signature, retriever = _cached_bm25(store, filters)
    if retriever is None:
        _check_unchanged(scope, key, signature, filters)
        return []
    embedding = store.embeddings.embed_query(question)
    count = min(signature[0], max(HYBRID_CANDIDATES, top_k))
    scores: dict[str | None, float] = {}
    while True:
        matches = store.similarity_search_with_score_by_vector(embedding, k=count, filter=filters)
        scores.update({doc.id: 1.0 - distance for doc, distance in matches})
        semantic = _unique([doc for doc, _ in matches])
        # A shallow model copy shares the immutable index but not request-local k.
        keyword = retriever.model_copy(update={"k": count}).invoke(question, config=trace_config())
        keyword = _unique([doc.model_copy(deep=True) for doc in keyword])
        selected = _fuse(question, semantic, keyword)[:top_k]
        if len(selected) >= top_k or count == signature[0]:
            break
        count = min(signature[0], count * 2)
    if any(doc.id is None for doc in selected):
        raise ValueError("Indexed hybrid evidence is missing its vector record ID")
    missing = [cast(str, doc.id) for doc in selected if doc.id not in scores]
    if missing:
        scores.update(
            scope.engine._run_as_sync(_missing_scores(scope, filters, missing, embedding))
        )
        if any(doc.id not in scores for doc in selected):
            raise RuntimeError("Indexed evidence changed during hybrid retrieval")
    _check_unchanged(scope, key, signature, filters)
    trace_metadata(
        hybrid_candidates=count, hybrid_rrf_c=HYBRID_RRF_C, hybrid_weights=HYBRID_WEIGHTS
    )
    return [
        {**doc.metadata, "text": doc.page_content, "similarity": scores[doc.id]} for doc in selected
    ]
