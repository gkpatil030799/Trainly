# Trainly

## NiceGUI homepage and learner interface

```bash
uv sync --locked
uv run python -m trainly.learner_ui
```

Open `http://localhost:8503`. The homepage uses Trainly's blue/navy theme.
Training Modules links to the Lesson JSON configured by `TRAINLY_LESSON_PATH`
(default: `output/lesson.json`); the read-only learner is available at `/learn`.

Create/select a knowledge base and upload one PDF from the homepage. Registration
assigns a persistent source UUID; the existing processing pipeline indexes the PDF
before associating it with the selected knowledge base. Current Run shows observed
Uploaded, Processing, Indexed or Failed states, isolated to the current page.

Uploads and training generation require PostgreSQL/OpenAI configuration and
`TRAINLY_VECTOR_SCHEMA` pointing to an existing schema. Generate Training accepts
a topic, audience and duration, then runs the existing Training Design Agent through
a single-node LangGraph workflow using the selected knowledge base's recorded,
index-present source versions. It displays Running, Completed or Failed and keeps
the draft plan in current-client storage for later UI integration.

Uploaded edition metadata is not invented: a missing edition still prevents training
generation. Search, notifications, summary counts and generated-plan rendering remain
unavailable. No sample knowledge bases, plans or job progress are simulated.

See [NiceGUI setup and current limitations](docs/learner-ui.md).

## Local document chatbot

The Streamlit app calls the existing `answer_question()` workflow and displays
answers with their stored title, edition, PDF pages, section headings and chunk IDs.
Chat history stays in `st.session_state` for the current browser session. Only the
latest question is sent to RAG; earlier messages are not conversational memory.

Set the existing `OPENAI_API_KEY` and `POSTGRES_*` environment variables, then run
from the repository root:

```bash
uv sync --locked
export TRAINLY_VECTOR_SCHEMA=trainly_fda_2026_full
export TRAINLY_EDITION=2026
uv run streamlit run src/trainly/chatbot.py
```

Open **http://localhost:8501**. The schema must contain the existing LangChain vector
table; the app does not create or populate tables. `TRAINLY_VECTOR_SCHEMA` is
required. `TRAINLY_EDITION` is optional; omit it to use the retriever's default
edition behavior. `TRAINLY_CHAT_MODEL` optionally selects the chat model and
defaults to `gpt-4.1-mini-2025-04-14`. Credentials stay in the server environment.

`ask_question()` opens the existing vector store, calls RAG, and closes its engine
after each request. `show_sources()` renders citation metadata. `show_message()`
renders a chat bubble with any error, insufficient-evidence notice or provenance
warning. `main()` manages session history and submissions. Failed requests remain
visible in history, without exposing raw database or provider error details.
Rerendering history does not repeat API calls. A browser reload/new session resets
history; it is not written to PostgreSQL or disk.

Tests use Streamlit's official `AppTest` API with mocked RAG responses, including
history isolation, citation display, errors and insufficient evidence:

```bash
uv run pytest -q tests/test_chatbot.py
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

Retrieval/generation limitations still apply. The interface displays source context
and page uncertainty; it does not verify regulatory applicability or answer correctness.

## RAG answer generation

`generation.py` connects the existing LangChain retriever to a caller-configured
`ChatOpenAI` model. Set the existing database environment variables and
`OPENAI_API_KEY`, then use the existing FDA index:

```python
import asyncio
from langchain_openai import ChatOpenAI
from trainly.generation import answer_question
from trainly.retrieval import create_engine, create_vector_store

engine = create_engine()
try:
    store = create_vector_store(engine, "trainly_fda_2026_full")
    model = ChatOpenAI(
        model="gpt-4.1-mini-2025-04-14", temperature=0,
        max_completion_tokens=600, timeout=30, max_retries=1,
    )
    result = answer_question(
        "What are the cooling limits in section 3-501.14(A)?",
        store, model, top_k=5, edition="2026",
    )
    print(result["answer"])
    print(result["sources"])
finally:
    asyncio.run(engine.close())
```

`format_evidence()` assigns labels such as `[S1]` and preserves stored citation
metadata. `generate_answer()` passes the question and excerpts to the configured
model. `resolve_sources()` maps labels back to real metadata and rejects unknown
labels. `answer_question()` coordinates those steps through `retrieve_chunks()`.

The result contains `answer`, cited `sources`, `insufficient_evidence`, model
settings, prompt version (`grounded-answer-v1`) and provider token usage. Empty
retrieval skips the model call. A model-reported lack of information starts with
the insufficient-evidence phrase; variations in the rest of that sentence are allowed.
This flag reflects the model's acknowledgment, not an independent sufficiency check.
Factual answers without citations,
invented labels and empty model replies raise errors; provider errors propagate.
Duplicate citations are resolved once. Existing context/page uncertainty flags
are preserved and surfaced in the result.

Citation validation checks source identity, not whether every generated statement
is entailed by its citation. The prompt requests source-only answers and preserves
conditions and exceptions, but unsupported interpretations can still occur. The
index does not reliably label core requirements versus annex commentary, and
cross-batch context remains unresolved. This is a functional prototype requiring
review, not a formal RAG evaluation or verified training evidence.

```bash
uv run pytest -q tests/test_generation.py
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

## Reusable document pipeline

`pipeline.py` coordinates the existing download, versioning, parsing, chunking,
embedding and LangChain modules. Set `OPENAI_API_KEY` and the existing
`POSTGRES_*` environment variables, then run:

```bash
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
uv run python -m trainly.pipeline fda-food-code-2026 --schema trainly_fda_2026_full
# Omit the source ID to process all configured documents sequentially.
uv run python -m trainly.pipeline --schema trainly_fda_2026_full
```

Schema selection is required: pass `--schema` on the CLI or `schema_name=` to
`run_pipeline()`. This prevents silently creating another index in `public`.
`setup_vector_store()` checks that the chosen schema exists and uses the official
LangChain setup functions to create its vector table only when absent.
The active pipeline stores versions in the JSON manifest and chunks, embeddings
and source metadata in that LangChain-managed table. The older relational
`documents`/`chunks` tables are legacy data; they remain unchanged and are not
synchronized or used as the active pipeline's catalog. Inspect the selected
LangChain table for current pipeline counts and relationships. Default caches use
`.cache/trainly/documents`, `.cache/trainly/parsed` and `.cache/trainly/embeddings`.
Pass the corresponding directory options to reuse caches in other locations.
For this workspace's completed FDA run, use its approved embedding cache:

```bash
uv run python -m trainly.pipeline fda-food-code-2026 \
  --schema trainly_fda_2026_full \
  --document-directory .cache/trainly/sources \
  --parsed-directory .cache/trainly/parsed-three-batches-l5t9_2vj \
  --embedding-directory .cache/trainly/full-fda-2026/embedding-cache
```

`process_document()` coordinates the stages for one configured source using a
supplied vector store and OpenAI client. It finishes sequential 25-page parsing,
then passes the chunk stream to `embed_document_chunks()`, which yields source-aware
embedding batches in groups of 50. The existing embedding function sends at most
10 texts per API call. `index_document_chunks()` upserts those batches and totals
their usage.
Only saved batch paths and the current chunk/vector group are retained, not the
whole parsed document or embedding set. `run_pipeline()` opens shared connections
and clients, processes one source or all configured sources, and closes resources
on success or failure. `parse_arguments()` handles CLI options; `main()` invokes
the pipeline and prints totals.

Reruns download again to check for changed bytes, reuse parsed batches and exact
model/text-hash embedding caches, and upsert the same version-scoped vector IDs.
Changed PDFs retain earlier versions and get distinct vector IDs. Chunking is
recomputed from cached JSON, preserving order, neighbors, headings, source-item
references, page numbers and uncertainty flags. The former `chunks_indexed`
summary field is now `chunks_upserted`: it counts successful upserts, including
existing rows on reruns, rather than claiming to count newly inserted vectors.
Source metadata comes from the version manifest;
upserts refresh metadata for the selected index. Historical caches are not merged
or reconciled automatically.

Failures propagate and stop subsequent documents. Completed caches and indexed
groups remain reusable on retry. Indexing is incremental, so a failed run can
leave a visible partial document until a successful rerun; this is not an atomic
publication mechanism. Use one writer. Existing manifest/cache trust and parser
invalidation limitations still apply: choose a fresh parsed directory if Docling
or parser settings change. Cross-batch section context remains unresolved and
flagged. No cleanup, retrieval queries or new embedding cost guard is added here.
Missing embeddings use the API and are reported in the returned usage totals.

```bash
uv run pytest -q -m "not integration"
# Requires the completed local FDA caches and existing PostgreSQL credentials.
# Uses an isolated test schema and prohibits new parsing/embedding calls.
TRAINLY_RUN_PIPELINE_DATABASE=1 uv run pytest -q tests/test_pipeline_integration.py
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

## Download and version configured FDA documents

The ingestion/versioning stages download PDFs and record versions without calling Docling.
`config.py` defines the official FDA Food Code 2022 and 2026 sources, their titles,
editions, URLs and internal source IDs.

- `ingest_document(source_id)` returns configured metadata and downloaded bytes.
  It uses httpx with a 20-second operation timeout, follows redirects from the
  predefined sources, enforces `MAX_PDF_SIZE` from `config.py` (25 MiB), and checks
  the PDF header. That is not full PDF validation.
- `record_version(source, content)` hashes the bytes, saves `<sha256>.pdf`, and
  records source ID, title, edition, URL, hash, absolute path and a UTC timestamp
  in `manifest.json`. The default directory is `.cache/trainly/documents`.

Same source ID/hash returns the original record and timestamp; changed bytes add a
version without deleting the previous one. Identical bytes across source IDs share
one PDF but retain separate records. Existing metadata remains unchanged for a
previously recorded source ID/hash. No metadata correction API is provided.

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-product"
uv sync --locked
```

Process sequentially so only one downloaded PDF is retained at a time:

```python
from trainly.config import FDA_DOCUMENTS
from trainly.ingestion import ingest_document
from trainly.versioning import record_version

for source_id in FDA_DOCUMENTS:
    source, content = ingest_document(source_id)
    record = record_version(source, content)
    print(record["source_id"], record["sha256"])
```

This intentionally simple workflow is for one local writer in a private directory.
Files and manifest are written directly; a process crash can leave a partial file.
It has no concurrency locks, corruption recovery, custom networking, or parsing.
Hashing avoids duplicate registration/storage; checking for changes still downloads
PDF bytes. A later parsing stage must also check whether a successful parse exists,
not merely whether a version record exists. HTTP/network/filesystem errors propagate.
The timeout is per network operation, not a total wall-clock limit.

```bash
uv run pytest -q -m "not integration"
TRAINLY_RUN_INTEGRATION=1 uv run pytest -q -m integration
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

Unit tests use a blank technical PDF fixture, not fabricated regulatory content.
The opt-in integration test downloads both real FDA PDFs twice, without parsing.
Downloaded PDFs, manifests, caches and local Draft `AGENTS.md` stay out of Git.
The FDA Food Code is a model regulatory reference, not a company's SOP or a claim
of universally binding law. Earlier learning experiments remain local and outside the product package.

## Batched local parsing (Task 008C)

`src/trainly/parsing.py` reads an existing version record (`local_path`, `sha256`)
without downloading the PDF. In this checkout storage is `versioning.py`, not
`storage.py`. Ingestion and versioning are unchanged.

Four functions each have one responsibility:

- `create_converter()` configures Docling: OCR off for selectable-text PDFs,
  extracted picture images enabled, full-page image artifacts disabled.
- `parse_batch()` converts one inclusive PDF page range and checks success and
  original page numbering. Missing picture images are logged, without discarding
  the detected figure or failing an otherwise successful batch.
- `save_batch()` saves native Docling JSON to a temporary file, then renames it
  so an interrupted write is not mistaken for a completed cache entry.
- `parse_pdf()` coordinates sequential batches (25 pages by default), reuses one
  converter, skips existing batch files, releases documents and yields saved paths.

```python
import json
from pathlib import Path
from trainly.parsing import parse_pdf

records = json.loads(Path(".cache/trainly/documents/manifest.json").read_text())
record = next(item for item in records if item["source_id"] == "fda-food-code-2026")
for batch_path in parse_pdf(record):
    print(batch_path)
```

The output layout is deliberately simple:

```text
.cache/trainly/parsed/<registered-pdf-sha256>/
  pages-0001-0025.json
  pages-0026-0050.json
  ...
```

No separate metadata or warning files are generated. Native JSON retains available
headings, text, tables, detected figures/images and provenance. Source identity,
title, edition and URL remain in the original manifest, linked through its hash.
Batches are physical page windows, not section boundaries. Cross-batch section and
table continuity will be handled during chunking; no merging is performed here.

This version trusts the registered hash and cached files; it does not rehash stored
PDFs or validate existing cache JSON. Never edit registered PDF bytes in place.
Changed source versions must have updated hash records from the versioning step.
If Docling or parser settings change, clear the parsed cache or choose another
output directory. OCR is off, so scanned text is not transcribed. Figure/table
recognition and reading order still depend on Docling. One-batch processing limits
retained results, but fixed models/native allocations still consume memory.

Verify with the existing uv environment:

```bash
uv run pytest -q -m "not integration"
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

The opt-in FDA test processes **only the first 25-page batch**, then closes the
iterator to avoid a full-document run. It checks native content/provenance and
cache reuse. Supply a JSON file containing one existing version record:

```bash
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
TRAINLY_PARSING_RECORD=/path/to/record.json uv run pytest -q tests/test_parsing_integration.py
```

The approved four-function implementation was tested on FDA Food Code 2026 pages
1–25: 85.58 seconds, 2521.12 MiB peak process RSS on Linux (including imports/models),
186 text items, 13 headings, 10 tables and 3 extracted figure images. Cache reuse
was 0.0084 seconds with converter creation prohibited. Measurements are in
`.cache/trainly/parsing_simple_report.json`; the sample output is under
`.cache/trainly/parsed-simple/<pdf-sha256>/pages-0001-0025.json`. These are sample
measurements, not a full-document memory guarantee.

`TRAINLY_PARSING_CACHE` optionally selects the test output directory. Generated
artifacts and local draft guidelines remain outside Git. There is no new download,
concurrency, storage, merging, or cache-management framework.

## Embeddings (Task 008E)

`src/trainly/embeddings.py` reads saved chunk records and uses the official OpenAI
SDK with `text-embedding-3-small`, requesting 1,536 dimensions. Set
`OPENAI_API_KEY` in the environment before running; `OpenAI()` reads it directly.
Do not put credentials in source files.

```python
from pathlib import Path
from openai import OpenAI
from trainly.embeddings import load_chunks, embed_chunks, save_embeddings

# Five real chunks generated from cached FDA pages 51–75 in this workspace.
chunks = load_chunks(Path(".cache/trainly/embedding-test/chunks.json"))[:5]
with OpenAI(timeout=30, max_retries=0) as client:
    result = embed_chunks(chunks, client)
save_embeddings(result, Path(".cache/trainly/embedding-test/embeddings.json"))
print({key: value for key, value in result.items() if key != "chunks"})
```

The workflow is split into focused functions: `prepare_chunks()` adds text hashes
and provenance flags; `load_cached_embeddings()` reads existing vectors;
`request_embeddings()` requests and checks one API batch; `embed_batches()`
coordinates missing batches and saves their vectors. `embed_chunks()` coordinates
the complete workflow and assembles the unchanged output structure.

`load_chunks()` reads the existing JSON list. `embed_chunks()` preserves chunk
metadata, hashes exact UTF-8 text, reuses cached vectors, and requests missing
vectors in batches of 10. Identical text shares one vector even across different
chunk IDs. Whitespace changes invalidate the text cache. `save_embeddings()` writes
vectors or results through a temporary file before replacing the destination.

Cache layout: `.cache/trainly/embeddings/text-embedding-3-small/<text-sha256>.json`.
Each cache file contains only the vector; output records retain their own source
metadata and text hashes. Changing metadata alone reuses the vector and preserves
the supplied new metadata. The model name separates model caches; dimensions are
fixed at 1,536. Cache files are trusted local artifacts; malformed JSON or an
incorrect vector length raises an error. Delete an invalid entry before retrying.
API/network/filesystem errors propagate. Completed earlier batches remain cached
if a later batch fails. There is no concurrent-writer support.

The output reports successful SDK calls, API-reported prompt/total tokens, cache
hits per input chunk, and unique texts newly embedded. Cached runs use no API
tokens. SDK retries, if enabled by the caller, can add network attempts; the example
and measured integration disable retries. Long inputs rejected by the API are not
silently truncated. There is no automatic refresh if a provider updates a model
alias; clear the cache when intentionally regenerating embeddings.

Missing page provenance is flagged on each output record. Cross-batch section
continuity remains unresolved; embeddings make no completeness claim. Embeddings do not
repair incomplete sections or omitted heading context. This is a limited test,
not evidence that the corpus is ready for indexing or training generation.

The final FDA integration used ten real chunks plus one duplicate: one API call,
2,700 prompt/total tokens, and ten unique 1,536-dimensional vectors. The duplicate
text was sent only once. Repeating all eleven input records with API calls
prohibited reused the cache with zero calls and tokens. Source metadata and input
records were unchanged. No PDF was downloaded or parsed again. Generated artifacts
remain in ignored `.cache/`; the local verification report is
`.cache/trainly/ten_chunk_embedding_verification.json`.

## PostgreSQL and pgvector (Task 008F-A)

`docker-compose.yml` runs only PostgreSQL, using `pgvector/pgvector:pg17`.
A named `postgres_data` volume preserves data across container restarts and
`docker compose down`. Port 5432 is bound to **127.0.0.1 only**. The Python
application is not containerized. Docker Desktop works for local Windows/macOS;
the commands below use Bash syntax. Python requires 3.12+.

Set `POSTGRES_PASSWORD` in your shell to a local password you choose, then run:

```bash
uv sync --locked
docker compose up -d --wait
docker compose stop postgres       # stop; preserve container and volume
docker compose start postgres      # start again
docker compose down                # remove container; preserve the volume
```

Do not add `-v` to `down` unless you intend to delete the database volume.
Optional environment variables are `POSTGRES_HOST` (default `127.0.0.1`),
`POSTGRES_PORT` (`5432`), `POSTGRES_DB` (`trainly`) and `POSTGRES_USER` (`trainly`).
Changing a password environment variable does not change a password already stored
in an initialized database volume.

`database.py` uses Psycopg 3 with parameterized SQL. The functions are:

- `connect_database()`: open a connection using environment credentials.
- `initialize_database()`: enable pgvector and apply the small packaged `schema.sql`.
- `save_document()`: insert a document version, or return its existing database ID.
- `validate_chunk_relationships()`: check a complete ordered chain and its endpoints.
- `save_chunk()`: insert a chunk, or update only its four relationship fields when
  stored content, provenance and model match. Return the number of rows saved.
- `load_document_chunks()`: load a complete embedded chain by default, check source
  identity and relationships, and save it atomically. A truncating limit is rejected.

Schema initialization is explicit Python SQL execution, not a container bind mount.
It can also be run again safely; this is not a schema migration framework.
`documents` is unique on `(source_id, sha256)`. `chunks` references its document and
has a composite primary key `(document_id, chunk_id)`, so chunk IDs can recur in
another document version. Document records, chunk content, vectors and provenance
are preserved on conflict; only relationship metadata can change. The schema stores headings, page references,
missing-provenance flags, batch references, text hashes, token counts, model names
and `vector(1536)`. It has no vector-search indexes or retrieval queries.

Load existing JSON files, without calling ingestion, parsing, chunking or OpenAI:

```python
import json
import os
from pathlib import Path
from trainly.database import connect_database, initialize_database, load_document_chunks

record = json.loads(Path(os.environ["TRAINLY_DATABASE_RECORD"]).read_text())
embeddings_path = Path(os.environ["TRAINLY_DATABASE_EMBEDDINGS"])
with connect_database() as connection:
    initialize_database(connection)
    print(load_document_chunks(connection, record, embeddings_path))
```

The connection context commits on success and rolls back on error. The record uses
`versioning.py` keys: source ID, title, edition, URL, SHA-256, local path and original
registration timestamp. Embedded JSON is the existing `embeddings.py` output.
Files are trusted local inputs. A verified chain does not certify regulatory section
completeness. Existing JSON files are not migrated or deleted. Legacy embedding
files without relationship fields need verified metadata before loading. Existing
databases need the manual migration described below; initialization does not alter
an existing table.

This workspace's test reuses the older source record in
`.cache/trainly/sources/sources.json`, mapped to current field names in a new,
ignored `.cache/trainly/database-record.json`. The original JSON is unchanged.
Its registration timestamp is preserved; the source ID comes from the existing
embedded chunks. To reproduce the integration here, first export the database
password (the ignored local `.cache/trainly/postgres.env` holds this session's
value; do not commit it), then:

```bash
export TRAINLY_DATABASE_RECORD="$PWD/.cache/trainly/database-record.json"
export TRAINLY_DATABASE_EMBEDDINGS="$PWD/.cache/trainly/ten-chunk-check-84ti5ofr/embeddings.json"
TRAINLY_RUN_DATABASE_RELATIONSHIPS=1 uv run pytest -q tests/test_database_integration.py
uv run pytest -q -m "not integration"
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

## Learning experience viewer

Launch the lesson viewer from a local checkout:

```bash
uv sync --locked
uv run streamlit run src/trainly/lesson_viewer.py
```

Open `http://localhost:8501` and upload an existing `Lesson` JSON file and its matching
`PresentationPlan` JSON file. Original-content viewing needs no database or API key.
Generated lesson files, source PDFs and database contents are deliberately not committed.

Optional learner-friendly wording uses the existing populated LangChain/pgvector index
and `OPENAI_API_KEY`. It retrieves exact cited chunks, proposes simpler wording, and
accepts it only after meaning-preservation and source-grounding checks pass. Failures
retain the original screen; session caching avoids repeated model calls on reruns.

See [viewer setup and current limitations](docs/lesson-viewer.md) and
[adaptation verification](docs/screen-adaptation.md). The lesson remains a draft for
human review. Timeline, process and comparison layouts currently fall back to explanation
because the presentation plan does not contain their required structured mappings.

For pgAdmin on the same computer as Docker, connect to host `127.0.0.1`, port
`5432`, database/user `trainly`, and your configured password. Codex Cloud's
localhost is not your laptop's localhost; run Compose locally to use local pgAdmin,
or use an explicitly configured secure port forward. No pgAdmin service is added.

```sql
SELECT document_id, source_id, edition, title, url, sha256, registered_at
FROM documents ORDER BY document_id;

SELECT c.chunk_id, d.source_id, d.edition, c.section_headings, c.source_pages,
       c.token_count, c.embedding_model, vector_dims(c.embedding) AS dimensions
FROM chunks c JOIN documents d USING (document_id)
ORDER BY c.document_id, c.chunk_id;

SELECT chunk_id, text FROM chunks ORDER BY document_id, chunk_id LIMIT 10;
SELECT count(*) AS chunks, min(vector_dims(embedding)), max(vector_dims(embedding))
FROM chunks;
```

Actual test: PostgreSQL 17.12 / pgvector 0.8.7, one FDA 2026 document and ten chunks
from PDF pages 51–55. Repeated loading inserted zero rows. All 1,536 components
were checked against saved OpenAI embeddings; pgvector stores float32, with a
maximum observed round-trip difference of 3.75e-9. Text, headings, pages, source
metadata, registration timestamp and document relationships were preserved.
A real container restart retained all ten rows. Generated verification is in
ignored `.cache/trainly/database-verification.json`. No new PDF or embedding
processing was performed. Cross-batch continuity remains unresolved.

## Semantic retrieval with the official LangChain PostgreSQL integration

This uses `PGVectorStore` from `langchain-postgres==0.0.19`, following the official
[README](https://github.com/langchain-ai/langchain-postgres),
[quickstart](https://github.com/langchain-ai/langchain-postgres/blob/main/examples/pg_vectorstore.ipynb)
and [how-to](https://github.com/langchain-ai/langchain-postgres/blob/main/examples/pg_vectorstore_how_to.ipynb).
The deprecated `PGVector` API is not used. No custom SQL view, retrieval join,
similarity SQL, vector index, hybrid search or reranking is added.

The original `documents` and `chunks` tables remain the source of record. The
LangChain-managed table uses its standard UUID ID, text content, vector(1536) and
JSON metadata columns. A one-time import reads the existing records and vectors;
retrieval subsequently uses only LangChain's public vector-store APIs. Metadata
contains original document/chunk IDs, source ID, edition, PDF hash, URL, headings,
pages, embedding model and relationships. NULL legacy relationships stay NULL.

Five simple functions in `retrieval.py`:

- `create_engine()` calls documented `PGEngine.from_connection_string()` with
  environment credentials. SQLAlchemy's URL builder handles credential escaping.
- `initialize_vector_table()` calls `engine.init_vectorstore_table()` with an
  explicit schema and 1,536 dimensions. It is a one-time operation and does not
  overwrite an existing table. The chosen schema must already exist.
- `create_vector_store()` calls `PGVectorStore.create_sync()` with cosine distance
  and standard `OpenAIEmbeddings(model="text-embedding-3-small", dimensions=1536)`.
  An embedding service can be supplied for deterministic mocked tests.
- `import_embeddings()` supplies existing vectors to public `add_embeddings()`;
  it never calls `add_texts()` or `add_documents()`. Deterministic UUIDv5 IDs derive
  from source ID, PDF hash and original chunk ID. Matching IDs are reused on import,
  while the same chunk ID in another version gets a different UUID. All metadata
  except vector/text payloads is retained in the standard JSON column.
- `retrieve_chunks()` uses `similarity_search_with_relevance_scores()` and its
  public metadata filters. It validates a nonempty question and positive integer
  Top-K, always filters the embedding model and optionally filters edition. It
  returns original text, source metadata and LangChain's cosine relevance scores.
  Empty results return `[]`; provider/database errors propagate. No custom scoring
  algorithm or query-embedding cache is implemented.

The existing `embeddings.py` document-generation code, parsing, chunking and
relational loader/schema are unchanged. New dependencies are the directly used
`langchain-postgres`, `langchain-openai`, `langchain-core` and `sqlalchemy`; the
full `langchain` and community packages are not required.

The approved validation created a new schema named `trainly_langchain_test_<uuid>`
and initialized only its `trainly_vectors` table through LangChain. Test queries
used mocked embeddings; a separate live run embedded the three example questions.
The schema is retained for review, and no existing development table was modified
or deleted. Connection/table details are in ignored
`.cache/trainly/langchain-validation.json`. To query that existing test table:

```python
import asyncio
import json
from pathlib import Path
from trainly.retrieval import create_engine, create_vector_store, retrieve_chunks

# POSTGRES_PASSWORD and OPENAI_API_KEY must already be in the environment.
configuration = json.loads(Path(".cache/trainly/langchain-validation.json").read_text())
engine = create_engine()
try:
    store = create_vector_store(engine, configuration["schema"])
    results = retrieve_chunks(
        "What are the requirements for employee handwashing?",
        store, top_k=3, edition="2026",
    )
    for result in results:
        print(result["section_headings"], result["source_pages"], result["similarity"])
finally:
    asyncio.run(engine.close())  # Documented public close() is asynchronous.
```

The ignored `.cache/trainly/langchain-source-records.json` contains the ten source
records exported read-only during validation. They combine document metadata with
chunk metadata and existing vectors; they are not newly embedded documents.
For another approved, already-created isolated schema, initialize the table once,
then import those records:

```python
import json
from pathlib import Path
from trainly.retrieval import initialize_vector_table, import_embeddings

initialize_vector_table(engine, schema_name)
store = create_vector_store(engine, schema_name)
records = json.loads(Path(".cache/trainly/langchain-source-records.json").read_text())
ids = import_embeddings(store, records)
```

Importing copies existing vectors into the new table: the original ten plus ten
LangChain rows coexist during this trial. Re-importing the same identities leaves
ten rows in the LangChain table. Original storage is not removed or repointed.
The metadata is a snapshot; source metadata/backfill changes require an explicit
re-import. The new standard table has no relational foreign keys to the original
tables. No automatic synchronization or production migration is implemented.

Validation used all ten existing FDA 2026 chunks, including their NULL relationship
metadata. It checked source citations, version/edition filters, repeated import,
vector dimensions/value preservation and unchanged original tables. The corpus has
only one real document/version; distinct-version UUID behavior and non-null
relationship preservation are covered by technical unit fixtures. Queries with
edition 2022 or a missing PDF hash return no results. Query-time edition filtering
does not automatically choose a latest document hash.

The live experiment made three query-embedding calls and no document-embedding
calls. Its top result for each question was `2-103.11 Person in Charge.`, PDF page
55, with scores 0.400596 (cooling time), 0.498926 (cooling methods), and 0.517713
(handwashing). Full text/metadata is in ignored
`.cache/trainly/langchain-retrieval-experiment.json`. These limited pages 51–55 do
not contain the detailed cooling or handwashing sections. Similarity is not a
probability or proof of an answer; corpus quality and section continuity remain
unresolved. NULL relationship fields are not filled or treated as verified.

```bash
uv sync --locked
uv run pytest -q -m "not integration"
# Set database credentials first. Each run creates a new isolated test schema.
TRAINLY_RUN_LANGCHAIN_DATABASE=1 uv run pytest -q tests/test_retrieval_integration.py
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

## Incremental chunk ordering and context

`chunking.py` uses the unchanged HybridChunker and 500-token configuration.
`chunk_batch()` preserves existing IDs, text, native Docling headings, source ID,
edition, PDF hash, page references and token counts. It adds source-item references,
the batch's physical page range, and one boolean: `context_uncertain`.

The flag is true when Docling supplies no heading, or when a chunk is first/last
in a batch whose section continuity has not been verified. This is a conservative
indicator, not a truncation detector. A false value does not certify complete
hierarchy or requirements. Existing `missing_page_references` is retained separately
for compatibility and reports page provenance rather than heading continuity.

`chunk_document()` streams consecutive batches starting at PDF page 1. It assigns
one-based `chunk_order` and previous/next chunk IDs, retaining one batch and one
pending chunk. The batch page range is used to reject gaps, duplicates and reversed
input. Adjacent chunk links do not assert section membership. The final next link
is null for the supplied prefix without claiming the PDF ended.

No headings are inferred or carried from an adjacent batch. A parent already
explicitly retained in the later Docling JSON remains in native chunk headings.
The available FDA cache has flat level-1 headings and batch-local references, so
reliable missing-parent recovery across files is unavailable. Unresolved context
stays flagged. Custom heading-path traversal, preceding-context structures and
multiple reason flags have been removed. `create_chunker()` and `save_chunks()`
are unchanged, as are parsing, embeddings and database modules.

Consume the iterator directly to keep memory bounded; calling `list()` retains
all output chunks in the caller:

```python
import json
from pathlib import Path
from trainly.chunking import chunk_document, create_chunker
from trainly.parsing import parse_pdf

with Path(".cache/trainly/document-chunks.jsonl").open("w", encoding="utf-8") as output:
    for chunk in chunk_document(record, parse_pdf(record), create_chunker()):
        output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
```

Element references such as `#/texts/0` are scoped to `batch_file` and PDF hash.
Chunk links are scoped to the document version. Native standalone-heading omissions,
reading-order errors and table/list serialization limits remain unchanged.

Verification on cached FDA pages 1–75 produced the same 224 chunks (78, 55, 91),
with unchanged IDs, text, native headings, pages and token counts. A focused test
also compares independent chunking of real cached pages 1–25 and 26–50 with the
linked stream: 78 + 55 = 133 unchanged chunks, with a bidirectional link between
orders 78 and 79. It checks all metadata and resolves each source-item reference
to verify original PDF page lists. Batch-edge uncertainty flags remain true.
No non-heading body-text items were omitted. A streaming audit observed one live DoclingDocument
at a time and approximately 555 MiB process RSS across three batches. This is not
a memory guarantee for an entire PDF. Full reports and JSON Lines output are in
ignored `.cache/trainly/simple-structure-aware/`.

A real-source integration test uses Docling's item-range extraction to partition
cached pages 51–75 at page 52/53 without re-parsing, overlap, or source-text changes.
It verifies navigation across the continuing `2-102.11 Demonstration.` section,
while leaving the absent heading unresolved. Technical fixtures verify preservation
of explicit parent context, new sections, ordering errors, memory lifetime, source
pages, token limits and uncertainty flags. Richer hierarchy recovery could not be
verified with the flat FDA cache. Existing upstream pandas deprecation warnings
occur during native table serialization.

Existing embedding caches remain compatible because chunk text is unchanged.
The schema/loader now support order, previous/next IDs and `context_uncertain`.
Existing databases require the reviewed migration and verified backfill; neither
is applied automatically. Source-item references and batch range
remain in the source JSON rather than new database columns. No heading-path
columns are needed.

```bash
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
uv run pytest -q -m "not integration"
uv run pytest -q tests/test_chunking_integration.py
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

## Persisting cross-batch relationships

Fresh installations require `chunk_order` and `context_uncertain` in `chunks`.
Previous/next IDs are nullable only for the chain endpoints. Order is unique within
a document version. Composite foreign keys `(document_id, previous_chunk_id)` and
`(document_id, next_chunk_id)` reference that same version's chunks. Order uniqueness
and these foreign keys are deferred to transaction end, allowing forward links and
atomic correction of existing ordering. The documents table is unchanged.

`embeddings.py` already copies chunk metadata unchanged. Neither embedding generation
nor `chunking.py` needed changes. `database.py` validates sequential 1-based order,
unique IDs, a boolean uncertainty flag, and exact previous/next IDs for the supplied
chain. It also checks source ID, edition and PDF hash. All existing chunk IDs for
that version must be included, so a shorter input cannot silently unlink old rows.

`ON CONFLICT (document_id, chunk_id) DO UPDATE` changes **only** chunk order,
previous/next IDs and context uncertainty. It requires matching stored text,
headings, page provenance, batch reference, text hash, token count and embedding
model. A mismatch raises an error and rolls back the whole load. Existing vectors
are retained even if incoming vector values differ. Existing document metadata
and registration timestamps are never overwritten. The return value counts inserts
and matched updates, including unchanged relationship values; it is not a count of
new records. This remains a simple single-writer workflow, not an append/merge API.

The loader now defaults to the whole file (`limit=None`). A limit is accepted only
if the selected records still form a complete chain covering all already-stored
chunks in that version. Do not replace real outgoing links with nulls merely to
make a truncated subset pass validation. A chain can be the document prefix emitted
by `chunk_document()`; its last uncertainty flag still does not establish PDF or
regulatory completeness.

**Existing database migration — manual only:** review
`migrations/001_chunk_relationships.sql` before running it. Nothing imports or
executes that file automatically. It adds the four columns as nullable without
changing any records or vectors, then adds the uniqueness and scoped link
constraints. Legacy nulls mean unknown metadata, not known endpoints or `False`.
Fresh `schema.sql` has the required NOT NULL constraints from the start; calling
`initialize_database()` on an old database does not upgrade that old table.

Backfill steps, after approving and manually applying the migration:

1. Obtain the verified complete ordered output of `chunk_document()` for the same
   source ID/PDF hash. Use the cached parsing files; do not infer order from an old
   partial embedding list or invent missing links.
2. Attach existing cached embeddings for the exact model and text hashes. Ensure
   every needed chunk/vector and every already-stored chunk is represented. Stop
   and leave unknown rows null when evidence or vectors are missing; do not invent
   data, rewrite endpoints, or silently regenerate embeddings.
3. Save the normal embedded JSON output with all four fields. Load the complete
   chain using `load_document_chunks()` inside the connection context. It checks
   relationships/content and updates matching rows atomically, preserving vectors.
4. Inspect ordering/links and confirm no rows remain unknown:

```sql
SELECT document_id, chunk_id, chunk_order, previous_chunk_id,
       next_chunk_id, context_uncertain
FROM chunks ORDER BY document_id, chunk_order;

SELECT count(*) AS rows_without_verified_relationships
FROM chunks WHERE chunk_order IS NULL OR context_uncertain IS NULL;
```

Only after every row has verified metadata and the count above is zero, manually
finish the migration:

```sql
ALTER TABLE chunks
    ALTER COLUMN chunk_order SET NOT NULL,
    ALTER COLUMN context_uncertain SET NOT NULL;
```

The ten older FDA rows in this workspace lack relationship metadata and cover only
part of the document. They cannot be safely backfilled from that partial file
alone. Required neighbouring chunks must also have available vectors before a
complete chain can be loaded. The reviewed migration was explicitly applied to the
local development database and verified: its original one document and ten chunks
were unchanged, and the new relationship values remain NULL. No legacy backfill
or NOT NULL finalization has been run. Other existing databases still require the
manual migration steps above.

Integration tests create a fresh uniquely named schema inside a rollback-only
transaction. They apply only the fresh-install schema, exercise native chunking
through cached mocked technical embeddings and database insertion, and verify
updates, rollback and constraints. These fixtures contain no invented FDA content.
They do not execute the migration or modify the public tables. The optional
real-FDA case skips a legacy file that lacks verified relationships.

```bash
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
# Set database credentials in the environment first.
TRAINLY_RUN_DATABASE_RELATIONSHIPS=1 uv run pytest -q tests/test_database_integration.py
uv run pytest -q -m "not integration"
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```
