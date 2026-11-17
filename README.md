# Trainly

## Download and version configured FDA documents

The active workflow downloads PDFs and records versions; it does not call Docling.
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
of universally binding law. Older learning experiments below are separate.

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

A three-consecutive-batch check processed pages 1–75 using exactly one converter.
RSS after each batch was 2.04, 2.35 and 2.36 GiB, with a cumulative peak of
2.90 GiB and no forced garbage collection. This supports the 25-page default but
is not proof of memory stability across the entire PDF.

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
