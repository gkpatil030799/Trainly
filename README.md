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
