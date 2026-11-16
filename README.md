# Trainly

## Initial FDA ingestion

The active product workflow is intentionally small:

```text
Configured source → Docling URL conversion → source metadata + structured document
```

`src/trainly/config.py` contains the official FDA title, edition and URL, plus
an internal source ID. `SourceDocument` is frozen to prevent accidental metadata
changes. The source ID is our label, not an FDA-issued identifier.

`ingest_document(source_id)` looks up that configuration, passes its URL directly
to Docling, and returns `(source, document)`. The unchanged native Docling document
retains structure and available page/item provenance. The accompanying source
metadata retains the identity, title, URL and declared edition for downstream use.
Unknown IDs raise `KeyError`; Docling download/conversion errors propagate;
incomplete conversions raise `RuntimeError`. There is no silent source fallback.

Use Python 3.12+ and uv in the separate product environment:

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-product"
export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
uv sync --locked
uv run python -c 'from trainly.ingestion import ingest_document; source, document = ingest_document("fda-food-code-2026"); print(source); print(len(document.pages))'
```

That last command performs a **full-document conversion**, which can take time.
The first run may download Docling model artifacts. This workflow does not impose
arbitrary PDF page boundaries. For application code:

```python
from trainly.ingestion import ingest_document

source, document = ingest_document("fda-food-code-2026")
markdown = document.export_to_markdown()
```

The code delegates downloading and parsing to Docling. It adds no custom networking,
independent download protections, persistent document storage, hashing, duplicate
registration, or version tracking. These will be considered with change detection.
Configured edition metadata is a declaration, not an automatic check of PDF content.
Only project-maintained source IDs are accepted; this is not an arbitrary URL API.
The former `registration.py` and `trainly-register` command have been removed.
Previously generated files remain untouched, outside the active ingestion path.

Essential checks use mocked conversions, not synthetic FDA source content:

```bash
uv run pytest -q tests/test_ingestion.py
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

The four tests check metadata/document preservation, unknown sources, conversion
errors and partial conversion rejection. They do not establish live PDF conversion
quality. Artifacts stay ignored and Draft `AGENTS.md` stays locally excluded.
FDA Food Codes are model regulatory references, not company SOPs or universally
binding law.
