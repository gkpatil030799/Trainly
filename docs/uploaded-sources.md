# Register a local PDF source

```python
from pathlib import Path
from trainly.uploaded_sources import get_uploaded_document, register_uploaded_document

record = register_uploaded_document(Path("/path/to/document.pdf"))
same_record = get_uploaded_document(record["source_id"])
```

Registration checks file access, the PDF header, the existing `MAX_PDF_SIZE` limit,
and whether PDFium can open a nonempty PDF. It does not extract text, render pages,
or validate every page's contents. It uses the existing PDFium dependency.

Each call creates a new logical document with a random UUID `source_id`, even if
the filename or bytes match a previous registration. Identity is not inferred
from those values. Use lookup to reuse an existing identity; replacement, duplicate
content detection and version updates are outside this step.

The returned record contains `source_id`, `original_filename`, `local_path` and
`registered_at` (UTC). The PDF is copied to a UUID-named file, so deleting the
original temporary upload does not remove the registered copy. `local_path` is an
absolute path. Lookup returns the persisted record or raises `ValueError` for an
unknown identity.

`UPLOADED_SOURCES_DIRECTORY` in `config.py` defaults to
`.cache/trainly/uploaded_sources`. Its `registry.json` is separate from the document
version manifest. The JSON registry and PDFs survive Python/application restarts;
preserve this directory when clearing other caches. Files remain ignored by Git.
Both functions accept a keyword-only `directory` argument for tests/custom storage.

Registry writes use a temporary file followed by replacement, matching the existing
parsed-batch saving convention. An ordinary copy/write failure removes the new copy
and propagates the error. This is for sequential local use, without concurrent-writer
coordination or full crash recovery. Invalid PDF content raises `ValueError`;
filesystem and malformed-registry errors propagate.

Registration does not create a version, invent edition/URL metadata, associate a
knowledge base, download anything, or run Docling/the indexing pipeline. Configured
URL sources are unchanged.

## Process a registered PDF

With an existing LangChain vector store and OpenAI SDK client:

```python
from trainly.pipeline import process_uploaded_document

result = process_uploaded_document(record["source_id"], store, client)
```

Like `process_document()`, this function accepts the store/client explicitly; it
does not choose a PostgreSQL schema or open another connection on your behalf.
Use `uploaded_directory` when the registration is in a custom directory. The
existing `document_directory`, `parsed_directory` and `embedding_directory` keyword
arguments allow isolated storage and cache reuse.

The function looks up the original UUID and stored PDF, calls `record_version()`,
and delegates to `process_registered_document()`. Configured URL processing uses
the same shared function for parsing, chunking, embedding and indexing. There is
no download on the uploaded path, and the upload registry remains unchanged.

The original filename is a display title only. Edition and original URL are stored
as empty strings because registration does not supply them; no values are inferred.
Training source versions and citations accept the explicitly empty edition as
unknown. Resolution and retrieval match that exact stored value, so existing indexed
uploads can be used without changing metadata, re-uploading or reindexing. A missing
or null edition remains invalid; no placeholder edition is invented.

Unchanged bytes reuse the same source/hash version record and the existing parsing
and embedding caches. Chunking and vector upserts still run, matching configured
URL processing; this does not add a separate completed-document cache. Results use
the existing keys (`source_id`, `pdf_sha256`, `parsed_batches`, `chunks_upserted`,
embedding-call/token/cache counters). Upserts count processed chunks, not only new rows.

Unknown registrations raise `ValueError`. Missing PDFs raise `FileNotFoundError`
with the source ID. Other filesystem, registry and processing errors propagate;
failures do not return success. A version record/caches or partial index writes
may remain after a processing failure, following existing resumable behavior.
Registration lookup and PDF reading happen before versioning.

This integration does not associate knowledge bases, add frontend upload controls,
change the configured-source CLI, or modify registration/versioning behavior.

```bash
uv run pytest tests/test_uploaded_sources.py tests/test_ingestion.py \
    -m "not integration" -q
uv run pytest tests/test_pipeline.py tests/test_parsing.py -m "not integration" -q
```
