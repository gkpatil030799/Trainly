# Knowledge-base documents

## Document membership

```python
from trainly.knowledge_base_documents import (
    assign_document_to_knowledge_base,
    list_documents_for_knowledge_base,
)

assign_document_to_knowledge_base(knowledge_base_id, document_id)
documents = list_documents_for_knowledge_base(knowledge_base_id)
```

`document_id` means the existing **`source_id`** from the document-version manifest.
It identifies a source across changes to its PDF contents. It is not a SHA-256,
filename, or PostgreSQL `documents.document_id` (which identifies one version row).
Separately configured publications/editions retain their existing separate source IDs.

Both the knowledge base and document must already exist. A configured source that
has never been registered is not eligible. Unknown identifiers raise `ValueError`.
Repeating an assignment leaves the mapping file unchanged. No documents are
automatically assigned; a document may be explicitly assigned to multiple knowledge bases.

Membership is stored as knowledge-base/document ID pairs in
`.cache/trainly/knowledge_base_documents.json`, following the existing JSON catalog
and manifest conventions. The path is configured by `KNOWLEDGE_BASE_DOCUMENTS_PATH`.
No PostgreSQL tables, migrations or dependencies are needed.

Listing returns one entry per associated document:

```python
{"document_id": source_id, "versions": [original_manifest_record, ...]}
```

All registered versions are retained, including later versions registered under
the same source ID. No latest version is guessed or selected. An empty knowledge
base returns `[]`. If a mapped source disappears from the manifest, listing raises
an error rather than silently omitting that association.

The existing catalog and version manifest are only read, never changed by these
functions. The default manifest is `.cache/trainly/documents/manifest.json`.
For tests or custom storage, both functions accept keyword-only `catalog_path`,
`manifest_path` and `mapping_path` arguments. Keep these locations consistent across
restarts and preserve these files when clearing other caches. Generated mapping
data stays ignored by Git. This follows the catalog's sequential local-write model;
it does not coordinate concurrent writers. Read/write and JSON errors propagate.

## Source resolution

```python
from trainly.knowledge_base_documents import resolve_knowledge_base_sources

sources = resolve_knowledge_base_sources(knowledge_base_id)
# list[SourceVersion], suitable for TrainingRequest.selected_sources
```

The helper reuses `list_documents_for_knowledge_base()` and selects each document's
latest recorded version by its timezone-aware `registered_at` timestamp. It does
not sort edition strings, trust list position, or choose a hash as a version order.
Missing timestamps and tied latest versions are rejected rather than guessed.

The existing `SourceVersion` model validates the selected source ID, edition and
PDF SHA-256. The hash comes from the manifest's `sha256` field. Source IDs must
match their associated document identities. Whitespace normalization that would
change an exact retrieval-filter value is rejected, not silently applied.

For nonempty knowledge bases, the helper uses `connect_database()` to check the
existing LangChain `trainly_vectors` table in `TRAINLY_VECTOR_SCHEMA`. An explicit
keyword-only `schema_name` can override that setting. Values are parameterized and
schema/table identifiers are safely quoted. No schemas/tables are created or changed.

The index check requires an existing chunk with the exact source ID, edition, PDF
hash and current embedding model, matching the metadata used by retrieval. A newer
recorded version with no matching chunks raises an error; the helper does not
silently fall back to an older indexed version or skip an unavailable document.
This is **index presence**, not proof that every page/chunk was successfully indexed.
Current persistence has no durable full-document indexing-completion record, and
partial writes may survive a failed pipeline run.

An empty existing knowledge base returns `[]` without opening a database connection.
Unknown knowledge bases, missing versions and invalid metadata raise clear errors.
Missing schema configuration and database errors are reported rather than treated
as an empty knowledge base. An explicitly empty edition (`""`) means unknown and
is preserved exactly in source versions, SQL checks, retrieval filters and citations.
It is never replaced with a display label. Missing/null or whitespace-only editions
are invalid. Source IDs and SHA-256 validation remain unchanged; validation errors
name the invalid field. Existing indexed uploads need no re-upload or reindexing.

Tests use isolated catalogs, manifests and mappings with a mocked PostgreSQL
boundary. No live database verification is claimed by these unit tests.

There is no LangGraph node or workflow connection in this step. Agents, retrieval,
NiceGUI and document versions are unchanged.

## Checks

```bash
uv run pytest tests/test_knowledge_base_documents.py tests/test_knowledge_bases.py \
    tests/test_ingestion.py -m "not integration" -q
```
