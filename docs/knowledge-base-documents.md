# Document membership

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

```bash
uv run pytest tests/test_knowledge_base_documents.py tests/test_knowledge_bases.py \
    tests/test_ingestion.py -m "not integration" -q
```
