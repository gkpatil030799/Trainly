# Local knowledge-base catalog

```python
from trainly.knowledge_bases import create_knowledge_base, list_knowledge_bases

record = create_knowledge_base("Technical guides", description="Team documentation")
records = list_knowledge_bases()
```

Each record contains `knowledge_base_id` (UUID), `name`, `description` (string or
`None`), and `created_at` (UTC timestamp). Names are trimmed; empty names and
case-insensitive duplicates raise `ValueError`. Listing preserves creation order
and returns an empty list when the catalog does not exist.

The catalog uses JSON, matching the existing document-version manifest approach.
Its default location is configured by `KNOWLEDGE_BASE_CATALOG_PATH` in `config.py`:
`.cache/trainly/knowledge_bases.json`, relative to the working directory. Both
functions accept an optional keyword-only `catalog_path` for another location.
Use the same location on each run; the file survives Python/application restarts.
Keep the file if you clean other caches. It is locally stored and ignored by Git.

This is a small catalog for sequential local use, without concurrent-writer
coordination. JSON and filesystem errors propagate to the caller; a malformed
catalog is not silently reset. No PostgreSQL schema changes or dependencies are
needed. Frontend integration and document membership are outside this task.

```bash
uv run pytest tests/test_knowledge_bases.py -q
```
