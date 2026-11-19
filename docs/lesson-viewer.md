# Lesson viewer

From the repository root, start the app:

```bash
uv run streamlit run src/trainly/lesson_viewer.py
```

For the existing cloud workspace, start its saved database and load its connection
settings before launching the viewer:

```bash
set -a
source .cache/trainly/postgres.env
set +a
docker compose start postgres
export TRAINLY_VECTOR_SCHEMA=trainly_fda_2026_full
uv run streamlit run src/trainly/lesson_viewer.py
```

This uses the existing database volume. A stopped PostgreSQL container causes a
connection error; it does not mean the vector schema or deterministic IDs are invalid.
The local credentials file is ignored by Git and must not be committed.

Upload an existing `Lesson` JSON file and its matching `PresentationPlan` JSON file.
Use Previous and Next to move between screens. The default view makes no model or database
calls. Teaching points are displayed as literal text; citations retain their original
metadata. Draft status, unknown duration, learning objectives and evidence gaps remain
visible. Navigation resets when either input changes.

The existing presentation plan contains only screen numbers and layout labels.
Explanation screens can be rendered directly. Timeline, process and comparison
selections currently display an explicit explanation fallback: timeline events and
time labels, process-step mappings, and comparison groups/attributes are absent.
The viewer does not infer these relationships from prose or teaching-point order.

Screen references are checked for complete, sequential coverage. The plan has no
lesson identifier or content fingerprint, so this check cannot detect an unrelated
plan with the same screen count. Supply the matching files and review the result.

## Optional learner-friendly wording

Enable **Use learner-friendly wording**. The viewer automatically reads the current
screen's cited chunks from the existing LangChain/pgvector index, proposes clearer
wording for the lesson's audience, and runs the meaning-preservation and source-grounding
checks. There are no manual rewrite fields or evidence uploads.

Exact retrieval uses the public `PGVectorStore.get_by_ids()` API and Trainly's existing
stored UUIDs. Returned source ID, edition, PDF hash and chunk ID must match every
requested citation. Missing or mismatched records keep the original; the viewer never
substitutes similarity-search results. No query embedding is generated.

Accepted wording displays with the original citations. A failed proposal or check
keeps the entire original screen. Original lessons, ordering and DRAFT status are
never edited. The current source excerpts are read again on reruns so changed stored
evidence invalidates the wording cache.

Configure the existing PostgreSQL connection variables, `TRAINLY_VECTOR_SCHEMA` for
the existing index schema, and `OPENAI_API_KEY`. The model is configurable through
`TRAINLY_ADAPTATION_MODEL` (default `gpt-5.2`). An uncached screen uses at most three
model calls: one proposal and two verification calls. If a proposal retains the exact
original wording, no verification calls are needed. There are no SDK retries here.

Results, including original-content fallbacks, are reused within the current Streamlit
session. Reruns and revisiting a screen do not repeat model calls for the same inputs.
Changes to original content/citations, target audience, cited evidence, model or prompt
versions require fresh generation and verification. Disabling adaptation shows the
original. A new browser session has no
verification cache. Cached failures remain original until inputs change or a new
session starts.

Both checks remain fallible; accepted wording stays DRAFT and requires human review.
