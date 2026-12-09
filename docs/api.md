# Local Trainly HTTP API

FastAPI owns knowledge-base operations, uploads, generation, feedback and draft
persistence. NiceGUI calls it through `trainly.api_client`; the existing lesson
renderer and page-local navigation remain in NiceGUI. React can use these same
typed endpoints. The API imports and runs without starting or importing NiceGUI.

## Start locally

From the Trainly directory containing the existing `.cache/trainly` data:

```bash
uv sync --locked
docker compose up -d --wait
uv run uvicorn trainly.api:app --host 127.0.0.1 --port 8504
```

Configure the backend with the existing `POSTGRES_HOST`, `POSTGRES_PORT`,
`POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `TRAINLY_VECTOR_SCHEMA` and
`OPENAI_API_KEY` environment variables. The selected vector schema must exist.
Existing optional model settings and Langfuse keys continue to work; model defaults,
prompts, verification and workflow ordering are unchanged. Real ingestion and
generation can incur provider charges.

In a second terminal:

```bash
export TRAINLY_API_URL=http://127.0.0.1:8504
uv run python -m trainly.learner_ui
```

PowerShell: `$env:TRAINLY_API_URL = 'http://127.0.0.1:8504'` before the same
NiceGUI command. The URL defaults to `http://127.0.0.1:8504`. It is a server-side
NiceGUI setting; no provider keys or database credentials are sent to the browser.
NiceGUI remains at `http://localhost:8503` (`TRAINLY_LEARNER_PORT` can override it).
The optional static Lesson JSON `/learn` page still uses `TRAINLY_LESSON_PATH`.

OpenAPI: `http://127.0.0.1:8504/docs`, `/redoc`, or `/openapi.json`.
No CORS configuration is needed for the current server-side NiceGUI client.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/knowledge-bases` | Create a named knowledge base; optional description. |
| GET | `/knowledge-bases` | List catalog entries with UUIDs. |
| GET | `/knowledge-bases/{id}/documents` | List associated stable document IDs and recorded versions. |
| POST | `/knowledge-bases/{id}/uploads` | Start one PDF upload; multipart `file` and optional UUID `run_id`. |
| POST | `/training-runs` | Start training with KB UUID, topic, audience, duration, optional instructions and `run_id`. |
| GET | `/runs/{id}` | Read queued/running/completed/failed status, progress events, result or error. |
| GET | `/runs/{id}/result` | Retrieve a completed upload, training result or revision proposal. |
| POST | `/training-runs/{id}/draft` | Save the backend's completed lesson, validated plan and original request. |
| GET | `/drafts` | List saved versions and unreadable filenames. |
| GET | `/drafts/{id}` | Reopen a persisted draft, including older compatible JSON. |
| POST | `/feedback-runs` | Classify feedback and propose a supported screen-level revision. |
| POST | `/proposals/{id}/accept` | Save an accepted proposal as the next version, preserving its parent. |
| DELETE | `/proposals/{id}` | Discard a proposal; leave persisted drafts unchanged. |

Request/response field names and schemas are documented in OpenAPI. Training results
contain `training_plan`, final adapted `lesson`, `presentation_plan` and the original
`training_request`. Lessons retain DRAFT/incomplete status, citations and evidence gaps.

## Start once, then poll

Upload, generation and feedback return HTTP 202 with a `run_id`. Submit once, then
poll `GET /runs/{id}`. Progress includes actual completed and active stages; no
percentages or parsing/embedding milestones are invented. `/result` returns HTTP
409 until a result is available. A failed run has `status: "failed"` and `error`;
reading it never retries the operation.

Clients can supply a UUID `run_id`. Repeating the same start request with that UUID
returns the existing run; reusing it for different inputs returns HTTP 409. Upload
identity includes the selected KB, filename and file content. GETs, reopening previews
and drafts, saving a completed run and accepting a proposal do not invoke models.
Repeated saves/acceptances use the same draft UUID and cannot create duplicate
versions. An explicit new generation with a new UUID is new paid work.

Feedback body example (UUID values must identify an existing saved draft):

```json
{
  "run_id": "6f536fce-0bca-4a35-bb47-710483b81434",
  "feedback": {
    "draft_id": "3076d7e3-b15a-4370-822a-65c14ae63cb8",
    "screen_number": 1,
    "feedback_text": "Make the presentation clearer."
  }
}
```

The server loads the authoritative draft, classifies feedback, and reuses existing
visual or wording revision and verification functions. Clients cannot submit arbitrary
lesson content to acceptance. Unsupported requests fail clearly. Discard and acceptance
are mutually exclusive. Accepting preserves the DRAFT status and original source versions.

## Storage and execution limits

- Existing JSON catalogs, source PDFs, versions and drafts remain in their existing
  locations relative to the **backend's working directory**. No migration is needed.
  Start it from the original data directory to see existing saved drafts.
- One worker thread runs long operations sequentially. Request handling and polling
  stay responsive. Tracing context is copied into the worker; existing Langfuse
  instrumentation and graceful export flushing are reused.
- Run results and pending proposals are held in memory until backend restart.
  Save drafts before restarting. Persisted drafts/accepted versions survive restart;
  unknown old run IDs return 404 and never restart work. Idempotency records also
  expire on restart. Graceful shutdown waits for accepted work; a process crash does
  not automatically resume jobs.
- Registration survives processing failure for troubleshooting. Association only
  occurs after successful processing. Existing partial caches/index writes may remain;
  there is no automatic rollback, retry, replacement upload or cancellation.
- This is a local MVP: no authentication, multi-worker coordination or durable job
  queue. Keep the API bound to loopback. Runs are separated by UUID; NiceGUI selections,
  dialogs and screen navigation remain client-local. This is not tenant authorization.

## Offline verification

`tests/test_api.py` runs a complete workflow over a real local Uvicorn HTTP server
with NiceGUI stopped. It uses real registration, versioning, association, LangGraph,
validation and JSON persistence, with Docling/model/embedding/database boundaries
mocked. It checks revision acceptance/discard, restart/reopen, progress, failures
and duplicate-request behavior. UI simulations use HTTP routes through TestClient.
These checks demonstrate integration, not live provider or PostgreSQL availability.
