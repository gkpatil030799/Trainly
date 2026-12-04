# Optional workflow tracing

Trainly uses Langfuse 5.3.0 and the existing LangChain/LangGraph callback integration.
Tracing is optional. It does not change training prompts, execution order, source
restrictions, verification, evaluation algorithms, acceptance rules, or persistence.

## Configuration

Set these before starting Trainly, using the endpoint for your Cloud project:

```bash
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
export LANGFUSE_BASE_URL="https://us.cloud.langfuse.com"
```

EU projects use `https://cloud.langfuse.com`. Keep keys outside Git. All three
variables are required. `LANGFUSE_TRACING_ENABLED=false` disables new tracing.
Restart after changing project configuration because the SDK caches clients.
For models that require Responses API for reasoning with tools, set
`TRAINLY_USE_RESPONSES_API=true`; generation and feedback pass that documented
ChatOpenAI option. The default API selection is unchanged.
Configured tracing exports model prompts, responses, evidence and lesson content.
Manual operations record bounded summaries, paths, existing identifiers, and errors;
PDF bytes, embedding vectors, database/model clients, and callback configs are omitted.

## Entry points and coverage

This map was checked against the UI, CLI and direct Python entry points before
implementation. Names below are stable Trainly operation names. Native SDK child
names such as `LangGraph`, `ChatOpenAI` and `RunnableSequence` are also visible.

| Entry point | Execution order / observed operations | Modules |
| --- | --- | --- |
| NiceGUI catalog | Create/list knowledge bases; load associated documents | `knowledge_bases.py`, `knowledge_base_documents.py` |
| NiceGUI PDF upload | `document.upload` → register → load → version → parse batches → chunk batches → document embeddings → index → associate | `upload_ui.py`, `uploaded_sources.py`, `versioning.py`, `parsing.py`, `chunking.py`, `pipeline.py`, `embeddings.py`, `retrieval.py`, `knowledge_base_documents.py`, `document_upload.py` |
| Pipeline CLI / registered-source Python calls | `ingestion.pipeline` or document processing → download/load → version → same processing stages | `pipeline.py`, `ingestion.py` and the shared modules above |
| NiceGUI training | `training.generation` → resolve sources → nested `training-design` → lesson preparation → adaptation with exact evidence and both checks → presentation planning | `home_ui.py`, `training_workflow.py`, `training_agent.py`, `lesson.py`, `adaptation.py`, `training_validation.py`, `training_revision.py`, `presentation.py` |
| Raw compiled graph `.invoke()` / `.stream()` | Native LangGraph root; same node order and same callback propagated into all stages | `training_workflow.py`, shared tracing helpers |
| Preview | Separate `training.preview` → `preview.prepare`; no model calls | `home_ui.py`, `learner_ui.py` |
| Save/list/reopen/history | `draft.save-current`, `draft.save`, `draft.history`, `draft.list`, `draft.reopen`, `draft.load`, `draft.write` | `home_ui.py`, `training_drafts.py` |
| Feedback proposal/review | `feedback.revision` → classify → targeted visual/wording revision → existing checks → comparison preparation | `home_ui.py`, `training_feedback.py`, `adaptation.py`, `presentation.py`, `learner_ui.py` |
| Accept/discard | Separate short `draft.accept-revision` / `feedback.discard`; acceptance retains the existing parent ID and version rules | `training_drafts.py`, `home_ui.py` |
| Standalone presentation, adaptation, Training Design | Own root when called independently; child operations when already in a workflow | Existing entry points in the modules above |
| Streamlit Q&A and lesson viewer | Question retrieval/generation; exact lesson evidence, proposal/checks and cached wording | `generation.py`, `retrieval.py`, `lesson_viewer.py` |
| Evaluation model/embedding calls | Retrieval report root and semantic-judge root; original case checks, scoring and review status are unchanged | `retrieval_evaluation.py`, `training_judge.py` |

`chatbot.py` delegates to the shared Q&A functions. No changes to the chatbot's UI
or to evaluation/approval policies are needed. Deterministic evaluation of an
existing audit does not make model calls and is not given artificial token usage.
Pure render/navigation callbacks are not traced on every repaint. Preview preparation,
comparison and meaningful user actions are traced instead.

## Implementation walkthrough

- `workflow_trace()` extends the existing safe Training Design context manager.
  It initializes `Langfuse()` before creating a `CallbackHandler` (the tested
  cold-start fix). The SDK creates a parent/current observation and exports in the
  background. Nested operations reuse the current workflow's handler.
- Each outermost Trainly operation starts a new trace, detached from any ambient
  HTTP/WebSocket span. An operation-local context flag preserves nesting even if
  callback creation fails. Existing native LangGraph callback context is retained.
  The prior connection context is restored after success or failure, so later
  save/reopen/accept/discard actions do not inherit a previous action's trace.
- `trace_operation()` is a small sync/async function wrapper for manual operation
  spans and bounded I/O. It preserves signatures, results, exceptions and the
  original execution count. Generators are not wrapped: parsing spans close before
  yielding, and chunk spans cover each existing bounded batch, retaining streaming.
- `trace_config()` merges the current handler with existing callback config without
  adding the same handler twice. Shared model invocation sites forward that config.
  When no tracing config exists, the optional argument is omitted. Raw compiled
  graphs receive a default callback using LangGraph's supported `with_config()`;
  UI runs reuse the enclosing generation callback.
- Request-local `ContextVar`s carry the callback and whether an operation is active,
  not application workflow state.
  LangGraph config supplies it inside raw graph nodes. NiceGUI worker calls copy
  the current Python/OpenTelemetry context explicitly. Concurrent tasks and runs
  remain isolated; draft/source IDs provide correlation between later actions.
- Document embedding requests create one `embedding.document` observation per
  provider batch. Default vector-store query embeddings use thin sync/async
  `create` adapters, injected into the existing OpenAI embedding service. LangChain
  otherwise discards the raw embedding usage response. These adapters return the
  original response and retain provider usage without globally instrumenting OpenAI
  or duplicating LangChain model generations. Caller-supplied embedding services
  remain untouched; custom services need their own integration/usage support.
- Parse/version/embedding/wording caches record hit metadata. Reusing a cached vector
  or adaptation does not create another provider observation or fabricated usage.
  Presentation metadata records validated layouts and fallback screen numbers;
  adaptation metadata records acceptance/fallback reasons without changing checks.
- Exceptions from application work are recorded and re-raised unchanged. Telemetry
  setup, serialization, updates, callbacks, cleanup and flush failures are isolated;
  training, indexing or saving is never retried because an exporter failed.

Training Design rejects revision proposals that change module, slide or teaching-point
counts. It records `revision_error` in the audit and `revision_applied=false` in tracing,
then finalizes the unchanged draft using its initial grounding review. Unsupported
points are removed and recorded as evidence gaps. No extra revision or verification
call is made for an unchanged draft; a plan with no supported content still fails.

The SDK batches exports and manages its shutdown hooks. NiceGUI registers a safe
flush at app shutdown, and the pipeline CLI flushes at exit. There is no blocking
flush per model call or screen. Other standalone Python callers can call
`flush_traces()` in `finally` before exit. A transport/export failure may leave an
incomplete Cloud trace; local application results/audits remain authoritative.

## Inspect one execution and its costs

1. Launch the existing app or pipeline with the variables set. Perform one upload,
   training generation, save/reopen, or feedback action normally.
2. Open the matching Langfuse project's **Traces**. Find `document.upload`,
   `training.generation`, `draft.reopen`, `feedback.revision`, etc. A raw graph call
   has its native LangGraph root. Expand children to inspect the actual execution
   order, source/draft IDs, input/output, durations and errors.
3. For training, the existing `training-design` span is nested beneath generation;
   lesson preparation, adaptation/checks and presentation follow in their existing
   order. Each model invocation has one generation observation.
4. Inspect generation and **embedding** observations for returned model/usage and
   Langfuse's built-in estimated cost. Trace totals include these priced provider
   observations, without copying their usage onto manual parent spans.
5. Missing usage is explicitly unavailable. Missing model pricing means cost is
   unavailable, not zero. Cloud may infer usage/cost; those are estimates, not a
   provider invoice. Trainly introduces no custom prices or cost calculator.
6. Save, reopen, accept and discard are later independent actions linked through
   existing draft/source/version IDs. They must not repeat upstream AI work.

## Offline validation and remaining live checks

Run tests without real project/model credentials so validation cannot export
synthetic traces to a real project or use a paid provider:

```bash
env -u LANGFUSE_PUBLIC_KEY -u LANGFUSE_SECRET_KEY -u LANGFUSE_BASE_URL \
    -u OPENAI_API_KEY uv run pytest -q tests/test_tracing.py tests/test_workflow_tracing.py
```

Tests use the real SDK and in-memory exporter, real LangGraph and LangChain model
callbacks, real local source/draft persistence, and mocked external providers/store.
They check nesting, raw graph and UI-worker paths, parallel graph reuse, duplicate
prevention, embedding usage, cache hits, errors/fallbacks, accepted version linkage,
comparison/discard and optional/failing tracing. Existing UI/cache tests verify that
rendering and business behavior remain intact.

An approved isolated Dimensional Modeling live run exercised upload, generation,
feedback acceptance and reopening after restart, with model/embedding usage and
estimated Cloud costs. The initial Save button was not exercised: browser automation
timed out, and the exact completed result was recovered and saved through the existing
Python function. That run also exposed shared trace IDs across some NiceGUI actions.
The subsequent connection-context isolation fix passed real SDK/in-memory tests,
including concurrent background work. Cloud checks confirmed separate upload and
generation traces, followed by independent save/reopen/feedback/accept/discard
traces using the earlier saved lesson. Initial save used the Python API; feedback,
acceptance and reopening after restart used normal NiceGUI. Discard covered an
unsubmitted form. The invalid-revision recovery was replayed offline against the
actual failed response; a full live generation with that recovery remains untested.
Earlier stored traces are unchanged. Langfuse Cloud subscription/pricing was not
checked. CI remains paused.

Official guidance:

- [LangChain / LangGraph tracing](https://langfuse.com/docs/integrations/langchain/tracing)
- [SDK instrumentation and observations](https://langfuse.com/docs/observability/sdk/instrumentation)
- [Token and cost tracking](https://langfuse.com/docs/observability/features/token-and-cost-tracking)
