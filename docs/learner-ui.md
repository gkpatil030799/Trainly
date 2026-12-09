# NiceGUI dashboard and learner interface

The dashboard links to a read-only interface for the existing `Lesson` schema.
PDF uploads and author operations call the existing services through FastAPI;
lesson rendering itself does not need a database or API key. The Streamlit viewer
is unchanged. See [HTTP API setup and endpoints](api.md).

## Launch

```bash
uv sync --locked
```

Start the backend from the directory containing your existing `.cache/trainly` data:

```bash
uv run uvicorn trainly.api:app --host 127.0.0.1 --port 8504
```

In a second terminal, run:

```bash
export TRAINLY_API_URL=http://127.0.0.1:8504
uv run python -m trainly.learner_ui
```

Open `http://localhost:8503` on the computer running that command. A custom file can
be selected with `TRAINLY_LESSON_PATH`; `TRAINLY_LEARNER_PORT` overrides the default port.
The homepage is `/`; Training Modules at `/training-modules` links to the configured
lesson at `/learn`. That optional static page reads `output/lesson.json` by default;
generated previews and Saved Trainings use the HTTP backend.

```bash
TRAINLY_LESSON_PATH=/path/to/lesson.json uv run python -m trainly.learner_ui
```

PowerShell equivalent:

```powershell
$env:TRAINLY_LESSON_PATH = 'C:\path\to\lesson.json'
uv run python -m trainly.learner_ui
```

## Design and behavior

The homepage uses Trainly's existing blue/navy theme and branding with a desktop
sidebar, three linked summary cards, one training action area and one Current Run card.
On mobile the native drawer starts closed and can be opened from the menu button.
The Knowledge Base selector calls the API client; FastAPI reuses
`list_knowledge_bases()` from the local catalog.
It displays names and binds UUID values to page-local `selected_knowledge_base_id`
state. Selection remains during interactions on that page and is isolated between
clients; reloading or leaving the homepage resets it. Empty catalogs show
"No knowledge bases exist yet."; unreadable catalogs show a loading error and
disable the selector. Catalog files are never read or parsed directly by the UI.

The compact **Create Knowledge Base** button opens a name/optional-description
dialog. Create calls the API's existing catalog service, reloads the dropdown, and
selects the new UUID. Empty and duplicate names show validation messages; save
errors keep the dialog open. Cancel closes it without saving or changing selection.
If saving succeeds but refreshing fails, the dialog reports that distinction and
asks for a page reload, rather than encouraging a duplicate creation attempt.

The current project has no persistent jobs catalog, approval service, account
service, global search or notifications. Summary counts remain **unavailable**.
Current Run tracks the latest upload or training operation on this page using actual
registration/processing callbacks and LangGraph events. Search and notifications remain disabled. Navigation opens
dedicated pages explaining these limitations.

## Upload a document

Select a knowledge base, then choose **Add Documents**. The native NiceGUI
dialog accepts one PDF at a time, bounded by `MAX_PDF_SIZE`. Processing happens
in the backend worker, preserving the homepage layout and keeping the event loop
responsive while NiceGUI polls over HTTP in its own background thread. The selected
knowledge base is captured at the start of each upload.

On the backend, configure the existing `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`,
`POSTGRES_USER`, `POSTGRES_PASSWORD`, `OPENAI_API_KEY` and `TRAINLY_VECTOR_SCHEMA`
environment variables. The schema must already exist. The existing
`setup_vector_store()` opens or initializes its LangChain vector table. Processing
may download Docling models and make billable embedding API calls when caches
are missing. No external services are called merely by viewing the page.

The UI sends its temporary uploaded PDF to FastAPI. The backend calls
`register_uploaded_document()` and removes its temporary transfer copy after processing.
The registered UUID-named copy remains. It calls `process_uploaded_document()` through the existing PostgreSQL and
OpenAI setup, then `assign_document_to_knowledge_base()` only after processing
succeeds. Registration validates the PDF's actual contents, not just its suffix.
Client and server-side handler checks enforce the configured file-size limit.

The dialog shows Processing, Success or Failed. Success requires both indexing
and association. Failures show a retained source UUID when registration succeeded;
provider details are logged rather than exposed in the UI. Existing caches/partial
index writes may remain for later recovery. There is no automatic retry or rollback.
Re-uploading is a new logical-source registration; the UI does not infer that it
replaces an earlier document. Existing UUIDs can be reused through the Python API.

The upload button is disabled without a selection and while its dialog is open.
Closing the dialog does not stop its work. **Add Documents** or **View progress**
reopens the same running upload; it does not start a second job. Current Run
remains visible. The uploader is disabled while its file processes. Native upload
progress covers file transfer; **Uploaded** means registration actually succeeded,
**Processing** covers ingestion/indexing, and **Indexed** requires successful
indexing and knowledge-base association. No finer-grained milestones are inferred. This remains a local MVP using
the catalogs' sequential-writer storage conventions, not coordinated multi-worker
ingestion. Uploaded PDFs have no recorded edition or original URL. These fields
stay empty; exact empty metadata is preserved by the existing training schemas. Generate Training enables for any selected KB; metadata/readiness
errors are reported when its existing workflow resolves that KB's sources.

## Generate a draft training plan

Select a knowledge base and click **Generate Training**. The dialog requires a
topic, target audience and a positive whole-number duration in minutes. Native
NiceGUI validation checks the fields before starting services. The backend worker passes
the four KB input values to the existing LangGraph workflow using its injected
vector store/model and matching schema. Model and database clients are initialized
outside the graph node using the existing connection helpers.

The optional multiline **Additional Instructions** field accepts preferences such as
practical examples or beginner-friendly emphasis. Empty/whitespace-only input is
treated as absent. The existing TrainingRequest carries it to Training Design
(prompt training-design-v9) and visual planning (presentation-planning-v12).
Preferences cannot override source restrictions, factual verification, original
teaching content, citations or visual validation. Examples still need retrieved
support; a preference never authorizes invented content or a forced visual.
Saved drafts retain the field inside training_request; older JSON without it
loads with additional_instructions=null. No workflow nodes or order change.

Use the same PostgreSQL/OpenAI variables as uploads, plus these optional settings:

- `TRAINLY_TRAINING_MODEL`: default `gpt-5.2`.
- `TRAINLY_TRAINING_REASONING_EFFORT`: default `medium`; must suit the selected model.

After submission, the form gives way to three actual workflow stages: Training
Design, Adaptation & Verification, and Learning Experience. Generation runs through
the backend worker; NiceGUI's `run.io_bound()` starts the HTTP request and polls
its run ID. Submit is disabled while running; Close stays enabled.
The homepage's Current Run remains visible, and **Generate Training** or **View
progress** reopens the same running dialog. Other clients remain independent.
No model call is made merely by opening the dialog. Actual generation can incur
OpenAI query-embedding and LLM charges.

Completed means the workflow returned a validated **draft TrainingPlan and adapted Lesson**, not that
training is approved, complete in coverage, or published. Source restrictions,
grounding verification and revision are still owned by the existing agent. Empty
KBs and resolver/validation errors are displayed without invented metadata or
fallback sources. Failures identify the active graph stage when known; provider
details are logged rather than exposed. Retry uses the existing input fields.
Success shows “Your training draft is ready!”, its actual title and screen count.
**Edit details** reopens the form before another generation is submitted.

After completion, click **Preview Training** to view the adapted lesson in a
client-local dialog. The preview reuses the existing screen and citation renderer,
with Previous/Next navigation, objectives, audience, DRAFT status and evidence gaps.
It remains a draft for human review; previewing does not approve or publish it.
The existing workflow's `PresentationPlan` is passed with the adapted lesson.
The preview reuses `validate_screen_order()` and maps presentation types by their
one-based `screen_number`. A caption shows the effective presentation type.

- Explanation preserves the existing teaching-point cards.
- Comparison uses two responsive columns plus an optional shared-information card.
  Group labels are generic; all factual wording comes from complete lesson points.
- Step-by-step uses NiceGUI's native vertical stepper, with numbered headers and
  Previous step/Next step controls separate from lesson navigation.
- Timeline uses native timeline entries with generic stage numbers, no invented
  dates, durations or event titles.

All formats preserve citations in the existing collapsible source section.
`ScreenPresentation` now optionally holds one-based `point_indices`,
`comparison_groups` (exactly two nonempty index lists for comparison), and
`shared_point_indices`. The existing structured planning call fills these fields;
no extra model calls are added. It returns references only, never new teaching text.
The planner prompt is versioned as `presentation-planning-v12`.

Numeric bar blocks can optionally carry a `NumericComparison` with a copied
measure, unit, two periods and the complete supporting teaching point. Their
existing `values` field holds the two exact amounts, including signs/currency.
The copied fields are checked against the complete quoted teaching point. Supported
forms begin with `In/For <period>, <measure> was/were …` or
`<measure> for <period> was/were …`, followed by an explicit `compared with`,
`versus`, or `vs` comparison, optionally in parentheses. Both periods must be
distinct years or quarters of matching granularity. Exact alphabetic units,
abbreviations, unit ratios such as `mg/L`, `%` and `°C/°F` are supported;
case, currency, signs and scale are copied without conversion. The measure can
retain a parenthetical qualifier, such as `other income (expense), net`.
This evidence path does not depend on `numeric_options()`. A number merely
appearing in a point is insufficient. The complete same-measure/value/unit/period
sentence must match. Qualified, ambiguous, mixed-measure, undated or other
unsupported forms retain Explanation. This is bounded syntax validation, not a
general language or financial parser. The original teaching point remains
unchanged and visible in supporting details.
Only one such block may reference that point; original wording and citations stay
available through the existing components. Existing plans omit `comparison` and
continue using the original extraction/validation path. There is still one
planning call, with no additional judge call.

`resolve_screen_presentation()` validates coverage of every point exactly once,
index bounds, group count and original order within each group. Timeline and
process references must be the full original point order, with at least two points.
A single point containing several events is never split into new events/steps.
Comparison may group points into columns, keeping original order inside each group
and the shared section. No criteria, advantages or disadvantages are generated.

Legacy plans still load because the new fields default to empty lists. Missing,
invalid or incomplete specialized structures fall back to Explanation. Missing or
invalid screen-level plans also render the complete lesson through Explanation,
with a visible notice. Rendering never calls models or retrieval.

Index validation proves complete text coverage, not semantic suitability. Whether
points genuinely describe chronology, an ordered process or independent comparison
groups remains a judgment made by the existing LLM call. Its instructions require
Explanation when qualifications or relationships are ambiguous. Human review is
still required; this is not a guarantee of factual or instructional correctness.

Built-in components follow the official documentation:
[NiceGUI stepper](https://nicegui.io/documentation/stepper),
[NiceGUI timeline](https://nicegui.io/documentation/timeline),
[Quasar cards](https://quasar.dev/vue-components/card/),
[Quasar stepper](https://quasar.dev/vue-components/stepper/) and
[Quasar timeline](https://quasar.dev/vue-components/timeline/).

The plan is available in `ui.context.client.storage["training_plan"]`, the lesson
in `adapted_lesson`, the presentation plan in `presentation_plan`, and the original resolved request in `training_request`. Its KB ID is in
`training_plan_knowledge_base_id`. A new valid generation clears these results and removes the previous preview before work begins,
so a failed run cannot expose stale success. Preview requests check the KB identity
and running state. Missing/invalid adapted lesson output fails explicitly.
Storage is isolated per client and survives closing dialogs, but resets on
reload/navigation. No shared lesson file is written. The existing agent's latest-run
audit remains unchanged. Explicit Save Draft snapshots persist separately. Training Modules and
`/learn` still open the configured Lesson JSON. Ingestion Current Run is unchanged.

## Save and reopen generated drafts

Use **Save Draft** in the completed generated preview. The homepage and preview
link to **Saved Trainings** at `/saved-trainings`, where each draft shows its
title, knowledge-base name/ID, creation timestamp and an **Open Draft** action.

`training_drafts.py` stores one UTF-8 JSON file at
`.cache/trainly/training_drafts/<draft_id>.json`. Keep this directory when
clearing disposable caches. The snapshot contains UUID `draft_id`, aware
`created_at`, knowledge-base ID/name, original `training_request`, final adapted
`lesson`, and validated `presentation_plan`. The title, citations, evidence gaps,
source identities/versions and nullable duration remain in the existing nested
models rather than being duplicated in separate fields.

The generation run's UUID is reused on Save, making queued/repeated saves
idempotent. Existing IDs cannot replace different content. A complete temporary
file is flushed and atomically renamed; incomplete temporary files are not listed.
Source registrations, catalogs, manifests, vectors and embeddings are not changed.

Loading validates existing Pydantic models, screen coverage, presentation validity
and citation membership in the original source versions. Invalid files are
reported individually; other drafts remain available. Reopening reads only this
JSON and uses the existing renderer, without model, retrieval or ingestion calls.
The DRAFT label, incomplete status, evidence gaps and citations remain visible.
Navigation is page-local; saved files are shared within this local application.

Saving requires the original resolved TrainingRequest and a final PresentationPlan.
Older unsaved sessions without those values cannot be reconstructed safely.
Snapshots use current schema/validation rules; no schema-migration machinery,
editing, approval, publishing or durable running-job recovery is included.

## Current Run

The existing card shows the filename, knowledge-base name captured at upload start,
current operation, and observed stage states:

- **Uploaded:** `register_uploaded_document()` returned a persisted source.
- **Processing:** the existing processing/association call is being executed in
  the background. No parsing, chunking or embedding milestones are exposed.
- **Indexed:** processing and knowledge-base association both returned successfully.
- **Failed:** registration, processing or association failed. Only stages whose
  completion was observed remain marked complete; Indexed stays pending on failure.

Before registration completes, the card reports Registering PDF and leaves all
stages pending. Uploaded is a short-lived milestone before Processing, with its
completed marker retained. No artificial delay, percentage, or training stage is
added. The callback runs on the UI event loop and refreshes only the Current Run
card, preserving selections and the approved page layout.
Files rejected by the picker show a dialog error without starting an ingestion run.

Run state is isolated per NiceGUI page/client. It resets on reload and is not a
global or persistent job history; a fresh page says "No ingestion started on this
page." The Jobs destination remains unavailable. Closing the dialog does not
cancel processing. Reload/disconnect recovery and cross-client monitoring are not
implemented.

## Existing learner

Training Modules shows the actual file selected by `TRAINLY_LESSON_PATH`, including
its DRAFT status, and distinguishes missing files from invalid files. This is a
configured lesson preview, not a persistent training catalog. Existing Python
ingestion and training workflows are reused; no custom backend endpoints were added.
Approval and publishing remain outside this interface. Saved generated drafts are available separately at `/saved-trainings`.

The learner view at `/learn` retains:

- White header with Trainly branding, the original lesson title and DRAFT badge.
- Fixed 300px desktop sidebar with numbered screens and expandable objectives/gaps.
- Blue active screen and progress, a rounded white explanation card, and Previous/Next.
- Exact teaching wording; compact document/page citations expand to read-only full metadata.
- Background `#F6F8FC`, primary blue `#2463EB`, navy headings and subtle shadows.

Each page creates its own navigation state. No state is shared between clients;
reloading the page starts at the first screen. Progress represents position through
the screens, not a knowledge assessment or approval. The header keeps long original
titles on one line with an ellipsis and full-title tooltip. Expanded sidebar sections
scroll when their original content is long.

The real FDA draft has five screens with its existing titles. No mockup text,
temperature graphics, inferred timelines, or generated takeaways are substituted.
Desktop layout is the target for this stage.

## Checks

```bash
uv run pytest tests/test_document_upload.py tests/test_home_ui.py tests/test_learner_ui.py -q
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

Upload tests use isolated catalogs and real registration, versioning and association
functions with mocked processing/provider boundaries. They use NiceGUI's native
user simulation, not a live OpenAI/PostgreSQL end-to-end run. Earlier read-only
browser validation used the existing FDA lesson. Automated tests need no API key
or database.
Generation tests cover validation, dependency setup, workflow invocation, result
storage, client isolation, failures and event-loop responsiveness. One test executes
the real compiled graph with mocked source resolution/agent execution; provider and
database boundaries are mocked, not live end-to-end verification.

## Progress and session limits

The three existing nodes use LangGraph's documented `Runtime.stream_writer` to
emit stage start/completion events. The UI consumes `custom` and `updates` stream
modes, forwarding progress from its worker onto the NiceGUI event loop. No new
graph nodes, timers, checkpoints or percentages are added. Failure leaves subsequent
stages pending. Adaptation completion includes the existing safe fallback to
original wording when verification rejects a proposal; it does not mean every
screen's wording was changed.

Run IDs prevent late callbacks from older operations replacing Current Run, which
shows the latest operation started on this page. If an upload and training overlap,
older work continues but no longer owns Current Run. Results and dialogs are
client-local, not persistent jobs; reloads, disconnects and server restarts are not
a durable resume mechanism. Existing agent audit-file behavior is unchanged.

The selected KB name is shown explicitly. Associated-document counts come from the
existing mapping function and are not presented as proof of complete indexing.
The normal source resolver checks index availability when generation starts.

## Feedback interpretation (Python only)

`training_feedback.TrainingFeedback` identifies a saved draft and feedback text;
`screen_number=None` means whole-training scope, otherwise it selects one one-based
screen. Load the snapshot with `load_training_draft()` and pass it, the feedback,
and the existing configured `ChatOpenAI` model to `interpret_feedback()`.

One structured-output call returns wording, visual, content, multiple, or
unclear/unsupported intent, with requested changes and affected screens. Python
rejects mismatched draft IDs and out-of-scope screen references. Ambiguous requests
require clarification and have no action targets. `feedback_targets()` describes
existing adaptation/verification, presentation-planning, or training-design entry
points; it never calls them. Interpretation itself does not execute revisions, edit
a draft, retrieve evidence, add UI, or establish factual support for requested
changes. The visual-only proposal function below is a separate, explicit call.
Offline mocked tests validate schemas and wiring, not live classification accuracy.

### Visual-only feedback proposals (Python only)

Load a snapshot with `load_training_draft()`, then call
`propose_visual_revision(draft, feedback, interpretation, model)` with the existing
validated `TrainingFeedback` and `FeedbackInterpretation`. This step accepts only
visual-presentation feedback explicitly scoped to one existing screen. Mixed,
whole-training, unclear, and nonvisual requests are rejected before any model call.

The existing `plan_presentation()` makes one structured planning call on a copy of
that screen from the saved final adapted Lesson, with the original training context
and user feedback. Screen numbering is locally 1 for that call, then restored to
its original position. Existing visual/numeric/coverage validation applies. Invalid
proposals raise a validation error instead of being silently accepted as revisions;
invalid optional numeric labels retain the existing safe label fallback. If the
requested visual is unsupported, the planner may explicitly propose Explanation,
including an unchanged layout. A proposal is not a guarantee the preference was met.

The return value is a complete `PresentationPlan` copy, with unrelated screens
unchanged. The original Lesson, citations, objectives, versions, draft status and
saved file remain untouched. This does not regenerate content, call retrieval,
update the UI, save a version, or overwrite the draft. Review the returned proposal
before explicitly accepting/saving it as described below. Tests mock the planner's provider boundary;
no live revision-quality evaluation or paid call has been performed.

### Wording-only feedback proposals (Python only)

`propose_wording_revision(draft, feedback, interpretation, store, model)` accepts
wording-only feedback for one selected screen and returns `(Lesson, PresentationPlan)`
copies for review. Mixed, whole-training, unclear or mismatched requests fail before
retrieval or model usage. The store and model are caller-provided existing dependencies.

Exact cited chunks are read through `retrieve_cited_chunks()` using the saved source
identities and versions; no similarity search or query embeddings are used. Missing
citations, unavailable indexed chunks or blank evidence block revision before any
LLM call. Stored drafts contain citations, not complete evidence, so the original
indexed chunks must still be accessible. Evidence is never invented or bypassed.

The existing adaptation proposer receives the feedback as a wording preference.
The unchanged meaning-preservation and source-grounding checks must both pass.
Failed checks raise a rejection instead of returning an unverified revision. An
unchanged proposal is reported as no change, not as a successfully verified edit.
A successful attempt uses up to three calls: proposal, meaning check, grounding
check. These calls have only been mocked in this step; no live quality claim is made.

Only the selected screen's teaching points change. Titles, citations, source versions,
objectives, lesson metadata, evidence gaps and other screens remain intact. Existing
presentation safeguards recheck that screen's saved layout against the revised text;
a stale or invalid visual falls back to Explanation. Compatible layouts remain.
The proposal function performs no extra visual-planning call or file write.
Acceptance and saving are separate actions described below.

### Saved-training feedback UI

Open **Saved Trainings → Open Draft → Give Feedback**. The dialog initially selects
the current screen; select another screen if needed and enter free-text feedback.
**Preview Revision** runs the existing classifier and then either the visual-only
or wording-only proposal function in NiceGUI's background I/O worker. Mixed and
content-level requests are not executed; unclear requests show the classifier's
clarification question. Validation, missing-evidence and provider failures show an
error and allow retry. An unchanged visual proposal is explicitly identified.

Original and Proposed Revision appear side by side on desktop and stack on small
screens, using the same visual renderer and expandable citations as the lesson
preview. Proposals remain DRAFT and temporary. **Discard / Close** deletes the
comparison without changing the original preview or file. Editing feedback or
changing the selected screen clears the displayed comparison. Changed proposals
offer Accept Revision, which saves a separate draft version as described below.

Form/proposal state belongs to the current client and dialog. Submission disables
inputs while running; late results from discarded/replaced dialogs are ignored.
Discard does not cancel an already-running provider request. The existing
`TRAINLY_TRAINING_MODEL` and reasoning settings are reused. Wording additionally
requires the configured vector schema and the original indexed evidence; visual
feedback does not initialize a database connection. Automated tests use mocked
LLM/provider boundaries and isolated saved drafts, not live paid requests.

### Accept Revision and basic version history

After reviewing a changed proposal, **Accept Revision** saves a new JSON snapshot
under `.cache/trainly/training_drafts/<new-UUID>.json`. **Open Saved Version** reopens
it using the existing preview without any additional model or retrieval calls.
The original file and preview content are not overwritten. Discard remains available
before acceptance; closing after saving does not delete the saved version.

Snapshots now include `parent_draft_id`, `version_number`, `accepted_feedback` (text),
and `revised_screen_number`. Existing files load as version 1 with no parent or
accepted feedback; no migration or rewrite is performed. A child receives its
parent's version number plus one, along with the unchanged training request, source
versions and knowledge-base metadata. Lesson titles, objectives, status, evidence
gaps, citations and unrelated screens are checked for preservation before saving.
The existing presentation validation still applies. Acceptance persists a previously
verified proposal; it does not rerun verification or establish final content approval.

The UI assigns one stable UUID per displayed proposal. Repeated acceptance/retry
uses that same ID and the existing duplicate-save checks; a storage failure can be
retried without rerunning AI. Atomic temporary-file writes publish complete snapshots.
Saved Trainings lists every version with its parent and accepted feedback; Open Parent
Draft keeps older versions accessible. Saved previews also show version/parent metadata.

Versions are parent-relative, not a global sequence: two independent clients can
both create different version-2 children of the same version-1 parent. Each has a
unique ID and explicit parent; accepting a revision of either child produces version
3 on that branch. This is basic file-based history, with no merging, pruning, publishing,
or approval system. Acceptance remains DRAFT/incomplete as appropriate. Automated
coverage uses isolated snapshots and mocked providers, including reopen in a fresh
Python process, retries, failures, and independent clients. No paid calls were made.
