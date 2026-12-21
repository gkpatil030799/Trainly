# Trainly

### AI-Powered Training Generation from Enterprise Knowledge

**Trainly is an agentic AI application that transforms company documents into structured, source-grounded training experiences with human-in-the-loop review and revision.**

Instead of manually converting lengthy documentation into employee training, users can upload their knowledge sources, generate instructional content, review AI-selected presentation layouts, and refine training through natural-language feedback.

**Project Status:** Working MVP | Local-first | Human-reviewed

---

## The Problem

Organizations maintain large volumes of technical documentation, procedures, policies, and reference materials.

Turning these documents into effective employee training creates several challenges:

- **Time-consuming development:** Subject matter experts manually extract information and organize training.
- **Inconsistent learning experiences:** Training quality depends on who creates it.
- **Traceability:** It's difficult to verify which source documents support individual training statements.
- **Expensive revisions:** Updating training requires repeated manual editing and review.

## The Solution

Trainly uses agentic AI and retrieval-augmented generation to turn existing organizational knowledge into structured learning experiences.

Users can create knowledge bases, generate training tailored to specific audiences, review source-grounded content, and request improvements through natural-language feedback.

The application retains citations, highlights evidence gaps, and allows users to save and revise training without losing previous versions.

## Demo

## Key Features

| Feature | What Users Can Do |
|---|---|
| **Knowledge Base Management** | Create knowledge bases and organize training source documents. |
| **Document Upload** | Upload PDF documents and make their content available for training generation. |
| **AI Training Generation** | Generate structured training by specifying a topic, target audience, duration, and optional instructions. |
| **Interactive Training Preview** | Navigate generated lessons with explanations, comparisons, timelines, step-by-step layouts, and supported visualizations. |
| **Source Citations** | Review supporting document references and identify evidence gaps in generated training. |
| **Save & Reopen Training** | Save generated drafts and reopen them later without regenerating content. |
| **AI-Powered Feedback** | Request wording or visual improvements using natural-language feedback on individual screens. |
| **Revision & Version History** | Compare original and proposed revisions, accept or discard changes, and access previously saved versions. |

---

## System Architecture

![Trainly System Architecture](docs/images/trainly-system-architecture.png)

Trainly separates AI reasoning, evidence verification, presentation generation, and persistence into distinct responsibilities.

NiceGUI calls a local FastAPI backend over HTTP. FastAPI owns workflow execution,
progress and persistence, while NiceGUI retains forms, review dialogs and lesson
navigation. The same typed HTTP API can serve a future React frontend.

### Core AI Components

**1. Retrieval-Augmented Generation (RAG) Foundation**

Processes and indexes source documents using embeddings and PostgreSQL/pgvector, then retrieves relevant, version-specific evidence with citations to ground training generation and verification.

**2. Training Design Agent**

Retrieves relevant information from the selected knowledge base and generates learning objectives, structured training content, and source citations.

**3. Content Adaptation Agent**

Refines teaching content for the target audience while preserving factual meaning and checking source grounding.

**4. Learning Experience Agent**

Determines how verified teaching content should be presented using supported visual layouts, such as explanations, comparisons, timelines, processes, and numeric comparisons.

### Human-in-the-Loop Feedback

Review and revision are part of creating the training.

Users select a screen, describe a wording or visual change, and compare the proposed revision with the original. Trainly reuses the relevant existing agent and checks the proposed changes.

Accepting saves a new draft version; discarding keeps the current draft. Users can repeat this loop until satisfied, with previous versions preserved.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Programming Language | Python 3.12+ |
| Agent Orchestration | LangGraph |
| LLM Integration | LangChain, OpenAI |
| Data Validation | Pydantic |
| Document Processing | Docling |
| Vector Database | PostgreSQL, pgvector |
| User Interface | NiceGUI, Quasar |
| HTTP Backend | FastAPI, Uvicorn |
| Data Visualization | Apache ECharts |
| Draft Persistence | JSON |
| Development & Testing | uv, pytest, Ruff, mypy |
| Database Runtime | Docker Compose |

## Engineering Design Decisions

**Evidence-grounded generation**

Training content is generated from indexed source documents, with citations and verification checks to help identify unsupported claims.

**AI reasoning with deterministic validation**

LLMs handle content generation and presentation planning. Python and Pydantic enforce structural and rendering constraints.

**Specialized agent responsibilities**

Trainly uses separate components for training design, content adaptation, and learning-experience planning, coordinated through LangGraph.

**Targeted feedback-driven revision**

Users can request changes to individual screens without regenerating the entire training.

**Human oversight**

AI-generated content remains in DRAFT status. Users review proposed revisions before accepting them.

---

## AI Evaluation & Reliability

Trainly incorporates evaluation mechanisms to assess **RAG retrieval quality, factual grounding, and training-content completeness**.

- **Retrieval Evaluation:** Recall@K, Precision@K, and MRR.
- **AI Quality Evaluation:** LLM-as-a-Judge, citation validation, and human calibration.
- **Content Verification:** Meaning-preservation and source-grounding checks.

**Evaluation highlights:** Across 5 scenarios and 29 training screens, Trainly preserved 100% of teaching-point positions (77/77) and citation occurrences (50/50) during content adaptation.

*These results measure structural preservation, not independently verified factual accuracy or learning effectiveness.*

[Evaluation Methodology](docs/training-feedback.md)

---

## Getting Started

### Prerequisites

- Python 3.12+
- uv package manager
- Docker and Docker Compose
- OpenAI API key
- Git

### 1. Clone the Repository

~~~bash
git clone https://github.com/gkpatil030799/Trainly.git
cd Trainly
~~~

### 2. Install Dependencies

~~~bash
uv sync --locked
~~~

### 3. Configure Environment

Configure the following environment variables:

~~~text
OPENAI_API_KEY
POSTGRES_HOST
POSTGRES_PORT
POSTGRES_DB
POSTGRES_USER
POSTGRES_PASSWORD
TRAINLY_VECTOR_SCHEMA
~~~

The selected PostgreSQL schema must already exist. Document processing and training generation may incur OpenAI API costs.

### 4. Start PostgreSQL

~~~bash
docker compose up -d --wait
~~~

### 5. Run Trainly

Start the backend from the existing Trainly data directory (the directory containing
`.cache/trainly`). It owns the database credentials, AI configuration and persistence:

~~~bash
uv run uvicorn trainly.api:app --host 127.0.0.1 --port 8504
~~~

In a second terminal, start the existing NiceGUI frontend:

~~~bash
export TRAINLY_API_URL=http://127.0.0.1:8504
uv run python -m trainly.learner_ui
~~~

Open **http://localhost:8503** in your browser.
The backend's interactive OpenAPI documentation is **http://127.0.0.1:8504/docs**.
Use one backend process, without `--workers` or automatic reload during jobs.

See [HTTP API and workflow usage](docs/api.md) and
[NiceGUI Setup and Limitations](docs/learner-ui.md).

---

## Retrieval configuration

`retrieve_chunks()` defaults to hybrid retrieval: up to 30 PGVector semantic
candidates and 30 LangChain BM25 candidates, combined by `EnsembleRetriever`
with semantic/BM25 weights **0.8/0.2**, RRF constant **60**, and **12 unique
chunk IDs** returned. Explicit `top_k` values expand the candidate pool as needed.
BM25 keeps the experiment's default whitespace (`str.split`) preprocessing.

Use `TRAINLY_RETRIEVAL_MODE=semantic` before starting the backend to retain
semantic-only retrieval. The default is `hybrid`. Both paths enforce the existing
embedding-model, edition and exact source-version restrictions. Knowledge-base
selection remains the resolved `source_versions` supplied by the existing callers.
The response shape is unchanged: `similarity` remains an actual cosine relevance
score, even when RRF changes the result order. Exact citation lookup, continuation
retrieval and agent call limits are unchanged.

The first hybrid search lazily builds BM25 from its filtered PostgreSQL corpus.
A process-local LRU holds at most eight corpora, keyed by the actual database
connection/index scope and normalized effective filters. New store handles for
the same scope can reuse the cache. Concurrent requests share a protected build;
their candidate limits and returned metadata do not mutate the cached index.

Each search checks a compact fingerprint of matching PostgreSQL row identities
and MVCC tuple versions. Additions, removals, replacements and upserts invalidate
the entry, including committed changes made outside this process. A cold load uses
one read-only repeatable-read snapshot. A final signature check prevents returning
a mixture if indexing changes during the search; that request fails clearly,
without automatically repeating its paid query embedding.

There is one query embedding per nonempty hybrid search. Candidate expansion and
keyword-only result scoring reuse that vector. Cache hits fetch no corpus text,
but still scan matching row-version information twice for freshness. Cache capacity
is bounded by corpus count, not a fixed byte budget; cold builds serialize under a
process-local lock. Each backend process has its own cache. Create stores through
`create_vector_store()` so their actual engine/schema are registered. The small
snapshot adapter uses the pinned `langchain-postgres==0.0.19` engine pool; BM25,
fusion and vector searches use the official LangChain implementations.

---

## Testing & Reliability

Trainly uses automated testing to validate its core workflows, including document processing, training generation, content verification, presentation planning, draft persistence, and feedback-driven revision.

~~~bash
uv run pytest -q -m "not integration"
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
~~~

Key safeguards include:

- Source-version tracking and citation preservation.
- Meaning-preservation and source-grounding verification.
- Structured validation of AI-generated presentation plans.
- Safe handling of unsupported or invalid revisions.
- Atomic draft persistence and version history.
- Independent client UI state.

Automated tests primarily use mocked model and database boundaries. Selected live workflows have been evaluated, but the MVP still requires human review of generated content.

---

## Optional workflow tracing

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` before
starting Trainly to trace uploads/ingestion, training generation, previews, saved
drafts, and feedback/revisions in Langfuse Cloud. Model calls use the standard
LangChain callbacks; document/query embeddings retain returned provider usage.
Later save/reopen/accept/discard actions have separate traces linked by existing IDs.
Missing configuration or telemetry failures leave application work operational.
Usage and cost remain unavailable when not supplied or priced; cache reuse does not
invent provider usage. No custom pricing is used.

See [Langfuse coverage, setup, tests and walkthrough](docs/langfuse.md).

---

## CI and optional AI evaluation gates

[CI](.github/workflows/ci.yml) runs on pull requests and pushes to `main` using
Python 3.12, locked uv dependencies, Ruff, mypy, and non-integration pytest tests.
The standalone legacy `chatbot.py`, `generation.py`, and `lesson_viewer.py` modules
and their dedicated tests are excluded from these scoped checks, without deleting
them. Quality checks need no database, API credentials, or cached datasets; the
chunking tests use a small in-memory tokenizer and CI disables Hugging Face downloads.

The standard checks also run an **offline retrieval regression gate**:

```bash
uv run python -m trainly.retrieval_regression
```

It replays 73 frozen semantic/BM25 candidate lists through the current production
fusion function and configuration. It uses no database, embeddings, model calls,
document text, cached datasets outside the repository, or telemetry exports.
The fixtures preserve the supplied v2 benchmark labels and source identities;
the replay contains candidate IDs and query hashes, with no saved final rankings.
The frozen baseline metrics live separately in `retrieval_baseline_v2.json`, so
live evaluations do not need to load saved candidate rankings.
Fixture identity, all three datasets and all 73 cases must validate before scoring.

Overall blocking minimums live in `OFFLINE_RETRIEVAL_THRESHOLDS` in
[config.py](src/trainly/config.py). Recall, precision and MRR reuse the existing
evaluation functions. Essential coverage counts a requirement only when every
chunk in at least one valid alternative set is present. Complete evidence requires
all requirements. Each question has equal weight in dataset and overall averages.
Precision and MRR are monitoring only; dataset declines against the frozen v2
baseline produce warnings. The baseline and labels are never updated automatically,
and the labels remain `pending_human_review`.

The CLI writes metrics, thresholds, pass/fail and incomplete question IDs to
`GITHUB_STEP_SUMMARY`. Use `--output path.json` or `--summary path.md` locally.
Invalid fixtures, failed/missing cases or missed blocking minimums return a nonzero
exit code. The `ci-status` job requires the standard checks, including this gate,
to succeed independently of the paid evaluations. This is a deterministic fusion
and scoring regression check; it does not measure fresh semantic/BM25 retrieval,
parsing, index quality, or factual grounding.

Retrieval-related PRs additionally require a separate **live retrieval quality
gate** after the standard checks pass. It uses fresh query embeddings and the
existing indexed corpus through production retrieval, with the same scorer,
alternative evidence rules, thresholds and baseline warnings as offline replay.
The always-running `ci-status` requires live success for those PRs; an unexpected
skip, trust/configuration failure, cancellation or failed evaluation blocks it.
Unrelated PRs and pushes to main keep standard/offline checks without paid queries.

Live execution requires a protected `retrieval-evaluation` environment, reviewed
same-repository code, operator activation, a reachable read-only evaluation database,
an existing catalog snapshot and evaluation credentials. Missing prerequisites fail
a required evaluation; they do not silently pass. See
[live retrieval CI setup](docs/live-retrieval-ci.md) for exact trigger patterns,
secrets/variables, environment/branch protection, metadata export and cost controls.
No remote settings or successful live CI execution are implied by this local work.

The existing separate job is prepared to run **all three AI gates**, after quality checks succeed, only
for AI-related PRs from the same repository by an owner, member, or collaborator.
The changed-file check covers the core ingestion/retrieval/training/adaptation/
presentation modules, their evaluation tests, the two approved case files, and
changes to CI/dependency configuration. The diff uses the PR merge base so new
changes on main do not incorrectly trigger paid gates for a UI-only branch.
UI-only, documentation-only, and legacy-module changes do not trigger paid gates.
Forks cannot use the evaluation credentials. The workflow uses `pull_request`, not
`pull_request_target`, and exposes credentials only to the evaluation step.

**Training/LLM evaluation remains paused:** that AI job has an explicit `false` guard, so none
of its three gates can run, even if `TRAINLY_AI_EVAL_ENABLED` is set. Re-enabling
any gate requires a separately reviewed workflow change. A skipped job means
**not evaluated**, not a passing AI evaluation.
The live retrieval job above has separate protected configuration and activation.
Before enabling it, maintainers must provide:

- Human-approved Recall@5 and essential-coverage@5 thresholds, plus a grounding
  threshold calibrated against human judgments. Values and approval/calibration
  references live together in [ci_evaluations.py](src/trainly/ci_evaluations.py);
  provisional test values are 0.50, 0.75, and 0.95 respectively. Grounding calibration
  remains unset; the CLI fails before database/model work without it.
- A GitHub-runner-accessible, prepopulated evaluation PostgreSQL/pgvector database
  containing the approved source versions and labeled chunk IDs, with the existing
  `text-embedding-3-small` vectors. The workflow does not start a database, ingest
  PDFs, or rebuild embeddings. A developer machine's localhost database is insufficient.
- Secrets `OPENAI_API_KEY`, `POSTGRES_HOST`, `POSTGRES_PORT` (default `5432`),
  `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD`; repository variable
  `TRAINLY_VECTOR_SCHEMA`. Prefer read-only evaluation-database credentials.
- Approval of the paid budget and trusted-PR policy. Model variables
  `TRAINLY_TRAINING_MODEL` and `TRAINLY_JUDGE_MODEL` default to `gpt-5.4-mini`; corresponding
  `*_REASONING_EFFORT` variables default to `low`. Evaluations use Responses API
  (`TRAINLY_USE_RESPONSES_API=true`) for reasoning with tools. Calibration must match the
  selected judge configuration. Only then set `TRAINLY_AI_EVAL_ENABLED=true`.

The single orchestration entry point is:

~~~bash
uv run python -m trainly.ci_evaluations --output output/ai-evaluations
~~~

It requires a fresh output directory and executes these gates in order:

1. **Retrieval:** reuse the five human-reviewed retrieval cases and real retrieval,
   measuring every case at K=5 without changing their labels. (One original baseline
   case uses K=10.) Gate macro Recall@5 and essential evidence coverage; report
   macro Precision@5 and MRR@5. Failed or missing cases cannot disappear into averages.
2. **Training validation:** generate each approved training case once with the existing
   Training Design Agent, saving its audit and ordered execution trace. Reuse
   `evaluate_audit()`; require citation integrity of 1, no missing citations, and a
   complete observed trace with at most six actual retrieval-tool starts per request.
3. **Grounding:** run `judge_training()` against those same audits. Require complete
   decisions for every teaching point and approved objective. The pass rate is fully
   supported points divided by all factual points across cases; partially supported,
   unsupported, and insufficient-evidence decisions earn no credit. Nonfactual points
   are excluded; no factual points is an error. Report objective completeness
   separately, without treating LLM labels as human approval or a completeness gate.

All three gates must pass. Missing configuration, missing artifacts, invalid results,
provider failures, or below-threshold scores exit nonzero. Reports, audits, traces,
judge usage, and the overall summary are uploaded even on failure, retained for seven
days. Artifacts contain source excerpts; restrict repository/artifact access accordingly.
The user selected provisional test cutoffs, but grounding calibration is not yet
complete, so live gate results are still unavailable. The saved Cloud database
preflight also found that the approved source ID and labeled chunk IDs are absent;
the same PDF hash under another source ID is not a valid substitute. The original
indexed evaluation snapshot must be restored, or replacement labels must receive
human review before use. Do not rewrite IDs or lower cutoffs to bypass that check.

---

## Current Limitations

Trainly is a working MVP, not a production learning management system.

- Generated training requires human review before use.
- Saved drafts are stored locally, without multi-machine synchronization.
- Some visual layouts may fall back to text when the source content or validation rules do not support a requested visualization.
- Feedback-driven changes currently support individual-screen wording and visual improvements.
- Automated verification does not guarantee factual or instructional correctness.
- User accounts, publishing, and formal approval workflows are not implemented.

---

## Future Roadmap

- AI-generated training narration.
- Interactive quizzes and knowledge assessments.
- Training export and presentation generation.
- Detection of changes in source documents.
- AI-driven identification and revision of affected training.
- Expanded evaluation using human-reviewed quality benchmarks.

---

## Technical Documentation

- [Codebase Guide](docs/CODEBASE_GUIDE.md) — where to find each component and how the MVP fits together.
- [Documentation Index](docs/README.md) — browse setup, architecture, ingestion, generation, UI, and evaluations.
- [Training Workflow](docs/training-workflow.md)
- [User Interface](docs/learner-ui.md)
- [Knowledge Base Management](docs/knowledge-bases.md)
- [Document Management](docs/knowledge-base-documents.md)
- [Presentation Framework](docs/presentation-framework-audit.md)

---

## Project Motivation

Trainly explores how **agentic AI, retrieval-augmented generation, and human oversight** can work together to transform complex organizational knowledge into useful training experiences.

The project focuses on building a practical end-to-end AI application that demonstrates reasoning, orchestration, evidence validation, and human-in-the-loop decision-making.
