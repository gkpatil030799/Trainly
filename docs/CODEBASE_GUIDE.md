# Trainly codebase guide

This guide maps the current **MVP implementation** to the repository. The main application is the NiceGUI interface; auxiliary Streamlit tools and evaluation code are kept separate conceptually. The package is deliberately flat for now: avoid moving Python modules without updating imports and running the full test suite.

## Start here

| Goal | File or command |
| --- | --- |
| Understand the product | [Root README](../README.md) |
| Start the main UI | `uv run python -m trainly.learner_ui` |
| Understand generation order | [Training workflow](training-workflow.md) |
| Understand the NiceGUI screens | [NiceGUI documentation](learner-ui.md) |
| Understand review and revisions | [Feedback design](training-feedback.md) and [NiceGUI feedback UI](learner-ui.md#saved-training-feedback-ui) |
| Run offline tests | `uv run pytest -q -m "not integration"` |
| See all detailed docs | [Documentation index](README.md) |

## Repository layout

```text
Trainly/
├── README.md                  # Public-facing project overview
├── pyproject.toml             # Python dependencies and development tooling
├── uv.lock                    # Locked dependency versions
├── docker-compose.yml         # Local PostgreSQL + pgvector
├── src/trainly/               # Application and supporting Python modules
├── tests/                     # Automated tests and deliberately retained fixtures
│   └── fixtures/
├── docs/                      # Component guides and evaluation notes
│   └── images/                # README architecture image
└── migrations/                # Manual migration for an older relational schema
```

## Main application path

```text
NiceGUI: choose KB and upload PDF
    ↓
Register source → parse with Docling → chunk → embed → PostgreSQL/pgvector
    ↓
Version-scoped retrieval
    ↓
LangGraph:
  Training Design → deterministic Lesson Preparation
  → Content Adaptation / source verification → Learning Experience Planning
    ↓
NiceGUI: preview lesson, layouts, citations and evidence gaps
    ↓
Save draft locally as JSON → reopen without AI calls
    ↓
Optional screen-level feedback:
  classify intent → propose verified wording or visual change
  → compare original/proposed → accept child draft or discard
```

**Important:** Revision is a separate, user-initiated flow over a saved draft. It does not rerun the entire initial LangGraph workflow. The MVP supports selected-screen **wording** and **visual** revisions; whole-training, mixed and substantive content revisions are not executed.

## Python module map

All paths below are relative to `src/trainly/`.

| Responsibility | Modules | Notes |
| --- | --- | --- |
| **NiceGUI application** | `learner_ui.py`, `home_ui.py`, `upload_ui.py` | App entry point, preview/rendering, generation form, saved training and feedback UI |
| **Knowledge bases and uploads** | `knowledge_bases.py`, `knowledge_base_documents.py`, `uploaded_sources.py`, `document_upload.py` | Catalog, document associations, source registration and KB selection |
| **Document ingestion** | `ingestion.py`, `versioning.py`, `parsing.py`, `chunking.py`, `embeddings.py`, `pipeline.py`, `config.py` | PDF processing, version identity, caching and vector indexing |
| **Search and storage** | `retrieval.py`, `database.py`, `schema.sql` | Source/version-aware search and PostgreSQL helpers; legacy relational schema helpers are separate from the active LangChain vector table |
| **Training generation** | `training_design.py`, `training_agent.py`, `training_tools.py`, `training_workflow.py`, `lesson.py` | Request and plan schemas, research/tool use, graph orchestration and lesson conversion |
| **Content safeguards** | `training_validation.py`, `training_revision.py`, `adaptation.py` | Evidence/grounding review, bounded design revision and learner-facing wording checks |
| **Presentation** | `presentation.py` | Structured visual plans, validation and numeric-comparison structures; NiceGUI renders the result |
| **Feedback and drafts** | `training_feedback.py`, `training_drafts.py` | Intent classification, targeted revision proposals, atomic JSON storage and draft lineage |
| **Evaluation tooling** | `retrieval_evaluation.py`, `training_evaluation.py`, `training_judge.py` | Reproducible evaluations and optional semantic review; not a required runtime path for normal NiceGUI generation |
| **Auxiliary interfaces** | `chatbot.py`, `lesson_viewer.py`, `generation.py` | Earlier/standalone Streamlit RAG and lesson-viewing workflows, not the primary NiceGUI entry point |

Do not infer that an evaluation module or auxiliary interface is unused solely because it is not imported by the NiceGUI entry point. They have independent entry points and tests.

## Tests and fixtures

- `tests/test_*.py` files cover the corresponding modules, workflow integration at mocked boundaries, validation, draft persistence, and client state.
- `tests/fixtures/` includes small technical fixtures and retained learning/evaluation cases. These support reproducibility and regressions; do not remove them without checking tests.
- Integration tests are opt-in and may need existing local database tables, PDF caches, and provider access. Offline tests do not establish live LLM quality.

```bash
uv sync --locked
uv run pytest -q -m "not integration"
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

## Generated and local-only data

`.cache/` is ignored by Git. It holds registered documents, parsed batches, embedding caches, knowledge-base metadata, audits and saved draft JSON (under `.cache/trainly/training_drafts/`). A locally saved draft depends on this directory; **do not delete it when clearing caches**. Local `output/`, Python environments and secret-bearing `.env` files should also remain untracked.

## Scope and safe refactoring

1. Make new changes inside an existing module whenever a responsibility already has an owner.
2. Avoid moving `src/trainly/` modules or deleting tests during cosmetic cleanup; imports, CLIs, fixtures, and documentation may depend on them.
3. For any future package split, move **one group at a time**, update imports, run the full offline suite, Ruff and mypy, and verify the NiceGUI entry point.
4. Keep the main README concise. Detailed implementation and evaluation discussion belongs in `docs/`.
5. Generated training remains a draft until reviewed. Saving or accepting revisions does **not** implement publication or formal training approval.
