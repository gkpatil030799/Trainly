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

~~~bash
uv run python -m trainly.learner_ui
~~~

Open **http://localhost:8503** in your browser.

For detailed configuration, see [NiceGUI Setup and Limitations](docs/learner-ui.md).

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
