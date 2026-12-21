# Trainly documentation

Use the [root README](../README.md) for the product overview, architecture image, user-facing capabilities and quickstart. This directory contains technical documentation.

## Orientation

- [Codebase guide](CODEBASE_GUIDE.md) — repository layout, module map, main workflow and testing.
- [NiceGUI application](learner-ui.md) — app startup, uploads, training preview, saved drafts and feedback UI.
- [Training workflow](training-workflow.md) — LangGraph stages and runtime dependencies.
- [CI and evaluation architecture](ci-evaluation-architecture.md) — implementation, benchmark history, metrics, thresholds, tradeoffs and interview preparation.

## Ingestion and knowledge bases

- [Knowledge-base catalog](knowledge-bases.md)
- [Knowledge-base documents and source resolution](knowledge-base-documents.md)
- [Uploaded source registration](uploaded-sources.md)

## Content and presentation

- [Screen adaptation and verification](screen-adaptation.md)
- [Presentation framework audit](presentation-framework-audit.md)
- [Training feedback, evaluation and review](training-feedback.md)

## Auxiliary interfaces

- [Standalone lesson viewer](lesson-viewer.md) — separate from the primary NiceGUI app.

## Notes

The repository contains production-oriented application code, validation, tests and evaluation fixtures. Historical step-by-step development logs are intentionally omitted from the main branch. Documentation may discuss experiments and limitations; that does not make those experiments a default product feature.
