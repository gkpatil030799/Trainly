# NiceGUI dashboard and learner interface

The dashboard links to a read-only interface for the existing `Lesson` schema.
It has no AI, retrieval, database, narration, quiz or PowerPoint calls.
The Streamlit viewer is unchanged.

## Launch

```bash
uv sync --locked
```

Place your existing Lesson JSON at `output/lesson.json` (generated outputs stay out
of Git), then run:

```bash
uv run python -m trainly.learner_ui
```

Open `http://localhost:8503` on the computer running that command. A custom file can
be selected with `TRAINLY_LESSON_PATH`; `TRAINLY_LEARNER_PORT` overrides the default port.
The homepage is `/`; Training Modules at `/training-modules` links to the configured
lesson at `/learn`.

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
The current project has no knowledge-base catalog, upload endpoint, job tracking,
approval service, account service, global search or notifications. Counts and run
status therefore display **unavailable**, rather than sample numbers or simulated
progress. Knowledge-base selection, upload, generation, search and notifications
are disabled. Navigation opens dedicated pages explaining these limitations.

Training Modules shows the actual file selected by `TRAINLY_LESSON_PATH`, including
its DRAFT status, and distinguishes missing files from invalid files. This is a
configured lesson preview, not a persistent training catalog. Existing Python
ingestion and training workflows are unchanged; no new backend endpoints were added.
Ingestion readiness, pipeline stage transitions and live job error/success states
cannot be tested through this UI until those services exist.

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
uv run pytest tests/test_home_ui.py tests/test_learner_ui.py -q
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

Tests use NiceGUI's native user simulation and technical fixtures, plus local
read-only browser validation against the existing FDA lesson. No API key or database
is needed for this interface.
