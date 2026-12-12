# Training design feedback pass

`design_training()` runs the existing research agent and grounding verifier. If
points are rejected and retrieved evidence is available, it makes one structured
revision call, then runs the same verifier again. Revision has no retrieval tool.
There is no second revision attempt. A plan with no rejected points skips revision.

Python applies changes only to rejected point slots. Passing text and existing
citations are preserved; proposed structural changes are rejected. After revision,
all points are checked again, so a second review can still reject a previously passing point.
Remaining unsupported points are removed and their reasons become evidence gaps.
Verification receives ordered points grouped by slide, with that slide's retrieved
evidence. Clear, source-supported neighboring points may qualify shorthand. Context
cannot excuse a contradiction, an unjustified universal claim, or a missing source
provision. Necessary qualifiers are recorded as `context_point_ids`; if a qualifier
fails verification, dependent points enter revision or are removed with it.

The finalizer preserves meaningful module titles, slide headings, and learning
objectives. If content changes, it flags their coverage for human review instead of
rewriting them as generic labels or one objective per sentence. Unchanged modules
keep their duration estimates. Wording-only edits retain estimates with a timing
review note; changes in point/slide scope make the affected module's estimate `null`.
Whitespace-only changes do not invalidate estimates. Estimates are never padded to
meet the request, and changed content remains an incomplete draft pending review.

The default audit file is `.cache/trainly/training-design-run.json` (latest run).
To preserve separate runs, choose a distinct local path:

```python
from pathlib import Path
from trainly.training_agent import design_training

plan = design_training(
    training_request, store, model,
    audit_path=Path(".cache/trainly/example-training/audit.json"),
)
```

The audit contains the original plan, retrieved evidence, initial feedback,
revision proposal, applied revision, final review and final plan. It is saved
before revision, so failures preserve the original inputs and feedback. If no
supported points remain, the existing schema cannot represent an empty plan;
the function raises an error and leaves the audit available for review.

Grounding checks are fallible. These outputs remain drafts for human review.

Semantic retrieval defaults to **12 chunks** through the direct retrieval function,
the training evidence tool and the question-answer wrapper. Explicit `top_k` values
are preserved. The defaults live in `config.py`; evaluation cutoffs are independent.

For complete timelines and ordered lists, the existing retrieval tool also accepts
`continue_from`, an exact source citation. It reads the next `top_k` indexed chunks
through stored sequence links, without query embeddings; its omitted limit remains
**5 chunks**. The agent can discover
items that are not similar enough to appear in a semantic top-K result. It must
inspect the introduction and section boundary before claiming complete coverage.
Searches and continuations share the existing six-call limit and selected source
versions. Missing or inconsistent links fail explicitly; they are not reconstructed
from chunk suffixes. Traces distinguish search queries from continuation requests.

For evaluation runs, optionally pass `trace_path` alongside a distinct `audit_path`:

```python
plan = design_training(
    training_request, store, model,
    audit_path=Path(".cache/trainly/example-training/run-001/audit.json"),
    trace_path=Path(".cache/trainly/example-training/run-001/trace.json"),
)
```

Both paths must be unused; choose a new run directory each time. Native LangChain
callbacks capture retrieval requests, actual tool starts, responses with evidence
artifacts, and error types. The trace uses `messages_to_dict()` and includes the
audit's SHA-256 fingerprint. Failed runs retain a partial trace and failure audit;
missing responses are not reconstructed. The trace is optional and does not change
the agent's prompts, tools, retrieval limit, or normal NiceGUI execution.

Citation evaluation measures valid distinct citation records divided by all distinct
citation records per slide, aggregated across slides. Missing-citation slides and
duplicates are reported separately. This rate does not establish factual grounding
of teaching points; completeness still requires the existing human review.

## Independent semantic evaluation

`training_judge.py` evaluates an existing final plan with one structured model
invocation. It accepts the existing configured `ChatOpenAI` instance; it does not
generate plans, retrieve evidence, use verifier decisions as truth, or run from
NiceGUI automatically. Calling `judge_training()` makes a paid model request;
preparing or comparing human labels is offline.

When a small live calibration sample is separately authorized, load one matching
human-approved case and its existing audit, then call:

```python
from trainly.training_judge import judge_training

report = judge_training(
    case, audit, model,
    output_path=Path(".cache/trainly/evaluation/run-001/semantic.json"),
)
```

Choose an unused report path for every invocation. The report records the case ID,
audit fingerprint, exact source versions, evaluation version, model settings,
decisions, explanations, references, and available token usage. The audit fingerprint
also associates it with the existing execution trace. No overall quality score or
citation-integrity score is calculated here.

Grounding returns one decision per slide teaching point: `supported`,
`partially_supported`, `unsupported`, `insufficient_evidence`, or `not_applicable`
for non-factual content. It assesses the whole point against actual run evidence and
approved conditions, explaining material unsupported portions of multi-claim points.
Titles and presentation labels need no classification. There is no sentence splitting
or exact-text matching. Valid alternative passages, paraphrases, and explicitly
fictional examples are allowed. Citation mistakes alone do not establish factual
errors. Missing or ambiguous evidence warrants uncertainty, not outside knowledge.

Completeness labels are `covered`, `partially_covered`, `missing`, and `unassessable`,
one per approved objective. Concepts must be explained rather than merely named.
Slide count, exact wording, optional chunk lists, layout, and duration filler are
not requirements. Missing source context is distinguished from a plan omission.

Use `calibration_template(report)` to prepare blank human labels, save them with
the existing `save_report()` utility, and manually complete a small subset. Remove
unreviewed entries rather than assigning placeholder labels. A completed file
validates as `HumanJudgeReview`; `compare_human_review(case, audit, report, human)`
then returns label comparisons and disagreements for that subset. Save this
comparison separately with `save_report()` as needed. Case IDs, the audit fingerprint,
and source versions must match. The existing deterministic `HumanReview` format and
completeness evaluator are unchanged.

Review the actual teaching points and passages independently, including points
classified as `not_applicable`. Teaching-point IDs use `module:slide:point`, with
zero-based indices. Human grounding labels use the same point IDs; completeness
labels use the approved objective IDs. Calibration compares only the supplied human
sample and lists disagreements, without assigning an accuracy or overall quality score.

Manually resolve disagreements and inspect omissions in one or two sampled audits
before authorizing wider use across the five cases. Agreement does not prove
accuracy. Reports remain `pending_human_review`; structured output never confers
human approval. Model nondeterminism and source parsing gaps remain limitations.

## Presentation and content-adaptation review

The Learning Experience and Content Adaptation review cases are stored in
`tests/fixtures/dimensional_modeling_learning_experience_cases.json` and
`tests/fixtures/dimensional_modeling_content_adaptation_cases.json`. They reuse the
saved TrainingPlan snapshots, exact source versions and actual cited evidence.
Presentation snapshots are included in the adaptation fixture; local cache paths
and hashes identify their original runs. New adaptation review criteria remain
pending human approval. These fixtures do not invoke models or calculate scores.

Presentation planning only maps complete original teaching points to layouts.
The process-selection prompt accounts for the renderer's automatic Step 1–N
labels: existing instructional numbering, or mixed guidance, checks and
qualifications, can make Explanation the appropriate choice. Models and renderer
interfaces are unchanged.

The content-adaptation baseline reused Case 3's pilot and evaluated the remaining
four saved lessons once, without upstream generation or retrieval. It used the
existing proposal, meaning-preservation and source-grounding functions with saved
screen-local evidence and no transport retries. Reports and traces remain local
under `.cache/trainly/evaluation/`.

| Case | Screens | Automatically accepted rewrites | Original retained | Model calls | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Facts vs. dimensions | 6 | 5 | 1 | 18 | 20,146 |
| Grain and measures | 6 | 4 | 2 | 17 | 14,306 |
| Star vs. snowflake (saved pilot) | 6 | 5 | 1 | 17 | 15,593 |
| Six-step process | 6 | 3 | 3 | 16 | 15,103 |
| Project milestones | 5 | 5 | 0 | 15 | 15,008 |
| Total | 29 | 22 | 7 | 83 | 80,156 |

All 77 teaching-point positions, 50 citation occurrences, non-point metadata and
saved layout structures were preserved. Meaning verification passed 25 screens
and rejected four; grounding passed 22, rejected three, and was skipped after the
four meaning rejections. Retaining original wording is not a successful
simplification or a new source-grounding certification.

Automatic acceptance does not establish semantic quality. Pending human review
includes Case 3's more-specific "fewer tables" paraphrase and weakened "can be
repeated" assertion, Case 2's non-additive-price shorthand, and grounding verdicts
that demand information already absent from the input or mark supplied context
as missing. No adaptation prompt or verifier was changed during these evaluations.
