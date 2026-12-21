# Trainly CI and evaluation architecture: implementation and interview guide

This guide explains the architecture, development process, evaluation mathematics,
tradeoffs, and operational limits of Trainly's CI. Read the short explanation first,
then work through the examples and interview questions.

For interview preparation, start with sections 1 and 15, work through the metric
examples in sections 6–8, then trace the workflow and failure cases in sections
2, 9 and 12. Sections 4 and 7 explain the project history and threshold decisions.

**Scope of this snapshot:** the `pause-live-retrieval-ci` working tree, based on
commit `7fe5386`, including the local, uncommitted live-gate pause change. It does
not assert that those local changes are deployed to GitHub, that a repository
variable has been configured, or that branch protection is enabled. GitHub settings
must be checked separately. No CI or evaluation behavior was changed to write this
guide.

## 1. Explain the system in 30 seconds

> Trainly turns source documents into training, so ordinary software tests cannot
> tell us whether it retrieves the evidence needed to teach accurately. We built
> layered CI: linting, formatting, type checking and mocked offline tests; a free,
> deterministic 73-question retrieval replay; and an optional live retrieval gate
> against the existing PostgreSQL index. Replay uses the current production hybrid
> fusion, not saved final answers. Live retrieval adds fresh query embeddings and
> real database search. Both use the same scoring functions. A final `ci-status`
> check enforces every currently required layer. Live retrieval is explicitly
> paused until deployment prerequisites are ready. Training-generation and LLM
> grounding evaluation exist separately and remain disabled and uncalibrated.

The central idea is to separate four questions:

| Question | Evidence we use | What that evidence cannot establish |
|---|---|---|
| Does the software work as specified? | Ruff, mypy, pytest with mocked external boundaries | Real retrieval quality or model judgment accuracy |
| Does fusion/scoring still work on known candidates? | Offline replay of 73 cases through production fusion | Fresh candidate quality, database connectivity or embeddings |
| Does current retrieval find the required evidence? | Optional live search over the indexed benchmark corpora | Correct generated training or newly changed PDF extraction |
| Is generated teaching supported and complete? | Separate training audits and semantic judge, currently paused | Trustworthy automated approval without human calibration |

Retrieval quality, factual grounding, and educational completeness are different
properties. A passing retrieval score is never called training accuracy.

## 2. The implemented GitHub Actions architecture

```mermaid
flowchart TD
    Event[Pull request or push to main] --> Checks[checks: Ubuntu 24.04 and Python 3.12]
    Checks --> Detect[Validate switch and classify changed paths]
    Detect --> Install[uv sync --locked]
    Install --> Quality[Ruff lint and format, mypy]
    Quality --> Replay[Mandatory offline 73-case retrieval replay]
    Replay --> Tests[Mandatory offline pytest]
    Tests --> Eligible{Enabled, retrieval PR, same repository, trusted author?}
    Eligible -->|Yes| Environment[Protected retrieval-evaluation environment]
    Environment --> Preflight[Configuration, catalog and read-only database preflight]
    Preflight --> Live[73 fresh production retrieval queries]
    Live --> Score[Shared metrics and thresholds]
    Eligible -->|No| Skip[Live job skipped]
    Tests --> Status[ci-status: always evaluate required results]
    Score --> Status
    Skip --> Status
    Disabled[ai-evaluations: disabled and outside ci-status dependencies]
```

The diagram is conceptual: GitHub runs the standard steps inside one `checks` job,
then considers `live-retrieval`. `ci-status` depends on both job results and uses
`if: always()` so a skipped or failed dependency does not suppress the final check.
The disabled `ai-evaluations` job is not currently a dependency of `ci-status`.

### Standard checks

The workflow triggers on pull requests and pushes to `main`. Its default permission
is `contents: read`. It uses GitHub-hosted `ubuntu-24.04`, Python 3.12, official
checkout and uv setup actions, and locked dependencies.

The steps perform changed-file detection, dependency installation, Ruff lint,
Ruff formatting verification, mypy, offline retrieval replay, and offline pytest.
The standalone legacy modules `chatbot.py`, `generation.py`, `lesson_viewer.py`, and
their dedicated tests are excluded from the scoped CI checks without deletion.
This scopes the guarantee: these legacy entry points are not validated by that CI.

`uv sync --locked` refuses a dependency resolution that would require changing the
lockfile. It improves reproducibility; it does not prove supply-chain security or
that all network operations are absent. Installation still needs package access.
The quality/evaluation steps require no database credentials, model calls, or
downloaded local document caches. Integration-marked tests are excluded.

Ruff checks style, imports and selected correctness rules; formatting prevents
style drift; mypy checks configured type boundaries; pytest checks behavior.
These tools complement each other. The repository's mypy coverage is incremental,
so a pass is not a claim that every Python path is strictly typed.

### The repository switch and final status

The Actions repository variable is `TRAINLY_LIVE_RETRIEVAL_ENABLED`.

| Raw variable | Live job | What `ci-status` requires |
|---|---|---|
| Unset or empty | Skipped before environment approval or secrets | Successful standard/offline checks and an expected live skip |
| Exactly `false` | Same as unset | Same as unset |
| Exactly `true`, unrelated PR or push to main | Skipped | Successful standard/offline checks and an expected live skip |
| Exactly `true`, eligible retrieval PR | Runs after standard checks | Standard/offline success and live success |
| Exactly `true`, retrieval PR skipped for trust restrictions | Skipped without secrets | Failure: a required live evaluation did not run |
| Any other value, such as `TRUE`, `yes`, `1` or padded whitespace | Does not start | Configuration failure |

The detection step reads the repository variable once and emits a normalized
`true` or `false`. Job selection, execution and final status use that same output.
An environment-only variable cannot enable a job that was already skipped.

Unset raw configuration is an intentional pause. A missing *normalized step
output* is an error, because it could mean detection never ran or failed. The final
checker must not reinterpret a missing output as permission to bypass live checks.

With live enabled, missing credentials, a cancelled job, execution failure,
threshold failure, or an unexpected skip blocks `ci-status`. With live disabled,
the summary explicitly says disabled; it never presents a skip as a successful
evaluation. A failed offline gate makes `checks` fail under either flag value.

Making `ci-status` a required merge check is a separate GitHub branch-protection
or ruleset setting. A YAML job cannot enforce that remote setting by itself.

## 3. Why the retrieval architecture matters to evaluation

Production retrieval is hybrid through the existing `retrieve_chunks()` interface:

```mermaid
flowchart LR
    Query[User query and exact allowed source versions] --> Embedding[One query embedding]
    Embedding --> Semantic[PGVectorStore: 30 semantic candidates]
    Query --> Keyword[BM25Retriever: 30 keyword candidates]
    Corpus[Filtered PostgreSQL chunk corpus] --> Cache[Bounded process-local BM25 cache]
    Cache --> Keyword
    Semantic --> Fusion[EnsembleRetriever weighted RRF]
    Keyword --> Fusion
    Fusion --> Result[12 unique chunk IDs with original metadata]
```

Current defaults are 30 candidates per branch, weights `(0.8, 0.2)`, RRF constant
60, final Top-12, `text-embedding-3-small`, and 1,536-dimensional vectors. The
keyword preprocessing remains LangChain's default `str.split`, as used in the
experiment. Explicit `top_k` overrides remain supported in production; the
benchmark intentionally fixes its cutoff at 12. Continuation retrieval retains
its separate default of 5 and existing agent-call limits.

For a document appearing in either ranking, weighted reciprocal-rank fusion adds:

```text
RRF(document) = 0.8 / (60 + semantic_rank)
              + 0.2 / (60 + BM25_rank)
```

A missing branch contributes zero. Ranks start at 1. Fusion deduplicates using
`chunk_id`. These weights combine rank contributions, not probabilities or a
guarantee that 80% of the final chunks come from semantic search. RRF avoids
requiring cosine similarity and BM25 scores to share a numeric scale. A larger
constant smooths differences between nearby ranks; 60 was preserved from the
experiment, not proved globally optimal. Original semantic similarity is retained
for the response contract; it is not the fused ranking score.

The BM25 index is built lazily from the same filtered corpus. The bounded cache
isolates database/index/filter scopes and checks a PostgreSQL row signature to
detect additions, removals and replacements. Cache hits avoid reloading all text
and rebuilding BM25, but still perform freshness work in PostgreSQL. Retrieval
checks for corpus changes during a search and rejects an unstable result.

Offline replay does **not** exercise these cache or database paths. Those paths
have mocked tests and require real-service validation separately. Reusing the
actual `_fuse()` function narrows the offline guarantee to the behavior it truly
executes, without copying the production ranking algorithm into the evaluator.

## 4. How we developed the CI and evaluation system

This is the sequence established by the requests, repository history and saved
experiments. The reasoning explains the implemented choices; it does not invent
additional experiments or approvals.

| Stage | Work completed | Why this stage came first / lesson learned |
|---|---|---|
| Establish software CI | Locked installation, Ruff, mypy and offline pytest | Obtain a repeatable, inexpensive signal before adding external-service dependencies |
| Prepare three AI gates | Reuse retrieval evaluation, training audit validation and grounding judge | Separate retrieval, structural integrity and factual support instead of inventing one combined score |
| Encounter prerequisites | Connection problems, unavailable original evaluation chunks and missing human judge calibration | A working local database and API key do not establish a valid, runner-accessible evaluation corpus |
| Pause paid CI | Keep non-paid checks operational; leave AI gates explicitly disabled | Preserve useful feedback without converting missing evaluations into passing results |
| Build source-backed retrieval experiments | Index Penguin, Apple and FIST; export chunk inventories and raw rankings | Establish document identities, inspect extraction quality, and keep retrieval separate from labeling/evaluation |
| Investigate cutoff and search strategy | Semantic retrieval experiments, Top-15 export for Penguin, then hybrid candidate experiments | Observe evidence coverage before changing production defaults; retain original ranks and outputs |
| Compare hybrid configurations | Penguin/Apple semantic + BM25 fusion; FIST semantic, 50/50 and 80/20 variants | Reuse candidates across variants to isolate fusion differences and avoid duplicate embeddings |
| Integrate 80/20 hybrid | Production hybrid default and bounded BM25 caching | Reuse validated experiment settings while preserving filters, citations, explicit limits and public response contracts |
| Correct benchmark v2 | Update Penguin R04/R09/R19 wording and R12 evidence mapping | Dataset mistakes and ambiguous questions can distort measured quality; preserve v1 rather than silently replacing history |
| Add offline gate | Minimal candidate fixtures, production fusion, shared metrics and explicit blocking thresholds | Make ranking/scoring regression protection deterministic and free of services |
| Add optional live gate | Fresh production retrieval after identity/security preflight | Cover the retrieval behavior replay cannot observe, with bounded provider cost |
| Add temporary pause semantics | False/unset skips the whole live job; invalid values fail; offline stays mandatory | Defer external deployment prerequisites explicitly while preserving the path to restore live behavior |

### What the experiment history actually supports

The saved Penguin/Apple hybrid experiment completed 43 queries with 43 query
embeddings. The FIST comparison completed 30 queries with 30 embeddings, reusing
semantic and BM25 candidate sets across its three configurations. The selected
production configuration is 80/20. This is evidence for a practical MVP choice,
not a statistically established optimum for every knowledge base.

The v2 recalculation made only three new retrieval calls: Penguin R04, R09 and
R19. The other 70 rankings were reused after query/dataset/source-version checks.
R12 reused its ranking but changed its evidence requirement mapping. The saved
run reported 139 embedding input tokens and an estimated $0.00000278; that is a
historical estimate for those three calls, not a price guarantee or a cost for
this documentation task.

| Overall metric | v1 | v2 | Difference |
|---|---:|---:|---:|
| Recall@12 | 84.77% | 85.73% | +0.96 percentage points |
| Precision@12 | 19.18% | 19.63% | +0.46 percentage points |
| Essential coverage@12 | 84.47% | 86.53% | +2.05 percentage points |
| Complete evidence | 56/73, 76.71% | 59/73, 80.82% | +3 cases |
| MRR@12 | 71.97% | 71.97% | Unchanged |

R04 improved recall but remained incomplete. R09 and R19 became complete after
query changes; R12 became complete after the evidence correction. These changes
combine query and label revisions, so they cannot be described as a retrieval
algorithm improvement on an unchanged test set. No production algorithm change
was needed for that v2 recalculation.

## 5. Benchmark data and identity controls

The v2 benchmark contains 73 questions across three existing knowledge bases:

| Dataset | Questions | Source documents/versions | Indexed chunks |
|---|---:|---:|---:|
| Penguin & Co. travel and expense policy | 20 | 10 | 98 |
| Apple financial filings | 23 | 5 | 1,116 |
| FIST hydroelectric maintenance | 30 | 17 | 3,305 |
| Total | 73 | 32 | 4,519 |

These domains exercise different vocabulary and document structures. They are
not a random or comprehensive sample of all future Trainly customers. The fixture
explicitly remains `pending_human_review`; implementing a gate does not fabricate
human approval of its evidence labels.

Three small fixtures serve different responsibilities:

| Fixture | Contains | Intentionally excluded |
|---|---|---|
| `retrieval_benchmark_v2.json` | Exact queries, relevant IDs, evidence requirements with alternatives, KB/source versions, counts and model identity | Generated answers and model judgments |
| `retrieval_replay_v2.json` | Ordered semantic/BM25 candidate IDs, dataset/case IDs, query hashes, benchmark hash | Saved final rankings, full document text, embeddings, local paths and execution logs |
| `retrieval_baseline_v2.json` | Frozen metric values, benchmark version and hash | Candidate rankings and source text |

Validation checks all three datasets, the exact expected case IDs/counts, source
identity structure, current model/cutoff compatibility, query hashes and benchmark
hashes. Both candidate lists must match the production candidate count. Unknown
fields, missing cases, duplicates, malformed metrics and invalid evidence sets
are rejected. A ranking must contain exactly 12 unique IDs in its dataset scope.

Hash checks catch accidental substitution or mixing of artifacts. They are not
an approval mechanism: someone able to edit all fixtures can also update hashes.
Code review and repository protections remain necessary. Offline ID validation
cannot independently prove the text or source-version provenance of a frozen
candidate; live database preflight provides additional checks against real data.

Never silently regenerate labels or refresh the baseline to make a failing PR
green. An intentional corpus, query, model, or candidate-depth migration requires
a separately reviewed evaluation update and a documented comparability limit.

## 6. Metrics, with worked examples

For a question, let `S` be the unique retrieved chunk IDs in the first 12 positions,
and `R` the benchmark's `candidate_relevant_chunk_ids`. Each question receives its
own metric values before averaging. These values depend on the supplied labels;
unlabeled but genuinely useful evidence may receive no credit.

### Recall@12: how much relevant evidence did we find?

```text
Recall@12 = number of retrieved relevant chunk IDs / number of labeled relevant IDs
```

If four chunks are labeled relevant and three appear in Top-12, recall is 75%.
Recall emphasizes missed evidence, which matters when a training agent needs
conditions, exceptions or multiple document passages. It does not measure whether
the LLM understood or used the retrieved information correctly.

Recall can favor returning more chunks, so the cutoff must remain fixed when
comparing systems. Top-5 and Top-12 scores are not interchangeable. If a case has
more than 12 relevant IDs, even ideal Top-12 retrieval cannot retrieve them all;
label counts and cutoff must be considered when interpreting the score.

### Precision@12: how much retrieved material is labeled relevant?

```text
Precision@12 = number of retrieved relevant chunk IDs / 12
```

The same three hits give 25% precision. The existing primitive uses 12 as the
denominator even for short lists; this gate rejects short lists before scoring.
Precision reflects context noise and potential downstream cost, but with sparse
chunk labels it is not a definitive judgment that all other chunks are useless.
It is monitored rather than assigned a blocking threshold in the current policy.
That does not mean low precision is harmless.

### Essential evidence coverage@12: can we satisfy the required facts?

The v2 gate uses evidence *requirements*, each with one or more valid alternative
sets. A requirement passes only when every chunk in at least one complete set is
retrieved. Partial sets receive no credit.

For example, a question may need both an approval rule and a deadline:

```json
[
  {"any_of_complete_sets": [["approval-complete"], ["approval-rule", "approval-exception"]]},
  {"any_of_complete_sets": [["deadline"]]}
]
```

Retrieving `approval-complete` and `deadline` gives 100% coverage. Retrieving
`approval-rule` and `deadline` without `approval-exception` gives 50%, not 100%.
Fragments from incompatible alternatives cannot be combined to claim a complete
set. Another domain might require a table row plus its unit/header chunk; the
same logic applies without a financial-specific scoring rule.

```text
Question essential coverage = satisfied requirements / total requirements
```

The retained `essential_chunk_ids` are validated as relevant, but v2's blocking
coverage score comes from requirement alternatives, not a flat count of those
legacy IDs. The older Top-5 evaluator uses essential-ID recall. This distinction
prevents giving two similarly named metrics an incorrectly shared definition.

### Complete evidence rate: how often do we have everything required?

Each question gets 1 only if every requirement is satisfied; otherwise it gets 0.
The aggregate is the fraction of questions with complete evidence. This catches
cases where average coverage looks healthy but a missing exception prevents a
fully supported response. It means evidence completeness, not answer correctness.

**Incomplete evidence is different from incomplete evaluation.** A fully evaluated
question missing evidence receives a low score and appears in the incomplete list;
the policy may still pass overall. A missing question, failed retrieval, malformed
ranking or invalid fixture fails evaluation and cannot simply be dropped from the
denominator.

### MRR@12: how early does the first relevant chunk appear?

For each question, reciprocal rank is `1 / first relevant rank` within Top-12,
or zero if no relevant chunk appears. MRR is the mean across questions. First
relevant positions 1, 4 and absent give reciprocal ranks 1, 0.25 and 0.

MRR captures early ranking quality but can be perfect when the first result is
relevant and every other required passage is missing. It is monitored alongside
coverage and completeness, not used as a substitute for them.

### Aggregation: every question has equal weight

For every metric, overall is the mean of the 73 question scores. It is not an
unweighted mean of the three dataset averages. FIST contributes 30/73 of the
overall result, Apple 23/73 and Penguin 20/73. Within a question, each evidence
requirement has equal weight for essential coverage; within overall coverage,
each question has equal weight regardless of how many requirements it contains.

This avoids weighting a question by its number of labeled chunks, but does not
make the datasets equally influential. The dataset tables and warnings expose
that tradeoff. Switching to domain-balanced aggregation would be a policy change.

## 7. Why these thresholds, and how to defend them honestly

The current Top-12 blocking thresholds were explicitly supplied by the user:

| Blocking metric | Minimum | Frozen v2 result | Headroom |
|---|---:|---:|---:|
| Recall@12 | 80% | 85.73% | 5.73 percentage points |
| Essential coverage@12 | 80% | 86.53% | 6.53 percentage points |
| Complete evidence rate | 75% | 80.82% | 5.82 percentage points |

All three must pass; a stronger recall score cannot compensate for failed
completeness. Comparisons use the underlying numeric values, not rounded display
percentages, and equality passes. Thresholds live in
`config.OFFLINE_RETRIEVAL_THRESHOLDS`; live retrieval reuses the same policy.

The defensible rationale is an MVP regression floor:

- Recall protects breadth of evidence retrieval.
- Essential coverage protects the specific facts/conditions needed by a question.
- Complete evidence protects end-to-end evidence sufficiency across all requirements.
- Precision and MRR remain visible for diagnosing context noise and ranking changes.

These numbers are **policy choices informed by the measured baseline**, not
industry standards, confidence bounds, human-calibrated safety limits, or proof
that the remaining evidence gaps are acceptable in production. We did not run a
business-outcome study establishing that 80% is the optimal cutoff.

At 73 cases, one complete/incomplete case changes complete evidence rate by about
1.37 percentage points. The 75% threshold requires at least 55 complete cases
(55/73 = 75.34%). The 59-case baseline can lose four complete cases and still pass
that particular threshold. The other two thresholds must also pass. This makes
the permitted regression concrete instead of describing the gate as zero-regression.

Dataset-level declines from the frozen baseline produce warnings, not failures.
The policy therefore permits some regressions above the overall floors. It does
not require every domain to reach 80% recall. Apple already has 70.29% recall and
60.87% completeness while the combined result passes. That is a known limitation
of the chosen aggregate policy, not a bug hidden by the implementation.

### Keep the historical threshold discussion separate

The earlier three-gate effort discussed 40% Top-5 recall, a temporary 80% trial,
then a user-selected 50% provisional cutoff while infrastructure issues were
investigated. Its current `ci_evaluations.py` values are Top-5 recall 0.50,
essential-ID coverage 0.75 and grounding pass rate 0.95. Those values belong to
the older, paused evaluation runner; they do not lower the Top-12 regression gate.

That runner has a provisional approval note but `GROUNDING_CALIBRATION = None`,
so its approval guard rejects live execution. The 95% grounding cutoff is not an
established, calibrated release guarantee. A temporary debugging threshold should
never be presented as evidence of production quality.

For future calibration, retain a reviewed holdout set, include difficult and
negative cases, review misses with subject-matter experts, assess judge agreement
and dangerous false approvals, estimate score variability, and choose policy
based on business risk. These are next steps, not completed work.

## 8. Current v2 results and remaining gaps

| Dataset | Recall@12 | Precision@12 | Essential coverage@12 | Complete evidence | MRR@12 |
|---|---:|---:|---:|---:|---:|
| Penguin | 85.43% | 26.67% | 89.17% | 16/20, 80.00% | 83.71% |
| Apple | 70.29% | 18.12% | 71.01% | 14/23, 60.87% | 48.45% |
| FIST | 97.78% | 16.11% | 96.67% | 29/30, 96.67% | 82.18% |
| Overall | 85.73% | 19.63% | 86.53% | 59/73, 80.82% | 71.97% |

The frozen incomplete cases are Penguin R03, R04, R10, R18; Apple R06, R07, R11,
R15, R16, R17, R19, R21, R22; and FIST R03. That is 14 evidence-incomplete cases,
not 14 execution failures. The offline gate evaluates all 73 successfully.

Explain low precision carefully: the result is about 2.36 labeled-relevant chunks
per 12-result query on average. Limited labels may undercount useful context,
but the score also motivates investigating retrieval noise and downstream context
cost. High recall does not make that question disappear.

FIST's strong scores and Apple's weaker ones establish variation, not a proven
cause. Table extraction, units, vocabulary and evidence spread are hypotheses to
investigate using actual chunks. This CI implementation does not diagnose each
Apple miss or fix table-context problems.

## 9. The live gate: what happens before and during paid work

### Selection and security

`retrieval_ci.py` classifies changed paths using explicit rules. Relevant paths
include retrieval/fusion, source and indexing code, shared source-version schemas,
retrieval tools, query tracing, configuration, dependencies, fixtures, relevant
tests and workflow files. A UI-only or documentation-only PR does not trigger live
retrieval. Changes inside a mixed shared file can conservatively trigger it.
Git diff includes deletions and both sides of renames. Missing detection outputs
are not interpreted as unrelated changes.

Live work also requires a same-repository PR and author association OWNER, MEMBER
or COLLABORATOR. The protected `retrieval-evaluation` environment controls secret
release. Secrets are present only on the actual evaluation step, after dependency
installation. Checkout does not persist credentials, and the workflow does not
use `pull_request_target` to execute untrusted PR code.

These checks reduce risk, but trusted status does not make arbitrary code safe.
The protected review must cover the actual workflow/dependency/retrieval changes.
If the GitHub plan/repository cannot enforce the needed environment protections,
leave live execution disabled. Do not move equivalent secrets into broader scopes
to bypass the boundary. Privilege review and platform configuration remain
operator responsibilities.

### Preflight before the first query embedding

1. Validate activation, required configuration and any optional price value.
2. Validate the benchmark and baseline identities.
3. Load an operator-provisioned catalog snapshot using existing KB membership and
   source-version helpers. Require exact matching source versions for each KB.
4. Connect to the existing evaluation database with a restricted read-only role.
   Check read-only defaults, role flags, SELECT access, absence of table write
   privileges and absence of schema CREATE privilege.
5. Check all filtered corpora: exact source versions, embedding model, vector
   dimension, nonempty text, unique IDs, expected chunk counts and all labeled IDs.
6. Confirm the production query embedding model and dimensions match the corpus.

The snapshot is necessary because Trainly's registration/membership manifests are
local JSON, while indexed chunks live in PostgreSQL. Database rows alone are not
the KB catalog. Preflight checks their consistency; it does not invent versions
or reindex documents. It is not a complete audit of all database privileges or a
cryptographic proof that every vector corresponds to unchanged source text.

A database bound to this Cloud machine's localhost cannot be reached as localhost
from a separate GitHub-hosted runner. Deployment needs reachable networking, TLS,
the existing evaluation corpora, catalog metadata and appropriate credentials.
Restarting local PostgreSQL fixes only a local service issue, not runner access.

### Execution and bounded cost

After preflight, the gate calls production `retrieve_chunks()` once per unchanged
question across its complete selected KB/source versions. It does not pass
expected evidence to retrieval, rewrite queries, generate answers, reindex, or
invoke an LLM judge. Expected evidence is used afterward for scoring and during
preflight to confirm that the benchmark is executable against the indexed corpus.

The budget requires exactly one fresh query embedding per question and at most
73 requests overall. SDK retries are disabled and requests have a 30-second
timeout; the job timeout is 15 minutes. An error aborts evaluation rather than
silently skipping a case or automatically repeating a paid request. Query
embeddings are not document embeddings: all document vectors already exist.

It records returned input-token usage and estimates cost only when usage and an
operator-supplied price are available. Missing usage/price is unavailable, not
zero. The estimate is not an invoice. Langfuse and LangSmith export are disabled
for these gate commands, avoiding unintended telemetry calls.

Fresh rankings must have 12 unique chunks, finite similarity values, nonempty text
and exact source/model metadata in the validated corpus. The same shared scorer,
baseline comparison and thresholds then apply. Even cleanup failures prevent a
successful report. Safe error messages identify the stage/case without dumping
provider/SQL exceptions that could expose credentials or document text.

### Outputs and deployment activation

Both gate commands print concise metrics and append to `GITHUB_STEP_SUMMARY`.
They support optional JSON output for local inspection. The current workflow does
not upload offline/live JSON result artifacts; it relies on summaries. The
separate, disabled AI job has its own artifact-upload step. Do not claim all live
rankings are retained as downloadable CI artifacts by the current YAML.

At deployment, follow [live retrieval setup](live-retrieval-ci.md): prepare the
protected environment, exact corpus/catalog, read-only account, credentials and
network access, then set the **repository Actions variable**
`TRAINLY_LIVE_RETRIEVAL_ENABLED` to exactly `true`. Set it to `false` or remove it
to pause. No source-code edit is required to restore the live retrieval job.
Making the final status required for merging still needs a reviewed remote
ruleset/branch-protection change.

## 10. The separate three AI gates: implemented, but paused

These are orchestrated by `ci_evaluations.py`; they are not aliases for the new
73-question offline/live pair.

| Gate | Existing functionality reused | Decision and output |
|---|---|---|
| Retrieval quality | `retrieval_evaluation.py`: load cases, verify indexed labels, build report | Its fixed Top-5 recall and essential-ID thresholds; precision/MRR reported |
| Training validation | `design_training()`, audit and execution trace, `evaluate_audit()` | Citation records valid, no missing citation slides, observed trace within six retrieval calls and no unfinished calls |
| Factual grounding | `judge_training()` on those same generated audits | Supported factual-point fraction compared with provisional 95%; objective completeness reported separately |

The Training Design run is not repeated merely to obtain judge input. Audits,
trace files, validation reports, judge reports and a summary use fresh output
locations so old successful files cannot hide a failed run.

Citation integrity validates references and source restrictions; it cannot prove
the words are factually entailed by those sources. Grounding needs semantic
assessment of each claim against evidence. Conversely, an LLM judge cannot
replace exact checks for invalid identifiers, malformed results, execution limits
or missing cases. We use deterministic checks for exact contracts and models
for semantic judgment, with human calibration before trusting the latter.

The judge's supported-point rate excludes `not_applicable` points from the factual
denominator. Unassessable factual decisions do not receive supported credit;
zero factual points cannot produce a passing score. Across cases, the runner
divides total supported factual points by total factual points. This is a
point-weighted grounding rate, unlike the retrieval gate's equal-question
averages. Objective completeness remains a separate report, not a disguised
contribution to grounding.

The workflow currently has a literal `false &&` guard for `ai-evaluations` and
the runner lacks grounding calibration. Flipping `TRAINLY_AI_EVAL_ENABLED` alone
does not enable it. Its current default training/judge model is `gpt-5.4-mini`
with low reasoning, configurable separately from embedding settings. No model
choice makes the missing calibration disappear.

Before making these three gates merge-blocking, review approved cases, corpus
availability, judge calibration, thresholds, model/budget/security policy and the
`ci-status` dependencies. That is future activation work, not completed by the
live retrieval pause switch.

## 11. Code walkthrough and local reproduction

Read these files in order; each owns a different part of the decision:

| File / function | Responsibility |
|---|---|
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | Job order, runner setup, trusted execution, secret release and final aggregation |
| [`retrieval_ci.py`](../src/trainly/retrieval_ci.py): `retrieval_paths()`, `live_enabled()`, `status_errors()` | Changed-file scope, strict activation parsing and required-result policy |
| [`config.py`](../src/trainly/config.py) | Shared retrieval settings and the three Top-12 thresholds |
| [`retrieval_regression.py`](../src/trainly/retrieval_regression.py): `load_fixtures()`, `replay_candidates()` | Fixture identity checks and replay through production fusion |
| Same module: `score_case()`, `aggregate_cases()`, `evaluate_cases()` | Requirement matching, equal-question aggregation and evaluation completeness |
| Same module: `threshold_failures()`, `baseline_warnings()`, `markdown_summary()` | Blocking floors, nonblocking domain warnings and report presentation |
| [`hybrid_retrieval.py`](../src/trainly/hybrid_retrieval.py): `_fuse()` | The actual LangChain EnsembleRetriever production fusion implementation |
| [`retrieval_live.py`](../src/trainly/retrieval_live.py): `configuration()`, `validate_catalog()`, `preflight_index()` | Activation/configuration and exact corpus readiness before paid work |
| Same module: `EmbeddingBudget`, `fresh_ranking()`, `run_live()` | Provider request budget, production retrieval validation and run cleanup/reporting |
| [`retrieval_evaluation.py`](../src/trainly/retrieval_evaluation.py) | Reused recall, precision and reciprocal-rank primitives; older retrieval evaluator |
| [`training_evaluation.py`](../src/trainly/training_evaluation.py), [`training_judge.py`](../src/trainly/training_judge.py) | Structural audit checks and separate semantic judging |
| [`ci_evaluations.py`](../src/trainly/ci_evaluations.py) | The older, paused three-gate orchestration and calibration guard |

The offline command is safe to run without evaluation credentials, from the
repository root after installing dependencies:

```bash
uv sync --locked
uv run python -m trainly.retrieval_regression \
  --output output/retrieval-offline/report.json \
  --summary output/retrieval-offline/summary.md
```

The JSON writer creates its parent directory before the summary is appended. The
exit code is nonzero if the gate fails. The saved report contains per-case IDs,
rankings and metrics without full source text.

The standard scoped checks, matching CI, are:

```bash
uv run ruff check src tests --extend-exclude chatbot.py,generation.py,lesson_viewer.py,test_chatbot.py,test_generation.py,test_lesson_viewer.py
uv run ruff format --check src tests --extend-exclude chatbot.py,generation.py,lesson_viewer.py,test_chatbot.py,test_generation.py,test_lesson_viewer.py
uv run mypy --exclude '(^|/)(chatbot|generation|lesson_viewer)\.py$'
uv run pytest -q -m 'not integration' --ignore=tests/test_chatbot.py --ignore=tests/test_generation.py --ignore=tests/test_lesson_viewer.py
```

For focused gate tests:

```bash
uv run pytest -q tests/test_retrieval_ci.py tests/test_retrieval_regression.py tests/test_retrieval_live.py
```

During local implementation review we also ran `uv lock --check`, `git diff
--check` and `actionlint .github/workflows/ci.yml`. Actionlint checks workflow
syntax/expressions; it is a local validation tool, not currently an extra CI
workflow step. The live evaluator's CLI supports `--output`, but do not run it
without the prerequisite configuration and authorization for embedding charges.

## 12. How we tested the gates themselves

A gate is software too. A scoring bug or permissive status checker can produce
false confidence, so we tested failures as carefully as the baseline pass.

| Area | Offline verification |
|---|---|
| Real production fusion reuse | Spy on `_fuse()` and check 73 invocations; changing production weights changes replay results |
| No services in replay | Tests forbid socket connections, PGEngine creation and query embeddings |
| Alternative evidence | All chunks from one valid set required; partial sets do not pass |
| Thresholds | Exactly on the minimum passes; just below fails; invalid/missing fractions fail |
| Monitoring | Precision/MRR do not introduce extra blocking thresholds; domain declines warn |
| Fixture integrity | Wrong hashes/queries, missing/duplicate cases, invalid IDs, malformed JSON and incomplete rankings fail |
| Aggregation | Every question has equal weight; failed cases cannot be removed from the denominator |
| Live preflight | Mock catalog/index mismatches, role privileges, model/dimension errors and missing labels before any provider work |
| Live budget/results | One embedding per case, 73-case budget, no retries, invalid scores/metadata and provider failures |
| Status policy | Disabled/unset/enabled/invalid flags, missing normalized outputs, unexpected skips and cancelled/failed jobs |
| Secret hygiene | Workflow trust/environment boundaries, sanitized errors and no sensitive source payload in summaries |

The last implementation validation before this documentation recorded **1,440
local offline tests passed, 26 integration tests deselected**, and **207 focused
gate tests passed**, plus Ruff, formatting, mypy, actionlint, lockfile and diff
checks. The full local run included the legacy tests, so its count should not be
quoted as the smaller scoped GitHub CI test count. One upstream LangChain
deprecation warning was reported. The offline gate reproduced all frozen v2
metrics with zero baseline delta.

Those results establish offline behavior, including simulated live-service
boundaries. They do not establish that GitHub can connect to the deployment
database or that a fresh 73-query live CI run has succeeded. This documentation
task makes no new paid calls and does not rerun or claim a new live evaluation.

## 13. Design decisions and alternatives

| Decision | Benefit | Cost / alternative we did not implement |
|---|---|---|
| Extend one existing workflow | Clear job graph and one status policy | Separate workflows could allow independent schedules, but add coordination |
| Offline replay on every PR | Cheap, deterministic and credentials-free | Cannot catch new semantic/BM25 candidate errors or index drift |
| Production fusion reuse | Avoid evaluator/production ranking drift | Depends on a private helper; an incompatible helper change needs deliberate maintenance |
| Live only on relevant, trusted PRs when enabled | Bounds cost and avoids exposing secrets to forks | File rules need maintenance; mixed files can over-trigger; untrusted relevant PRs cannot pass required live checks |
| Frozen minimal fixtures | Fast reviewable evaluation without PDFs or embeddings | Loses text-level evidence inspection inside CI; detailed source review occurs separately |
| Requirement alternatives | Accept equivalent evidence without weakening completeness | Labels require careful human review; chunk changes require versioned updates |
| Three overall floors and domain warnings | Small, understandable MVP policy | Permits domain regressions and some deterioration above the floors |
| No automatic retries in live evaluation | Preserves call budget and clear failure semantics | Transient provider/network failures require a separately authorized rerun |
| Read-only existing corpus | No indexing cost or database writes during CI | Must operate a reachable, stable evaluation database and catalog snapshot |
| Pause switch checked before job admission | No approval prompts or secret setup while paused | Disabled live evaluation leaves a documented coverage gap |
| Separate `ci-status` | Stable name for a required merge check | Remote ruleset still needs configuration; future required gates need explicit dependencies |

We did not add an evaluation framework, distributed workers, a new database,
reranking, a fresh ingestion job per PR, or an LLM judge for deterministic ranking
metrics. Reusing existing functions kept the implementation inspectable and
failure behavior easier to test.

## 14. Troubleshooting and operating discipline

| Symptom | Interpretation / next check |
|---|---|
| Live disabled, offline green, final green | Expected paused mode; no claim of fresh retrieval quality |
| Invalid flag fails even on a UI-only PR | Intentional configuration validation; use exact `true`, `false`, or unset |
| Live enabled but skipped on relevant PR | Check same-repository/trusted-author conditions; final status must fail rather than assume evaluation passed |
| Cannot connect to PostgreSQL | Check hostname/routing/TLS/firewall/service availability; localhost differs between machines |
| Connection succeeds but preflight fails | Check read-only role, catalog membership, exact versions/model, counts, vector dimensions and labeled chunks |
| Replay fails fixture hash/count validation | Check intentional dataset/configuration changes; do not manually bypass identity checks |
| Aggregate passes but dataset warning appears | Overall floors still hold; inspect domain metrics and affected cases before deciding whether the regression is acceptable |
| Missing cost | Usage or operator price is absent; do not report zero |
| Judge returns valid JSON | Structure passed, not necessarily factual judgment quality; human calibration is still needed |
| GitHub allows a merge despite failed status | Check branch protection/rulesets; workflow policy and merge enforcement are separate |

For a regression, first identify which layer failed. Preserve the report, commit,
configuration, dataset identity and source versions. Reproduce the deterministic
part offline, inspect affected cases, and distinguish data problems from algorithm
problems. Do not lower thresholds, rewrite benchmark labels or repeat paid calls
merely to get a green result. Review any legitimate policy or baseline migration
explicitly.

## 15. Interview practice

### A two-minute project explanation

> I worked on CI and evidence-based retrieval evaluation for Trainly, a platform
> that generates training from indexed documents. We began with locked Python
> dependencies, linting, type checks and offline tests. Those protect software
> behavior, but they cannot establish evidence retrieval quality.
>
> We built a 73-question benchmark spanning corporate policies, financial filings
> and equipment maintenance. Each case names source versions, relevant chunks and
> complete evidence requirements, including alternatives. We kept the labels'
> pending-review status visible.
>
> For fast CI, we freeze semantic and BM25 candidate IDs, then replay them through
> the current production 80/20 reciprocal-rank fusion. We do not score saved final
> rankings. Recall and requirement coverage must reach 80%, and complete evidence
> 75%; precision and MRR are monitored. The v2 baseline is 85.73% recall and 59 of
> 73 evidence-complete cases. These are chosen regression floors, not claims of
> production safety.
>
> A separate optional live gate validates the existing corpus and read-only role
> before making exactly one fresh embedding per question. It uses production
> retrieval and the same scorer. It is paused until deployment networking and
> protected secrets are ready. A final status check rejects unexpected skips and
> incomplete results while allowing an explicit pause. Training-audit and LLM
> grounding gates are prepared separately but remain disabled pending calibration.

### Questions you should be ready to answer

**Why not just use pytest?** Mocked tests verify behavior at chosen boundaries.
They cannot establish whether a real query retrieves the passages needed by a
user. Benchmark replay and live retrieval add different evidence.

**Is replay circular if expected rankings are saved?** We save the two candidate
lists, not the final answer. Current production fusion recomputes the final
ranking and scores it against independent evidence labels. It is still limited
to those frozen candidates and cannot test candidate discovery.

**Why do both recall and essential coverage matter?** Recall counts all labeled
relevant chunks. Coverage checks the specific complete fact bundles needed by a
question. A system can find much broadly relevant text but miss the one exception
required to answer safely.

**Why add completeness if coverage is already 86.53%?** Coverage averages partial
success. Completeness shows how many questions have every requirement satisfied.
Only 59/73 do at baseline.

**Why 80%, rather than 95% or 100%?** The user selected an MVP floor below the
measured baseline. We did not establish a universal safety threshold. Higher
requirements need reviewed labels, achievable cutoffs, risk analysis and measured
performance; we should not invent a calibration story.

**What is your biggest current quality concern?** Apple is much weaker than FIST
and overall aggregation can conceal that. Labels still need human review, and
14 questions lack complete evidence. A green aggregate is not a release-quality
claim for every domain.

**Does a high MRR mean the RAG system works?** It means the first relevant chunk
is often early. It says nothing about finding all required passages or producing
a grounded answer.

**Why RRF instead of adding BM25 and cosine scores?** Their scales differ. RRF
combines ranks without score calibration. Our weights and constant preserve the
experiment configuration; they are not universal optima.

**Does 80/20 mean eight semantic results for every two keyword results?** No.
It weights each ranking's reciprocal-rank contribution. Documents can appear in
both, and the final unique result mix is determined by fusion.

**How do you avoid paying twice?** Experiments reuse candidate lists across fusion
variants, production hybrid search reuses one query embedding, and the live gate
enforces a one-query request budget with retries disabled. Judge evaluation reuses
the already-generated training audits rather than regenerating training.

**What makes a missing evaluation different from a disabled evaluation?** A
validated switch deliberately disables the job and is visible in the summary.
Missing normalized outputs, missing cases or unexpected skips are errors, so
infrastructure failures cannot masquerade as a conscious pause.

**How do you prevent evaluation leakage?** Retrieval receives the original query
and selected source versions, not expected chunks or generated answers. Labels
score the results afterward. However, repeatedly tuning against the same public
benchmark can still overfit it; we do not claim a separate held-out test set.

**How do you know the judge is correct?** We do not assume that. Pydantic validates
structure and evidence references, while human calibration must assess semantic
agreement and false approvals. The judge gate remains disabled until that work
and activation policy are ready.

**What happens if a parser change breaks tables?** Replay will not discover new
extraction errors, and live retrieval searches the existing index. Neither
automatically reprocesses PDFs. Source-to-chunk regression fixtures or a separately
approved ingestion evaluation are needed to cover that gap.

**What would you improve next?** Complete human label review; provision the stable,
reachable live evaluation corpus and protected execution; verify one authorized
live run; require `ci-status` remotely; then calibrate training/grounding gates.
After that, consider domain floors, held-out queries and artifact retention based
on demonstrated operational needs.

### Claims to avoid

- “Our training is 85.73% accurate.” That number is retrieval recall on labeled
  benchmark chunks.
- “All domains exceed 80% recall.” Apple does not.
- “We have no regressions.” Current floors permit some score declines and domain
  warnings are nonblocking.
- “The judge is 95% reliable.” That is a provisional pass-rate cutoff, not measured
  judge accuracy.
- “Live CI is validated because mocked tests passed.” Runner networking and real
  service execution need separate evidence.
- “v2 proves the retrieval algorithm improved.” Queries and one evidence mapping
  changed; the comparison is not on an identical test set.
- “The workflow prevents every bad merge.” Remote rulesets and review policies
  are required, and no benchmark covers every future failure.

## 16. Source map and further reading

The authoritative implementation is the linked source, workflow, three fixtures
and tests, not an interview explanation. Useful repository references:

- [Live retrieval deployment and exact trigger rules](live-retrieval-ci.md)
- [Benchmark fixture](../tests/fixtures/retrieval_benchmark_v2.json), [candidate
  replay](../tests/fixtures/retrieval_replay_v2.json), and [frozen
  baseline](../tests/fixtures/retrieval_baseline_v2.json)
- [Regression tests](../tests/test_retrieval_regression.py), [live-boundary
  tests](../tests/test_retrieval_live.py), and [status/flag tests](../tests/test_retrieval_ci.py)
- [Training workflow](training-workflow.md) and [root CI instructions](../README.md)

Repository milestones are `0333287` (offline CI with paid gates explicitly
paused), `ec6b01f` (default semantic Top-12), `e442d2f` (cached 80/20 hybrid), and
`f9b0bfc` (offline/live retrieval gates), merged into the reviewed base at
`7fe5386`. The pause-switch work described here is local and not assigned a new
commit. The saved v2 experiment's `aggregate-comparison.json` was inspected for
the historical comparison and three-call usage figures; it is not an input to CI.

Official background references:

- [GitHub Actions workflows and jobs](https://docs.github.com/en/actions/writing-workflows)
- [GitHub deployment environments](https://docs.github.com/en/actions/deployment/targeting-different-environments/managing-environments-for-deployment)
- [GitHub configuration variables](https://docs.github.com/en/actions/learn-github-actions/variables)
- [uv project dependencies and locking](https://docs.astral.sh/uv/concepts/projects/sync/)
- [LangChain EnsembleRetriever reference](https://reference.langchain.com/python/langchain-classic/retrievers/ensemble/EnsembleRetriever)

These references explain the tools. The measured results, chosen thresholds,
unreviewed-label status and remaining gaps are specific to this Trainly snapshot.
