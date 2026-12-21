# Live retrieval CI setup

Implementation is local until reviewed and committed. No live CI run or environment
configuration is implied by the offline tests.

## Execution and final status

Standard checks and the offline 73-question gate run on every PR and push to main.
A separate live job runs after standard checks succeed for retrieval-related PRs.
It invokes the production retrieve_chunks() once per question with its unchanged
query and all exact source versions in the v2 benchmark. It does not load replay
candidates or final rankings, reindex documents, generate training, or judge answers.

The two adapters share benchmark validation, scoring, alternative evidence rules,
macro aggregation, frozen v2 baselines, warnings, thresholds, and summary formatting.
The baseline is now a separate small fixture so live evaluation does not read replay
data. Its numeric values and the benchmark labels are unchanged.

ci-status always runs after checks and live-retrieval. A relevant PR requires both
jobs to succeed. A missing change-detection output, missing configuration, disabled
operator activation, untrusted/fork skip, failure, or cancellation cannot pass.
An unrelated PR or push to main requires standard checks to succeed and live to be
skipped. The disabled training/LLM job remains independent and disabled.

## Protected environment and trust

Before enabling, create the GitHub environment named retrieval-evaluation:

- Require an independent reviewer; prevent self-review and protect environment
  changes. Review the exact PR commit, including workflow and dependency changes.
- Permit deployment from the approved PR branch/ref patterns. This job evaluates
  the pinned GitHub PR merge snapshot, not mutable branch contents.
- Put evaluation credentials only in this protected environment. Do not provide
  fallback repository/organization secrets with the same names: that would remove
  the environment-only release boundary if protection were misconfigured.
- Restrict the database account and API project to evaluation use.
- Set TRAINLY_LIVE_RETRIEVAL_ENABLED=true only after the corpus, metadata snapshot,
  credentials, network access, and protections are ready. Unset/false deliberately
  fails a required evaluation rather than silently marking it skipped/passed.

The workflow also requires the PR head repository to equal the base repository
and the author association to be OWNER, MEMBER, or COLLABORATOR. Forks and other
untrusted PRs never get evaluation secrets; relevant ones fail final status until
a maintainer reviews them and creates an approved same-repository branch/PR.
Do not use pull_request_target to execute PR code.

Environment protection is a GitHub plan/repository capability and cannot be
created or verified by these local code changes. If required protection is
unavailable, leave live execution disabled. The maintainer must arrange an
appropriately protected workflow before releasing secrets; the required gate
does not claim success in the meantime.

Require ci-status in main's branch protection/ruleset. Protect reviews of CI,
retrieval code, fixtures and dependency changes, for example with CODEOWNERS and
required reviews. No branch protection, secrets, variables, or GitHub environment
settings are changed by this implementation.

## Secrets and variables

Protected environment secrets:

| Secret | Required value |
|---|---|
| OPENAI_API_KEY | Evaluation OpenAI project credential |
| POSTGRES_HOST | Existing indexed PostgreSQL host reachable from GitHub runners |
| POSTGRES_PORT | PostgreSQL port; workflow defaults to 5432 |
| POSTGRES_DB | Existing evaluation database |
| POSTGRES_USER | Dedicated restricted read-only role |
| POSTGRES_PASSWORD | That role's password |
| TRAINLY_EVAL_CATALOG_JSON | Existing registration/catalog metadata snapshot described below |

Repository or environment variables (not credentials):

| Variable | Meaning |
|---|---|
| TRAINLY_LIVE_RETRIEVAL_ENABLED | Explicit operator activation; required value true |
| TRAINLY_VECTOR_SCHEMA | Schema containing the existing trainly_vectors table |
| TRAINLY_EVAL_PGSSLMODE | Workflow defaults to require; use your database's appropriate verified TLS setting |
| TRAINLY_QUERY_EMBEDDING_USD_PER_MILLION | Optional current price for the production query embedding model |

The activation variable must be visible to both the job's activation check and its
execution step. Normal GitHub configuration-variable precedence applies.
The embedding price is operator-maintained, never inferred or hardcoded. Missing
price or returned token usage is reported as cost unavailable, not zero. The
estimate is returned input tokens times that model's configured unit price, not
an invoice. Pricing does not change retrieval or quality thresholds.

## Existing corpus and read-only database

Use the existing v2 evaluation corpus: Penguin (98 chunks), Apple (1,116), and FIST
(3,305), in their exact 32 source versions. Nothing in CI creates tables, indexes,
documents or embeddings for those documents. The runner must be able to connect
to the existing database; this Cloud instance's localhost database is not itself
a GitHub-runner-accessible service.

Provision a dedicated role administratively; example SQL below must be adapted
and run by the operator, never by CI:

    CREATE ROLE trainly_eval LOGIN PASSWORD '<managed-secret>'
        NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
    ALTER ROLE trainly_eval SET default_transaction_read_only = on;
    GRANT CONNECT ON DATABASE trainly TO trainly_eval;
    GRANT USAGE ON SCHEMA evaluation_schema TO trainly_eval;
    GRANT SELECT ON evaluation_schema.trainly_vectors TO trainly_eval;

Do not grant write privileges or membership in writer/owner roles. Revoke schema
CREATE privileges inherited via PUBLIC or other roles where necessary. Database
TLS, firewall/access controls and private network arrangements remain operator
responsibilities; no database service or tunnel is added to CI.

Preflight runs a read-only transaction, checks default_transaction_read_only,
role flags, SELECT access, absence of table write privileges, and absence of
schema CREATE. It validates every KB identity and latest registered source
version before paid calls. Then it checks all three filtered corpora: model,
1,536-dimensional vectors, nonempty indexed text, unique chunk IDs, expected
counts, all selected source versions, and presence of every labeled evidence ID.
Production query embedding model/dimensions are checked before the first query.
An incompatible/missing corpus or unsafe role fails before any paid operation.

This checks effective privileges on the evaluation table/schema, not a complete
database security audit. The operator must ensure the role has no unrelated
write permissions or elevated memberships.

## Catalog snapshot

KB membership and version manifests are local JSON files in Trainly, not PostgreSQL
KB tables. GitHub runners therefore need a protected copy of existing metadata to
validate KB identity and membership; benchmark labels alone are not a registration
catalog.

TRAINLY_EVAL_CATALOG_JSON is one JSON object containing three unmodified record lists:

    {
      "knowledge_bases": [existing catalog records for the three evaluation KBs],
      "knowledge_base_documents": [existing association records for those KBs],
      "documents": [existing manifest records for all their registered source versions]
    }

The lists use Trainly's existing JSON conventions. Document records need source_id,
edition, sha256, and a timezone-aware registered_at. Include every registered
version for the selected sources so latest-version checks cannot accidentally
select an obsolete benchmark version. Do not include document bytes, embeddings,
or secrets. The snapshot is written only to a private temporary directory,
validated with existing membership/version functions, and removed afterward.

The operator can export the snapshot from the existing application data directory
using this local, read-only example. It writes a file under ignored output/, not
to stdout or GitHub:

    import json
    from pathlib import Path

    benchmark = json.loads(Path("tests/fixtures/retrieval_benchmark_v2.json").read_text())
    kb_ids = {d["knowledge_base_id"] for d in benchmark["datasets"]}
    root = Path(".cache/trainly")
    catalog = json.loads((root / "knowledge_bases.json").read_text())
    associations = json.loads((root / "knowledge_base_documents.json").read_text())
    associations = [r for r in associations if r["knowledge_base_id"] in kb_ids]
    source_ids = {r["document_id"] for r in associations}
    documents = json.loads((root / "documents/manifest.json").read_text())
    bundle = {
        "knowledge_bases": [r for r in catalog if r["knowledge_base_id"] in kb_ids],
        "knowledge_base_documents": associations,
        "documents": [r for r in documents if r["source_id"] in source_ids],
    }
    target = Path("output/live-retrieval-catalog.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(bundle))

Set the environment secret from that file through GitHub's protected environment
settings. This implementation does not run the export or modify remote settings.
The small three-KB snapshot should fit GitHub's secret-size limit; trim unrelated
records/unused metadata if necessary while retaining all registered versions.

This is a deliberate immutable evaluation snapshot, not a continuously synchronized
copy of the live application's catalog. Corpus/catalog updates require explicit
review together with benchmark/version compatibility; there is no automatic
baseline or label approval/update.

## Cost, reporting and limits

The job has a 15-minute timeout. SDK retries are disabled for this run, request
timeout is 30 seconds, and a small SDK-interface wrapper counts requests and
returned usage. It permits one query embedding per question and at most 73 per
run. Candidate expansion reuses production's existing query vector. Any extra
embedding attempt fails before another provider request. External tracing is
disabled; no Langfuse or LangSmith export is performed.

Preflight failures produce zero query embeddings. Retrieval failures stop the
evaluation without automatic reruns, fail final status, and list unfinished
queries. A manually rerun GitHub job is a new run with a new maximum of 73 calls.
Ordinary progress/status reads never initiate evaluation themselves.

GitHub step summaries include trigger reason, status, per-dataset and overall
metrics and changes from the frozen v2 baseline, blocking checks, incomplete
evidence IDs, unfinished queries after failures, API attempts, returned tokens,
estimated cost when priced, and duration. Only IDs and metrics are reported:
credentials, vectors and document text are not logged or exported. Provider and
SQL errors are sanitized to controlled diagnostics and exception types.

No live evaluations run during implementation/testing. Offline tests mock
PostgreSQL and provider boundaries. A successful test suite does not demonstrate
successful live CI, reachable evaluation infrastructure, or retrieval quality of
new parser/chunker versions. The live gate searches the existing index; changed
parsing/chunking code is not automatically reindexed or evaluated on new chunks.

## Exact trigger paths

The authoritative rules are RETRIEVAL_MODULES and RETRIEVAL_PATHS in
src/trainly/retrieval_ci.py. Git diff uses the PR merge base, includes additions
and deletions, and disables rename detection so both old/new paths are examined.
No file must still exist on disk to trigger a run.

Shared SourceVersion schemas in training_design.py, retrieval tool restrictions
in training_tools.py, and query tracing in tracing.py are included deliberately.
Other training orchestration/agents, presentation/adaptation and UI modules are
excluded. Detection is file-level: a change confined to an unrelated symbol
inside one of those mixed shared files can conservatively trigger live retrieval.

Current exact patterns:


```text
.github/workflows/*retrieval*.yaml
.github/workflows/*retrieval*.yml
.github/workflows/ci.yml
docker-compose.yml
migrations/*.sql
pyproject.toml
src/trainly/chunking.py
src/trainly/config.py
src/trainly/database.py
src/trainly/document_upload.py
src/trainly/embeddings.py
src/trainly/hybrid_retrieval.py
src/trainly/ingestion.py
src/trainly/knowledge_base_documents.py
src/trainly/knowledge_bases.py
src/trainly/parsing.py
src/trainly/pipeline.py
src/trainly/retrieval.py
src/trainly/retrieval_ci.py
src/trainly/retrieval_evaluation.py
src/trainly/retrieval_live.py
src/trainly/retrieval_regression.py
src/trainly/schema.sql
src/trainly/tracing.py
src/trainly/training_design.py
src/trainly/training_tools.py
src/trainly/uploaded_sources.py
src/trainly/versioning.py
tests/fixtures/dimensional_modeling_retrieval_cases.json
tests/fixtures/retrieval_*.json
tests/test_chunking*.py
tests/test_config*.py
tests/test_database*.py
tests/test_document_upload*.py
tests/test_embeddings*.py
tests/test_hybrid_retrieval*.py
tests/test_ingestion*.py
tests/test_knowledge_base_documents*.py
tests/test_knowledge_bases*.py
tests/test_parsing*.py
tests/test_pipeline*.py
tests/test_retrieval*.py
tests/test_retrieval_ci*.py
tests/test_retrieval_evaluation*.py
tests/test_retrieval_live*.py
tests/test_retrieval_regression*.py
tests/test_tracing*.py
tests/test_training_design*.py
tests/test_training_tools*.py
tests/test_uploaded_sources*.py
tests/test_versioning*.py
uv.lock
```
