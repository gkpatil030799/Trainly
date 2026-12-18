# Hybrid retrieval experiment: completed

All **43 questions succeeded**: Penguin 20 and Apple 23. There were no failures in this authorized completion.

| Dataset | Source documents | Indexed chunks | Questions | Semantic Top-30 entries | Keyword Top-30 entries | Final Top-12 entries |
|---|---:|---:|---:|---:|---:|---:|
| Penguin & Co. | 10 | 98 | 20 | 600 | 600 | 240 |
| Apple FY2025–FY2026 | 5 | 1116 | 23 | 690 | 690 | 276 |
| Total | 15 | 1214 | 43 | 1290 | 1290 | 516 |

## Execution

- Original question wording, embedding model, vector dimensions, cosine search and exact source-version restrictions were preserved.
- Semantic retrieval used the existing LangChain PGVectorStore through Trainly's unmodified retrieve_chunks(), with top_k=30. Each question had exactly one new semantic invocation in this completion.
- Saved BM25Retriever Top-30 rankings from the first attempt were reused byte-for-byte at record level. No keyword searches or keyword scoring passes were repeated.
- LangChain EnsembleRetriever used equal weights [0.5, 0.5], c=60 and id_key=chunk_id. It received frozen candidate lists, so fusion made no database retrieval or embedding requests. The first 12 unique chunks were kept.
- The two search paths used the same KB membership, source_id, exact edition, PDF SHA-256 and embedding-model restrictions. The source-filtered keyword corpus was checked unchanged before the saved rankings were reused.
- Indexed text/metadata, application code, dependency manifests, source registrations and knowledge-base mappings were checked unchanged. No reindexing, answers, evaluation metrics, CI changes, commits or pushes.

## API usage and cost

Langfuse confirms **43 successful embedding observations**, using text-embedding-3-small, with **1418 returned tokens**. Estimated cost for this completion: **$0.00002836 USD**, using Langfuse's built-in estimate; this is not an invoice.

The earlier attempt's 43 authentication failures and all previous artifacts remain in the parent directory. They are excluded from the completion's cost estimate; no returned usage was available for those failed requests. The user explicitly authorized this new completion after refreshing the key. No question was automatically retried during this completion.

## Export

- hybrid-results.json: all 43 unchanged questions, semantic/keyword/fused rankings, complete chunk text and original metadata, scores, stored token counts, source ranks and trace IDs.
- summary.json: execution counts, source scope, integrity checks and usage/cost.
- run-config.json: settings, exact source versions, original corpus/input/source hashes and keyword-reuse provenance.
- embedding-usage.json: returned model tokens and estimated cost for each question.
- embedding-observations.json: existing Langfuse observations used for cost reporting; no vectors.
- validation.json: structural checks and offline test results.

Stored chunk token_count values are BERT chunk-token counts; embedding-usage.json contains the separate provider billing-token counts. Cosine relevance, BM25 scores and RRF scores have different meanings and are exported with score_type.

## Validation

Eight offline tests passed, including semantic candidate reuse, chunk-ID deduplication despite identical text, original wording/metadata, single-pass BM25 score capture and completion without repeated keyword calls. Ruff and strict mypy passed for the completion script. Live output checks verified all 43 query strings, all 3096 exported chunk entries, exact metadata/text/token preservation, 12 unique final chunks per question, RRF score accounting and one successful embedding observation per question.

This run records retrieval outputs only; it does not establish that hybrid retrieval improves relevance. No answers, expected-answer matching or evaluation metrics were produced.
