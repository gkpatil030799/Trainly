# Trainly retrieval benchmark v2

Production code: `e442d2f5d2aa503fa2152e91e854fffa88c03e19` on `hybrid-retrieval-bm25-cache`.

**Execution:** Penguin R04, R09, and R19 each ran once through unchanged production hybrid retrieval. The other 70 cases reuse their exact saved v1 candidates and top-12 order, including R12. No queries were rewritten by the evaluator, and evidence labels were never retrieval inputs.

**Configuration:** semantic 30; whitespace BM25 30; weighted RRF 80/20; c=60; final 12; `text-embedding-3-small`, 1,536 dimensions. SDK retries were disabled only for this isolated execution to enforce the maximum of three requests.

**Identity:** the replay SHA-256 matches the original benchmark v1 bytes. Dataset/KB IDs, all 32 source versions and PDF hashes, all 4,519 indexed chunks, historical candidate text/metadata, and all 73 original fusion outputs were validated before the paid calls. Only the three specified query fields, R12 requirements, and benchmark version differ. Index fingerprints and protected files remain unchanged afterward.

Labels remain `pending_human_review`. This is a provisional benchmark rescore, not CI calibration or threshold approval.

## Metrics

Each cell is **v1 → v2**. Recall, precision and MRR reuse unchanged production evaluation functions. Recall/precision relevance is `candidate_relevant_chunk_ids`; precision divides by 12. Essential coverage is the fraction of requirements satisfied: ALL chunks in ANY ONE valid alternative set must be retrieved. Partial sets earn no credit. Complete evidence requires every requirement. Averages weight each question equally; overall covers all 73 questions.

| Dataset | n | Recall@12 | Precision@12 | Essential coverage@12 | Complete evidence rate | MRR@12 |
|---|---:|---:|---:|---:|---:|---:|
| penguin | 20 | 81.92% → 85.43% | 25.00% → 26.67% | 81.67% → 89.17% | 65.00% → 80.00% | 83.71% → 83.71% |
| apple | 23 | 70.29% → 70.29% | 18.12% → 18.12% | 71.01% → 71.01% | 60.87% → 60.87% | 48.45% → 48.45% |
| fist | 30 | 97.78% → 97.78% | 16.11% → 16.11% | 96.67% → 96.67% | 96.67% → 96.67% | 82.18% → 82.18% |
| overall | 73 | 84.77% → 85.73% | 19.18% → 19.63% | 84.47% → 86.53% | 76.71% → 80.82% | 71.97% → 71.97% |

Overall complete evidence: **56/73 → 59/73**. Two improvements come from new query wording (R09 and R19); one comes solely from corrected evidence mapping (R12). This does not establish an algorithm improvement.

## Four affected questions

| Question | Origin | Recall | Precision | Essential coverage | Complete | MRR |
|---|---|---:|---:|---:|---:|---:|
| R04 | fresh_production_hybrid | 42.86% → 71.43% | 25.00% → 41.67% | 66.67% → 66.67% | 0.00% → 0.00% | 100.00% → 100.00% |
| R09 | fresh_production_hybrid | 66.67% → 83.33% | 33.33% → 41.67% | 50.00% → 100.00% | 0.00% → 100.00% | 100.00% → 100.00% |
| R12 | reused_v1_replay | 75.00% → 75.00% | 25.00% → 25.00% | 50.00% → 100.00% | 0.00% → 100.00% | 100.00% → 100.00% |
| R19 | fresh_production_hybrid | 75.00% → 100.00% | 25.00% → 33.33% | 50.00% → 100.00% | 0.00% → 100.00% | 100.00% → 100.00% |

R04 still lacks the Corporate Travel “Define the business trip” chunk, which contains the trip classification. R09 now retrieves its missing hotel requirement. R19 now retrieves the missing appeal/final-decision requirement. R12 retains exactly the same ranking: Ground Transport chunk 6 is now a valid alternative to chunk 8 for its second requirement. Its strict essential-ID recall remains 50%, while valid-alternative coverage becomes 100%.

## Remaining incomplete cases and missing evidence

There are **14 incomplete cases**: Penguin 4, Apple 9, FIST 1. Missing sets below are requirements, not generated answers. `OR` separates alternative complete sets; `+` joins chunks required together. Full source text, metadata, labels and per-alternative missing IDs are in the JSON outputs.

| Dataset/question | Missing requirement | Missing evidence by alternative |
|---|---:|---|
| penguin R03 | 1 | PC-TE-02-Travel-Authorization.pdf / pages-0001-0002:2 / pages [1] |
| penguin R04 | 1 | PC-TE-01-Corporate-Travel.pdf / pages-0001-0002:2 / pages [1] |
| penguin R10 | 2 | PC-TE-05-Meals.pdf / pages-0001-0002:7 / pages [2] |
| penguin R18 | 2 | PC-TE-09-Exceptions.pdf / pages-0001-0002:1 / pages [1] |
| apple R06 | 1 | Apple-FY2026-Q2-10-Q.pdf / pages-0001-0025:61 / pages [15] + Apple-FY2026-Q2-10-Q.pdf / pages-0001-0025:63 / pages [15] |
| apple R07 | 1 | Apple-FY2026-Q3-10-Q.pdf / pages-0001-0025:51 / pages [12] |
| apple R11 | 1 | Apple-FY2026-Q3-10-Q.pdf / pages-0001-0025:23 / pages [8] + Apple-FY2026-Q3-10-Q.pdf / pages-0001-0025:25 / pages [8] |
| apple R15 | 1 | Apple-FY2026-Q2-10-Q.pdf / pages-0001-0025:18 / pages [7] + Apple-FY2026-Q2-10-Q.pdf / pages-0001-0025:20 / pages [7] |
| apple R16 | 1 | Apple-FY2026-Q3-10-Q.pdf / pages-0001-0025:73 / pages [16] OR Apple-FY2026-Q3-10-Q.pdf / pages-0001-0025:120 / pages [24] |
| apple R17 | 1 | Apple-FY2026-Q1-10-Q.pdf / pages-0001-0025:61 / pages [17] OR Apple-FY2026-Q1-10-Q.pdf / pages-0001-0025:52 / pages [15] + Apple-FY2026-Q1-10-Q.pdf / pages-0001-0025:53 / pages [15] |
| apple R17 | 2 | Apple-FY2026-Q2-10-Q.pdf / pages-0001-0025:74 / pages [17] + Apple-FY2026-Q2-10-Q.pdf / pages-0001-0025:75 / pages [17] OR Apple-FY2026-Q2-10-Q.pdf / pages-0001-0025:61 / pages [15] + Apple-FY2026-Q2-10-Q.pdf / pages-0001-0025:62 / pages [15] |
| apple R19 | 2 | Apple-FY2026-Q2-10-Q.pdf / pages-0001-0025:83 / pages [18] |
| apple R19 | 3 | Apple-FY2026-Q3-10-Q.pdf / pages-0001-0025:84 / pages [18] |
| apple R21 | 2 | Apple-FY2026-Q2-10-Q.pdf / pages-0001-0025:83 / pages [18] |
| apple R21 | 3 | Apple-FY2026-Q3-10-Q.pdf / pages-0001-0025:84 / pages [18] |
| apple R21 | 4 | Apple-FY2026-Q3-10-Q.pdf / pages-0001-0025:84 / pages [18] |
| apple R22 | 1 | Apple-FY2025-10-K.pdf / pages-0001-0025:88 / pages [25] OR Apple-FY2026-10-K.pdf / pages-0026-0050:6 / pages [28] |
| apple R22 | 3 | Apple-FY2026-10-K.pdf / pages-0026-0050:6 / pages [28] |
| fist R03 | 1 | fist3-6.pdf / pages-0101-0115:15 / pages [111, 112] |

Apple misses often include table introduction/unit context and cross-quarter supporting chunks; the FIST miss is the acceptance-test/commissioning-test glossary entry. These are retrieval coverage findings, not answer correctness judgments.

## Usage and validation

**3 provider embedding calls; 139 returned input/total tokens; 0 retrieval failures.** Langfuse built-in estimated cost: **$0.00000278 USD**. The 70 reused results incur no new embedding calls. No answer generation or LLM judge ran.

| Query | Tokens | Estimated USD | Langfuse trace ID |
|---|---:|---:|---|
| R04 | 42 | 0.00000084 | `1ae96ccc8edd5d02188c42d44cefb38d` |
| R09 | 54 | 0.00000108 | `cbd7a02518ff365f30306f76df2ab0a2` |
| R19 | 43 | 0.00000086 | `b0f2d278449b13ec3e76403797e5fa9b` |

**32 focused offline tests passed**, including AND/OR evidence semantics, unchanged precision and cutoff behavior, R12 label-only improvement, and question-weighted aggregation. All 73 updated candidate lists reproduce their stored final rankings offline. Production code, index fingerprints, catalogs and original inputs/artifacts are unchanged. No commits, pushes, reindexing, CI changes, or thresholds were introduced.

## Artifacts

- `Trainly-Retrieval-Replay-73-v2.json`: all 73 candidate/final rankings, per-case origin, query text, source versions and exact indexed content. Reused cases intentionally have no new semantic score or retrieval timestamp; no unavailable values were fabricated.
- `per-question-evaluation.json`: v1/v2 metrics, requirement satisfaction and missing evidence.
- `aggregate-comparison.json`: dataset/overall metrics, differences, incomplete cases and usage.
- `fresh-retrieval-results.json`: exact production outputs for only the three changed queries.
- `embedding-usage.json`, `api-cost.json`, `preflight.json`: provider usage, existing telemetry pricing and provenance checks.
