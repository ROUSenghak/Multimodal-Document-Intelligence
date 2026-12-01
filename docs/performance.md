# Performance: profiling and behaviour-preserving optimisation (v1.0.0 → v1.0.1)

Branch `perf/v1.0.1`. Reference: tag `v1.0.0` (= `2d8e490`). Its backend modules are byte-identical to `596e8d4`, the code evaluated in `fin_eval_v1`. Every number here comes from development data (MMLongBench-Doc development 10-Ks, TAT-DQA *dev*, the project's own PDFs). No frozen test result was used to choose or tune a change.

- Measurement notebook: `notebooks/12_performance_profiling.ipynb`.
- Frozen baseline: `experiments/frozen/perf_baseline_v1.0.0/`.

## What is measured, and what is not

- **What notebook 12 measures.** Notebook 12 replaces the reader with a zero-latency scripted stand-in. Its numbers are therefore **local processing time** of the application: everything except the model call.
- **The model call is measured separately.** End-to-end latency with the paid reader belongs to the live benchmark (§5). It has not been run.
- **Conditions are measured directly:** ingestion, cold start, warm uncached answers, cache hits and the GPU lifecycle. Percentiles come from measured totals, never from sums of stage percentiles.

## 1. Changes (each isolated, tested and measured on its own)

| | Root cause | Change | Equivalence evidence |
|---|---|---|---|
| **P1** quote matching | `quote_match_score` scored every window of page words (about 5 × page words) with a character-level `SequenceMatcher`, up to quadratic in the quote's length. `calculator._best_window` repeated the same scan for each operand. | One cached search returns both the score and the window. Windows are visited by decreasing character-multiset bound (= `quick_ratio`). A window is scored exactly only when that bound and a bit-parallel LCS bound both reach the best ratio so far. Both are upper bounds on the ratio, so the maximum and v1.0.0's tie order are unchanged. | Oracle tests against v1.0.0's code: exact float equality on random tie-heavy, degenerate, Unicode and development 10-K inputs. Notebook 12: 61/61 cases identical. Independent reviewer: about 21,600 random cases identical. |
| **P2** repeated text extraction | Every B1 question re-extracted the whole PDF, OCR included, inside the pinned pipeline, although the app cached the text. `open_document` read the native layer twice. | `answer_question_b1(page_texts=…)` (optional; default unchanged). The app passes its cache, keyed by the document's SHA-256. Opening makes one native pass; OCR runs only on pages under the threshold. | Profile and text equal `inspect_document` / `extract_pages`. Live request fingerprints and grounding are identical. 328/328 scripted answers are identical. |
| **P3** GPU out of memory | The query model (3.1 GB) stayed on the 5 GB MIG slice, and each index build loaded the model again. Every build after a question failed until a restart. | `encode_pages` frees the query model first; the next query reloads it (about 1.5 s). A failed pass clears its frames and the cache. | Embeddings unchanged (fake-model test). Real GPU lifecycle in §2. |
| **P4** PDF lock contention | `B1App.ask` held the PDF lock for the whole question, model call included. | `answer_question_b1(render=…)` lets the app render through its locked page cache. Question serialisation is now an explicit `_question_lock`. The viewer waits at most 2 s for the PDF (`ViewerLock`). | Identical request fingerprints. Tests: the lock is free during the model call, questions remain serialised, the cache holds under concurrent readers. |

An independent code review found one low-severity defect, now fixed: P3's cleanup did not free a failed pass's model. It also found one nit, now fixed: a viewer path could bypass the timeout. It found no output-changing bug.

## 2. Before and after (local processing time, development data)

Hardware: Datalab, A100 MIG `1g.5gb`, 8-core CPU quota. GPU encoder condition `cuda-torch2.14`.

Final run of v1.0.1 (all four changes, uncontended; notebook 12) against the frozen v1.0.0 baseline:

| Workload (local time per question) | v1.0.0 median / p95 | v1.0.1 median [95% CI] / p95 | n |
|---|---:|---:|---:|
| B1, development 10-K (76–85 p), uncached | 2.78 / 5.45 s | **0.21** [0.19, 0.23] / 0.30 s | 31 |
| B1, 161-page synthetic filing, uncached | 4.75 / 7.50 s | **0.26** [0.23, 0.29] / 0.38 s | 31 |
| B1, TAT-DQA dev (1–2 p), uncached | 0.36 / 2.21 s | 0.08 [0.08, 0.09] / 0.14 s | 20 |
| Agent (5 scripted calls), development 10-K, uncached | 0.38 / 3.17 s | 0.21 [0.18, 0.22] / 0.29 s | 31 |
| Agent, 161-page synthetic filing, uncached | 0.44 / 2.80 s | 0.27 [0.25, 0.29] / 0.33 s | 31 |
| Cold start: app ready → first answer on an unopened 10-K | 9.3 s | 6.1 s | 1 |
| Page render while a B1 question is with a 3 s model | 4.2–4.5 s | 0.03 s | 5 |
| Calculator, near-verbatim operand quotes | 0.49–0.74 s | 0.02 s | 2 |
| Opening + first page text, COSTCO (76 p) / 161 p | 3.7 / 8.6 s | 1.9 / 4.6 s | 1 each |

Instrumentation overhead (instrumented / uninstrumented median): 0.90–1.04 for both versions, which is within noise.

**Equivalence** across versions, measured in the same run:
- 328/328 scripted answers have identical deterministic outputs (B1 fingerprints, scores and citations; agent actions, calculations and answers);
- 61/61 quote cases have identical scores and windows;
- calculator checks are identical.

**Independent checks** by separate agents:
- equivalence: 1,806 designed matcher cases plus a 5,000-case fuzz, 240 calculations, 240 grounding checks and 278 opened documents (545 pages): 0 differences;
- code review: no output-changing bug.

**GPU lifecycle.** In one process, 3 cycles of upload → index → B1 and agent questions, over apple_10k (74 p), a TAT-DQA page and ch2 (68 p).

| | v1.0.0 | v1.0.1 |
|---|---|---|
| Index builds | 1 of 6 succeed (out of memory after the first question) | **6 of 6** succeed (notebook 12, 2 cycles); **9 of 9** in a 3-cycle run |
| Answers using visual retrieval | 6 of 36 | **36 of 36**; **54 of 54** in the 3-cycle run |
| GPU memory after each build | | back to 17 MB; peak 3.2 GB |

## 3. What is not solved

1. **Long quotes that are unrelated to the page** still make the matcher slow.
   - Examples: text from another page, or a pure run of dots not copied from the page.
   - The exact bounds stay far above difflib's greedy ratio for unrelated text, so little is pruned. Sharing the search only halves the cost: a 250-word other-page quote takes 175 s → 89 s.
   - Near matches are fast. A 130-word copied dot-leader table span took 68 s and now takes 0.13 s.
   - Removing the remaining tail needs a behaviour change: a quote-length cap or a time budget on verification. It was deliberately not introduced, and it is a decision for the owner.
2. **Ingestion.**
   - OCR costs about 2.4 s per image-only page, once per document.
   - GPU indexing costs about 0.95 s per page, including two model loads per build.
   - A query after an index build reloads the query model (about 1.5 s, once).
3. **Two timing-only effects of P4.** Neither changes outputs.
   - An index build started during another question can take the encoder before that question's retrieval. That question then uses BM25 and says so; in v1.0.0 the build would have waited.
   - Two simultaneous first requests for one document's text can both extract it. The result is identical; this was also true in v1.0.0.
4. **The agent is bound by model latency.** Model calls are about 2.5 s each and an episode makes 4 on average (fin_eval_v1, reported), so the agent's median sits near 10–11 s whatever the local optimisations.

## 4. Statistical feasibility of a 3-point non-inferiority margin

Setting: paired correct/incorrect outcomes of the original vs the optimised system; true difference 0; one-sided α = 0.025; power 0.8. The required number of questions is n ≈ (1.96 + 0.84)² · p_d / m², where p_d is the rate at which the two systems disagree on correctness.

Plausible values of p_d come from replicates on identical inputs:
- E8 B1 repeat: about 0.04;
- fin_eval_v1 agent replicates: 0.05 on TAT-DQA, 0.14 on FinanceBench.

| Margin m | p_d = 0.04 | 0.05 | 0.10 | 0.14 |
|---|---:|---:|---:|---:|
| 3 pts | 349 | 437 | 873 | 1,248 |
| 5 pts | 126 | 157 | 314 | 449 |
| 10 pts | 32 | 40 | 79 | 113 |

Clustering by document raises these numbers further.

**Consequence.** A 3-point margin is not feasible on an acceptance set of tens of new filings with hand-written questions.

- **For P1–P4,** equivalence is established deterministically: identical requests, scores and calculator decisions. An accuracy trial cannot add evidence beyond the reader's own run-to-run variation.
- **For behaviour-changing work** (deadlines, truncation feedback), there are two options:
  - test non-inferiority on TAT-DQA dev at scale. 1,000 questions cost about $2 observed per pair of arms, judged by the fin_eval_v1 per-question costs;
  - or accept a wider margin, 5–10 points, on the new filings and report it as such.

## 5. Live benchmark (prepared; not run)

The plan is frozen in `experiments/specs/perf_live_v1.json`, whose `approval.status` is "pending". It runs from notebook 12 with `VISUALDOC_PERF_LIVE=run`, which is refused until the approval is recorded.

- **Questions:** 31 development 10-K questions and 30 seeded TAT-DQA dev questions (one per document; disjoint from the smoke and profiling documents).
- **Arms:** {v1.0.0, v1.0.1} × {B1, agent}: 244 cells, one replicate.
- **Order:** blocks per question, in seeded order; cells inside each block in seeded order.
- **Setup:**
  - both versions run in one process (v1.0.0 as the package `visualdoc_ref`) and share one GPU encoder;
  - each version has its own reply cache;
  - documents are warm and indexed, and every answer is uncached.
- **Recorded per cell:** end-to-end time, time inside each model call, local time, verification and calculator time, tokens, calls, charged and observed cost, served model, failures.
- **Analysis:** paired by question; bootstrap intervals; p90/p95 only when n ≥ 20. Missed targets are investigated; no cell is excluded.
- **Cost estimate** (fin_eval_v1 per-question costs):
  - expected about **$0.26 observed** and $0.86 charged;
  - worst case $3.76 charged, if every agent episode reached its $0.03 cap.
- **Safeguards:**
  - a $2.00 charged ceiling, enforced before each cell with that cell's worst case;
  - the run stops after 3 consecutive API failures;
  - no rerun.
- **Dry run** with the scripted model: 244/244 cells completed. It checks the mechanics only; it is not a result.
