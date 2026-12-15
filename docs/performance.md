# Performance: profiling and behaviour-preserving optimisation (v1.0.0 → v1.0.1)

Branch `perf/v1.0.1`. Reference: tag `v1.0.0` (= `2d8e490`). Its backend modules are byte-identical to `596e8d4`, the code evaluated in `fin_eval_v1`. Every number here comes from development data (MMLongBench-Doc development 10-Ks, TAT-DQA *dev*, the project's own PDFs). No frozen test result was used to choose or tune a change.

- Measurement notebook: `notebooks/12_performance_profiling.ipynb`.
- Frozen baseline: `experiments/frozen/perf_baseline_v1.0.0/`.

## What is measured, and what is not

- **What notebook 12 measures.** Notebook 12 replaces the reader with a zero-latency scripted stand-in. Its numbers are therefore **local processing time** of the application: everything except the model call.
- **The model call is measured separately.** End-to-end latency with the paid reader belongs to the live benchmark (§5), which was run later with v1.0.1 and frozen in `experiments/frozen/perf_live_v1/`.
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

## 5. Live benchmark (executed 2026-12-01; frozen in `experiments/frozen/perf_live_v1/`)

- **Approval and spend.** The owner approved a $2.00 charged ceiling. The run cost **$0.843 charged** ($0.296 at list price): 244/244 cells, no failure, no retry.
- **Protocol** (as frozen in the spec):
  - 61 development questions (31 MMLongBench-Doc 10-K questions, 30 TAT-DQA dev questions);
  - {v1.0.0, v1.0.1} × {B1, agent}, in one process with a shared GPU encoder, in seeded order;
  - separate reply caches, every answer uncached.
- **Accuracy rule.** The scoring was added to the spec before any paid call: the frozen S-v1 cell for the 10-K questions and the frozen S-F cell for TAT-DQA.
- **Provenance.** The run executed the v1.0.1 tree (launch commit `6e10561`). `PROVENANCE_CORRECTION.json` explains why the run's own provenance file shows a later tree.

| n = 61 per row | v1.0.0 median / p90 / p95 | v1.0.1 median / p90 / p95 | paired median difference [95 % CI] |
|---|---:|---:|---:|
| B1, end to end | 3.31 / 5.37 / 5.90 s | **1.70 / 2.97 / 3.19 s** | −1.22 s [−1.88, −0.67] |
| B1, local (end to end − model) | 1.99 / 2.85 / 3.36 s | 0.07 / 0.21 / 0.26 s | |
| Agent, end to end | 4.20 / 15.3 / 18.5 s | **3.75 / 14.6 / 16.1 s** | −0.12 s [−0.29, +0.14] |
| Agent, local | 0.17 / 3.34 / 5.57 s | 0.11 / 0.38 / 0.44 s | |

By document type, B1 end-to-end medians:
- development 10-Ks: 4.14 → 1.95 s;
- TAT-DQA pages: 1.72 → 1.55 s.

The agent's 10-K median goes from 8.09 to 6.09 s. These are measured totals, not sums of stages.

Accuracy (frozen S-v1 / S-F; development data, n = 61; question-bootstrap intervals):

| | v1.0.0 | v1.0.1 | paired difference |
|---|---:|---:|---:|
| B1 | 0.459 [0.33, 0.59] | 0.426 [0.30, 0.54] | −0.033 [−0.082, 0.000]; 0 fixed / 2 broken |
| Agent | 0.541 [0.41, 0.66] | 0.541 [0.41, 0.67] | +0.000 [−0.066, +0.066]; 2 / 2 |

**Reading the accuracy rows.**
- B1's requests are byte-identical in both versions (P1–P4 are deterministic and verified equal). Its answer changes are the reader's run-to-run variation: only 83.6 % of the B1 answers were identical across the two versions, and 78.7 % for the agent.
- With n = 61 the paired intervals are roughly ±5–7 points. **No non-inferiority conclusion is drawn.**
- Equivalence of P1–P4 rests on the deterministic checks in §1–2.

**Provisional targets on these questions:**

| Target | Result |
|---|---|
| B1 median ≤ 5 s | met (1.70 s) |
| B1 p95 ≤ 10 s | met (3.19 s) |
| Agent median ≤ 12 s | met (3.75 s) |
| Agent p95 ≤ 30 s | met (16.1 s) |
| B1 non-model median ≤ 0.5 s | met (0.07 s) |

These are development questions, half of them on one-page TAT-DQA documents. The independent acceptance run (§6) is the check on full filings.

No provider-side prompt caching was observed (0 cached tokens), so the order confounder declared in the spec did not arise.

## 6. v1.1.0: behaviour-changing conditions (separate from the equivalence work)

v1.1.0 is recorded in `experiments/specs/app_v1.1.0.json`. It changes answers only on the paths below; each is tested in `tests/test_v110_reliability.py`.

- **C1, quote cap.**
  - A non-verbatim quote longer than 40 words is not fuzzy-verified: grounding marks it "too long to verify", and the calculator refuses it with a fix.
  - This removes the residual tail of §3.1 (long unrelated quotes: up to 89 s even after P1).
  - Development replies: 0.3 % of quotes exceed 40 words (E8 1/227, E10 1/445). The prompt already asks for at most 30.
- **C2, deadlines and cancellation.**
  - B1 has 20 s, through the client timeout of its one call.
  - The agent has 45 s: a forced finish when less than 12 s remain, no call when less than 3 s remain, and every call's client timeout capped at the time left.
  - Cancellation is checked before every model call and every tool.
  - There is no B1 fallback after a deadline or a cancellation. An early transport timeout with time left is still an API error, followed by B1.
  - A sent call stays charged.
  - In fin_eval_v1, LLM time alone exceeded these deadlines in 0/408 B1 episodes and 1/816 agent episodes.
- **C3, truncated replies.** A reply cut off at the output limit is answered with why and how to fix it (shorter quotes, no dot runs). The fin_eval_v1 agent had 27 such calls in 10 episodes.
- **UI.**
  - Questions run in a worker thread, with provisional progress (the agent's steps) and a Stop button.
  - The demo samples are independent public filings.

## 7. Acceptance on independent public filings (v1.1.0; frozen in `experiments/frozen/acceptance_v1/`)

**Material.**
- 5 FY2024 filings (Chewy, BJ's, DICK'S, American Eagle, Ziff Davis), downloaded from the companies' investor-relations hosts. None of these companies is in FinanceBench, TAT-DQA or MMLongBench-Doc.
- 60 questions: 24 extraction, 16 computation, 4 multi-page, 11 text or count, 5 unanswerable.
- Gold answers and evidence pages were written from the filings' text and frozen before any system output on these filings (`experiments/specs/acceptance_v1.json`).
- **Limitation:** the question writer also built the system, so this is not an independent human set.

**Run.** 120/120 cells, $0.460 charged ($0.180 at list price). Total paid spend of this phase: **$1.302 charged** against the $2.00 ceiling.

| v1.1.0, n = 60 each | B1 | Agent |
|---|---:|---:|
| Accuracy [95 % CI, questions] | 0.483 [0.367, 0.617] | **0.700** [0.583, 0.817] |
| 95 % CI, 5 document clusters (unstable) | [0.350, 0.633] | [0.467, 0.933] |
| Wrong answers | 17 (28.3 %) | 13 (21.7 %) |
| Abstentions on answerable questions | 14 | 5 |
| Unanswerable questions refused | 5/5 | 5/5 |
| Evidence recall of pages seen | 0.473 | 0.709 |
| Cites an annotated evidence page | 0.683 | 0.780 |
| Citation validity / quotes supported | 1.000 / 0.917 | 1.000 / 0.900 |
| End-to-end median / p90 / p95 | 1.79 / 2.26 / 2.51 s | 5.13 / 15.65 / 16.97 s |
| Local time median / p95 | 0.13 / 0.37 s | 0.24 / 0.52 s |
| Model calls per answer | 1.00 | 3.38 |

- **Paired comparison.** Agent − B1 = **+21.7 points [+11.7, +33.3]**: 13 questions fixed, 0 broken, n = 60. The interval excludes zero, but it comes from five documents of one kind (US retail and media annual reports), so it is not a general claim.
- **v1.1.0 conditions.** Not triggered on any answer (C1 long quotes 0, C2 deadline stops 0, C3 truncated replies 0). On these questions v1.1.0 behaved exactly as v1.0.1.
- **Latency targets:** all met.

**Why answers were wrong.** Descriptive; not used to change anything.

1. **The previous fiscal year's column** accounts for about half the wrong answers in both workflows: for example 580,710 for 476,798 and 0.86 for 1.68. Multi-year tables are where the system fails most. It is the first reliability problem to address, as a new condition.
2. **B1 rounding and arithmetic done by the model,** without a calculator: for example 91.4 % for 91.9 % and 1.42 for 1.41. The agent's calculator avoids most of these.
3. **Rounded narrative figures in place of table values:** "$456.5 million" for 456,475 thousand. The strict rule counts them wrong. Counting them right would add about 2–3 points per arm; the frozen rule is kept.
4. **An answer for a different date:** 189 gas stations "as of the date of this filing", against the 186 asked for at fiscal year end.

**Calculator.** 51 agent calculations: 16 accepted, all used in the answer, and 35 refused (69 %). The refusal rate is still high, as in fin_eval_v1. Its causes (quote provenance, the value's position in the quote) are unchanged by v1.1.0.

**What this supports, and what it does not.**
- **Supported:** on independent filings and questions, the agent answered more questions correctly than B1 (+21.7 points) and was within its latency targets. Both workflows abstained correctly on all unanswerable questions.
- **Not supported:**
  - any statement about v1.1.0 against v1.0.x accuracy, beyond the absence of triggers;
  - any non-inferiority statement;
  - performance on scanned filings (none was in the set);
  - an error rate low enough for unsupervised use. About one answer in five is wrong, mostly the wrong year, so a human must check the cited page.

## 9. Fiscal-period interpretation: root cause and v1.3.0 (branch `fix/fiscal-periods`)

This investigation was offline, on development filings only. The acceptance set was not used: it only supplied the symptom reported in §7. Evidence and code: notebook 14 and `experiments/specs/fiscal_dev_v1.json`.

**Where the error arises, stage by stage.**

| Stage | Finding | Cause? |
|---|---|---|
| Extraction for the reader | The reader receives page images. Headers are legible: Torrid's columns read "February 1, 2025 \| February 3, 2024 \| January 28, 2023". | No |
| Extraction for text-based steps | The text layer drops the months ("2025 2024 2023"). One filing in 11 (Five Below) has an unreadable text layer on 79 of 80 pages, which silently disables search fallback, the text tool, quote verification and calculator provenance. | Secondary |
| Retrieval of the table | The right statement or MD&A table is retrieved. | No |
| Retrieval of the definition | The defining page reached B1's 4 pages for 4 of 6 filings tested (ranks 3–5); for Macy's and Signet it ranked 29–44. | Contributes |
| Table interpretation (reader) | The question names a fiscal year in the company's convention; the columns show period-end dates or their years. Conventions differ: Macy's, Gap, Kohl's, Torrid and Five Below name the year ended Feb 1, 2025 "2024"; Signet names it "Fiscal 2025"; Boot Barn's fiscal 2025 ends in March. Mapping a name to a column needs the filing's own definition. | **Yes** |
| Agent reasoning | The agent could search for the definition, but nothing directs it to, and each search costs a call. | Contributes |
| Calculator input | The calculator verifies that an operand is printed where quoted, not its period, which the model states. A wrong column passes every check. | Inherits |

**Why the v1.2.0 period warning failed.** It read periods from text-layer year headers. These carry period-end years, so they cannot be mapped to fiscal names without the filing's definition.

**Remedy: candidate v1.3.0.** No company-specific rule and no new model.

- **C5, the filing's own definition for the reader.**
  - At ingestion, up to 3 defining sentences are found deterministically. Three forms are recognised: "… refer to / represent … ended (or to) <date>"; "<date> (fiscal 2024)"; and a flattened fiscal-period table.
  - They are quoted verbatim with their pages. B1 gets them after the question in its request, not in retrieval; the agent gets them in its first message.
  - A filing without such a sentence gets a byte-identical request (tested).
  - **Offline results:**
    - notes on 8 of 11 development filings, every quoted sentence a genuine definition;
    - none for Clorox, Mattel and Tractor Supply, whose headers already match their fiscal names;
    - **0** false extractions on 20 MMLongBench-Doc development documents and 274 TAT-DQA dev documents.
  - **Cost:** 87–289 extra prompt tokens per request on filings with a note.
- **C6, OCR for unreadable text layers.**
  - A page with more than 2 % of `# & ! @`, control or private-use characters is read by OCR.
  - **Calibration on 2,591 non-test pages:** Five Below 78 of 80 pages flagged; no other page above 0.013. The margin is narrow (0.013 against 0.02).
  - A wider character set flagged the mathematics slides of `ch2.pdf` and was rejected.
  - **Cost:** OCR takes about 4 s per affected page, once per document (Five Below: 337 s at first opening).

**Development set and controlled evaluation** (`fiscal_dev_v1`; approved and run, results below).

- **Material:**
  - 11 public filings from companies outside every benchmark and the acceptance set, with mixed fiscal calendars;
  - 66 questions: current and prior fiscal-year figures, balance-sheet items at fiscal year ends, a growth or ratio, and a date-phrased control.
- **Gold answers.** Each is the printed value in the verified row and column of its page (65 mechanically, 1 on the page image). No benchmark label is used.
- **At-risk questions.** 15 questions target a column whose displayed year differs from the asked fiscal year.
- **Arms.** v1.1.0 vs the candidate × {B1, agent}: 264 cells, one GPU process, shared encoder, seeded order.
- **Scoring.** The frozen S-F numeric rule. A period error is an answer equal to another period's value of the same row.
- **Decision rule, fixed before any output.** Adopt C5 only if at-risk accuracy improves in both workflows (pooled exact sign test p < 0.05) and the controls' paired 95 % lower bound stays above −10 points.
- **Budget.** Ceiling **$1.50 charged**; expected about $1.02 charged and $0.40 at list price.
- **Limits.** 15 at-risk questions can only reveal a large effect; there is one replicate; the questions were written by Claude.

**Dry run** (scripted model, no cost; 264/264 cells):
- The candidate sent the note in exactly the 96 cells of the 8 filings with a definition. The reference never sent it.
- An earlier dry run had exposed a harness bug: the reference folder shadowed the candidate package, so both arms ran v1.1.0. The worker now checks the modules it actually imported, not the files on disk.
- The earlier live benchmark was not affected: its worker asserted the imported module's location before adding the reference path.

### 9.1 fiscal_dev_v1 results (paid run, 2026-12-02; spec unchanged after approval, `experiments/frozen/fiscal_dev_v1/`)

- **Run:** 264/264 cells, 0 failures, $1.091 charged against the $1.50 ceiling.
- **Shared retrieval is valid.** B1's four supplied pages were identical across versions for 66 of 66 questions. OCR differed only on Five Below (4 pages in v1.1.0, 82 in v1.3.0); on the other 10 filings the two versions had identical text.

| | B1 v1.1.0 | B1 v1.3.0 | Agent v1.1.0 | Agent v1.3.0 |
|---|---|---|---|---|
| At-risk accuracy (n = 15) | 0/15 | 2/15 | 6/15 | 11/15 |
| Paired difference [bootstrap 95 % CI]; fixed / broken | | +0.13 [0, +0.33]; 2 / 0 | | +0.33 [+0.13, +0.60]; 5 / 0 |
| At-risk period errors | 2 | 0 | 4 | 3 |
| Control accuracy (n = 51) | 23/51 | 23/51 | 46/51 | 45/51 |
| Control difference [95 % CI]; fixed / broken | | 0.00 [−0.06, +0.06]; 1 / 1 | | −0.02 [−0.08, +0.04]; 1 / 2 |
| Period errors, all 66 questions | 3 | 1 | 4 | 3 |
| Median / p95 answer time | 1.93 / 3.92 s | 2.03 / 4.18 s | 5.47 / 18.5 s | 5.40 / 17.5 s |
| Prompt tokens per question | 4,020 | 4,164 | 27,057 | 27,678 |
| Charged cost (66 questions) | $0.0529 | $0.0539 | $0.4866 | $0.4975 |

**Decision rule** (pre-registered): **met.**
- At-risk accuracy improved in both workflows.
- Pooled sign test: 7 fixed, 0 broken, p = 0.016. Pooling counts gap-5 twice; counting each question once gives 6 / 0, p = 0.031.
- Both control lower bounds are above −0.10.

**Critical assessment.**
- **A partial fix.** Period errors fell from 7 to 4. Of the 7 fixes, 4 were period errors that became correct; 3 were abstentions that became correct (agent).
  - The candidate still makes period errors on Torrid (agent, torrid-1 and torrid-2) and Macy's (agent, macys-4), although their notes are correct.
  - It made one new period error on a control (kohls-1, B1, fiscal 2022's column). Kohl's note is the flattened table form, with trailing unrelated text and a near-duplicate from p. 44. Note quality may matter. Trimming or deduplicating the note would be tuning on this set, so it was not done.
- **Run-to-run noise.** On the 3 filings without a note, requests were identical in both versions.
  - B1: 0 of 18 verdicts changed.
  - Agent: 1 of 18 changed (clorox-2, correct → wrong). That is pure noise, about 6 %.
  - The agent's 5 / 0 at-risk result exceeds that noise, but there is one replicate and only 15 at-risk questions; the CIs are wide.
- **B1 is limited by retrieval on long 10-Ks, not by periods.** The verified statement page was among B1's 4 pages for 2 of 15 at-risk and 13 of 51 control questions. B1 abstained on 13 of 15 at-risk questions in both versions. C5 cannot help when the table is not supplied. This affects application readiness more than period handling, and it is outside this fix.
- **C5 and C6 separately.**
  - C5 alone is measured on the 7 noted filings with unchanged text: at risk, B1 +0.15 (2 / 0) and agent +0.38 (5 / 0).
  - On Five Below the two act together; its note exists only because of OCR, so the effects cannot be separated there. C5 + C6 changed no accuracy verdict on Five Below (0 of 12 pairs): the page images were readable in both versions.
  - C6's measurable effect is on verification. On Five Below, agent calculator checks went from 0 verified / 4 refused to 2 verified / 2 refused.
  - Across all computation questions, agent answers backed by a verified calculation rose from 7/11 to 10/11.
- **Not affected:** latency and cost (+2 % charged; +198 prompt tokens on average, 87–298, only on filings with a note).

**Ingestion.** The run's ingest timings are confounded: v1.1.0 built each visual index (GPU, 60–130 s per filing) and v1.3.0 copied it.
- Measured separately, text extraction is identical (2–5 s) on 10 filings.
- On Five Below, C6 adds about 320 s at first opening: 326 s sequential OCR of 82 pages, against about 15 s for v1.1.0's 4 pages.

### 9.2 OCR latency (offline, Five Below; `experiments/frozen/fiscal_dev_v1/ocr_latency_*`)

- **Where the time goes.** Rendering at 150 dpi takes ≤ 15 ms per page; Tesseract takes the rest (0.8–6 s per page, about 4 s on average).
- **Tesseract threading does not help.** 8 pages took 23.9 s by default and 19.9 s with `OMP_THREAD_LIMIT=1`.
- **The CPU count is misleading.** The container shows 256 CPUs, but its cgroup quota is 8.
- **Page-parallel OCR, one process per page, byte-identical to sequential OCR on all 84 pages:**
  - 4 workers: 83 s (3.9×);
  - 8 workers: 43 s (7.5×).
- **The text is not cached on disk.** It is kept in memory only, so every restart or new session re-OCRs the document. The visual index, by contrast, is already stored on disk by SHA-256.

**Proposal (not implemented; awaiting the assessment):**
1. **Store page texts on disk.** Key them by document SHA-256 plus the text policy: OCR language, dpi, word threshold, garbled rule, PyMuPDF version. This mirrors `VisualIndexStore` and makes a repeat opening about 3 s instead of 326 s.
2. **OCR the flagged pages in a small process pool,** sized by the cgroup quota (not `os.cpu_count()`), capped at 4, with `OMP_THREAD_LIMIT=1`. First opening would drop to about 85 s with identical text.

**Rejected:**
- Lower dpi: changes the text.
- Lazy per-page OCR: C5's definition search and the text tools need every page.
- Overlapping OCR with the GPU index build: more concurrency for less gain than (1) and (2).

### 9.3 Assessment and adoption (2026-12-02, branch `consolidation/v1.4`; not merged)

C5 and C6 were assessed separately. No question of `fiscal_dev_v1` was re-run or used to tune either condition.

**C5, the filing's fiscal-year definitions: adopted.**
- Evidence: the pre-registered decision rule was met (§9.1). On the 7 filings where only C5 acted, at-risk accuracy rose in both workflows (B1 2 fixed / 0 broken, agent 5 / 0), with controls flat.
- Strength: one replicate and 15 at-risk questions. The agent's effect exceeds the measured run-to-run noise (about 6 % of verdicts); B1's effect (2 / 0) is small on its own.
- Cost: +2 % charged, 87–298 prompt tokens, only on filings with a definition. A filing without one gets a byte-identical request.
- Residual errors are limitations, not tuning targets: 3 agent period errors with a correct note (Torrid ×2, Macy's), and 1 new B1 period error on a control (Kohl's, where the note is a flattened table with trailing text).

**C6, OCR for unreadable text layers: adopted, on a different ground.**
- No accuracy effect: 0 of 12 Five Below verdict pairs changed. The reader works from page images, which were legible in both versions.
- Benefit: text-based steps work again on a garbled filing. Calculator verification on Five Below went from 0 verified / 4 refused to 2 verified / 2 refused, and the search fallback and the text tool get real text.
- Risk: the threshold rests on one positive filing, with a narrow margin (highest clean page 0.0127, rule 0.02, lowest garbled page 0.025). A false positive replaces a clean page's text layer by OCR of the same page: slower, and possibly a different text, but not unreadable. A garbled page that falls below 2 % stays garbled, as in v1.1.0.
- The spec's prose says 5 %; the evaluated code used 2 %. A 5 % rule would have caught 20 of 78 garbled pages (`experiments/specs/fiscal_dev_v1_deviations.md`).
- Cost: about 4 s of OCR per affected page at first opening (Five Below: 326 s sequentially). §10 addresses this cost.

**Not adopted:** v1.2.0's period-column warning (PR #4). It caught 0 of 30 acceptance errors, and C5 addresses the same cause. No new evidence supports it.

## 10. v1.3.1 ingestion and demo performance

Notebook 15 measured 11 development filings in fresh processes. The extractor, sequential cold, parallel cold and reopened arms produced a single identical text digest per filing. Median time to first-ready across filings was 3.651 s sequential, 3.621 s parallel and 0.055 s reopened. Most filings have little OCR work. Five Below, with 82 OCR pages, took 330.326 s sequential and 85.494 s parallel (3.86×), then 0.050 s reopened. CPU time shifted into the children (329.77 s total child CPU). Peak RSS was 124 MB for the parallel parent and 143 MB for its largest child. These per-process maxima cannot establish simultaneous total memory. [Frozen ingestion measurements](../experiments/frozen/consolidation_offline_v1/README.md)

On December 2 the browser demo accepted the independent five-page Harbor Works fixture in 0.41 s. Visual indexing initially exhausted the shared GPU allocation. Keyword fallback remained available. With the GPU free, the index took 10.69 s. The first visual query completed in 2.38 s and subsequent browser turns took about 0.82–0.89 s. These observations include local retrieval and a scripted offline reader. For actual paid latency, the historical v1.3.0 fiscal run gave median/p95 of 2.03/4.18 s for B1 and 5.40/17.5 s for the agent. The runs have different documents and measurement boundaries. [Fiscal evaluation](../experiments/frozen/fiscal_dev_v1/README.md) · [Current demo checks](history/FINALIZATION.md)
