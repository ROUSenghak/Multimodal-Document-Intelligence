# fin_eval_v1: VisualDoc AI v1.0 financial evaluation (test data)

This package is the immutable record of the v1.0 financial evaluation. It contains:
- the full run (1,224 episodes) and the development smoke run;
- the evaluation tables as computed before any owner label;
- the blind owner queue;
- the B1 reply cache;
- the executed notebooks and the launcher logs;
- an independent audit.

**Population.**
- 108 eligible FinanceBench questions, from the open sample minus pool-overlap, smoke and page-cap exclusions.
- 300 stratified TAT-DQA test questions.
- 408 blocks in total, each run under three arms: **B1**, **AGa** and **AGb**.

The protocol was frozen at commit `21774cc` and amended by D1–D3 at commit `596e8d4`, before the run. Test questions were not read before the run, and nothing was tuned on them.

## Design

- **B1** is `B1App.ask`: ColQwen2 top-4 pages and one `gpt-6-luna` read with strict JSON citations.
- **AGa** and **AGb** are `B1App.ask_agent`, two independent replicates.
  - They start from B1's exact top-4 pages.
  - Tools: `search_pages`, `read_pages`, `extract_text`, `zoom_region`, `calculate` and `finish`.
  - Limits: ≤ 8 calls and a $0.03 charged cap per episode.
- **Both modes** use the same reader, temperature 0, images, index and documents.
- **Run order.** Arms run in a seeded order inside seeded blocks, all in one session.
- **Scoring: S-F.**
  - Numbers are scored at the reference's displayed precision.
  - TAT-DQA text answers use normalised exact match.
  - FinanceBench text references and several-number replies go to a blind owner queue.
- **Statistics.**
  - Company-cluster bootstrap for FinanceBench, document-cluster bootstrap for TAT-DQA: 10,000 draws, percentile 95 %.
  - Two-sided sign-flip test: 100,000 draws.
  - Primary contrast: AG (the mean of AGa and AGb) − B1, per dataset.
  - No verdict rule was pre-registered.

## Run

- **Window.** 2026-11-30, 13:40:55–17:39:52 UTC.
- **Volume.** 1,224 episodes, all `ok`, and 2,739 API calls, all served by `gpt-6-luna`. There were no retries, no cache hits and no stop-rule events.
- **Spend.** $4.527 charged (upper bound; ceiling $8.00) and **$1.177 observed** at list price.
- **Audit.** `AUDIT.json` passes 31/31 checks. They cover:
  - the spec and code fingerprints;
  - the executed order, which equals the seeded plan;
  - warm-start identity;
  - the call and cap limits;
  - model identity;
  - the cost sums, reconciled three ways;
  - table consistency;
  - an independent recomputation of the TAT-DQA contrast.

## Results (before owner labels)

### TAT-DQA (300 questions, complete)

| | B1 | AGa | AGb |
|---|---:|---:|---:|
| accuracy [95 % CI] | 46.7 % [40.8, 52.6] | 57.7 % [51.9, 63.5] | **60.0 %** [54.1, 65.8] |
| wrong / abstained / error | 128 / 26 / 6 | 94 / 33 / 0 | 89 / 31 / 0 |
| operand accuracy (arithmetic items) | — | 0.884 | 0.885 |
| citation and schema validity | 0.980 | 0.997 | 1.000 |

| Contrast | Δ [95 % CI] | sign-flip p | fixed / broken |
|---|---:|---:|---:|
| **AG − B1 (primary)** | **+12.2 pts** [+6.6, +17.6] | 6e-5 | 53 / 16 (both replicates) |
| AGa − B1 | +11.0 [+5.2, +16.7] | 4e-4 | 55 / 22 |
| AGb − B1 | +13.3 [+7.8, +18.8] | 2e-5 | 58 / 18 |

AGa and AGb agree on 95.0 % of the questions.

### FinanceBench (108 questions; 138 blind items await owner labels)

| | B1 | AGa | AGb |
|---|---:|---:|---:|
| correct / wrong / abstained / pending | 4 / 10 / 47 / 47 | 17 / 7 / 16 / 68 | 17 / 11 / 13 / 67 |
| accuracy bounds (pending all wrong … all correct) | 3.7 % … 47.2 % | 15.7 % … 78.7 % | 15.7 % … 77.8 % |
| point estimate on resolved items | 6.6 % (61) | 42.5 % (40) | 41.5 % (41) |
| evidence recall of pages seen | 0.452 | **0.832** | **0.832** |
| evidence correct (cited ∩ annotated) | 0.705 | 0.750 | 0.758 |

- **The FinanceBench contrast is provisional:** AG − B1 = +33.3 pts [+21.6, +46.3], p = 3e-4, with 11 questions fixed and 0 broken.
  - It covers only the 39 questions resolved in all three arms.
  - Abstentions resolve without a label, so B1 is over-represented by its abstentions in this subset.
  - The comparison becomes valid once the owner labels the queue.
- **B1's main failure is retrieval.** 41 of its 47 abstentions had no annotated evidence page among the 4 pages read. The agent's search raised evidence recall from 0.45 to 0.83.
- **The two equal recall values are a coincidence.** AGa and AGb differ on 7 items, and the differences cancel exactly.

### Failure categories (descriptive)

| | B1 | AGa | AGb |
|---|---:|---:|---:|
| TAT-DQA: wrong arithmetic, no calculator | **66** | 8 | 9 |
| TAT-DQA: wrong span | 47 | 58 | 56 |
| TAT-DQA: wrong multi-span | 11 | 11 | 10 |
| TAT-DQA: wrong interpretation (right operands, right arithmetic) | 0 | 9 | 6 |
| TAT-DQA: wrong operands | 0 | 5 | 5 |
| TAT-DQA: wrong count, no calculator | 4 | 3 | 3 |
| TAT-DQA: abstained | 26 | 33 | 31 |
| TAT-DQA: API/schema error | 6 | 0 | 0 |
| FinanceBench: abstained, evidence not seen | **41** | 3 | 2 |
| FinanceBench: abstained, evidence seen or partly seen | 6 | 13 | 11 |
| FinanceBench: wrong (evidence seen / partly / not seen) | 8 / 1 / 1 | 6 / 1 / 0 | 9 / 1 / 1 |

### Tool use, latency, cost

| | FB B1 | FB AGa | FB AGb | TAT B1 | TAT AGa | TAT AGb |
|---|---:|---:|---:|---:|---:|---:|
| calls / pages seen per question | 1 / 4 | 4.06 / 6.75 | 4.12 / 6.76 | 1 / 1.14 | 2.42 / 1.14 | 2.41 / 1.14 |
| search / read / text / zoom / calculate per question | — | 0.98 / 0.95 / 0.16 / 0.04 / 0.82 | 0.98 / 1.03 / 0.17 / 0.06 / 0.78 | — | 0.09 / 0.19 / 0.17 / 0.10 / 0.81 | 0.08 / 0.21 / 0.17 / 0.09 / 0.81 |
| calculations ok / refused / used in the answer | — | 38 / 51 / 32 | 38 / 46 / 32 | — | 93 / 150 / 89 | 97 / 147 / 93 |
| forced finish | — | 17 | 14 | — | 8 | 10 |
| latency p50 / p90 / max (s) | 11.0 / 15.8 / 185 | 15.7 / 30.0 / 46 | 16.1 / 28.2 / 44 | 2.2 / 4.7 / 50 | 3.6 / 14.2 / 536 | 3.6 / 15.4 / 3,146 |
| observed $ per question | 0.00044 | 0.00286 | 0.00289 | 0.00017 | 0.00077 | 0.00076 |
| charged $ (arm total) | 0.088 | 0.936 | 0.951 | 0.161 | 1.196 | 1.195 |

**Arithmetic correctness.** Every successful calculation was recomputed independently, and all agree: 131/131 (AGa) and 135/135 (AGb).

## Product findings (recorded, not fixed: the protocol forbids changes after the freeze)

1. **Long dot-leader quotes.** On a few TAT-DQA pages with dotted tables of contents, the reader copies long runs of dots.
   - **B1:** 6 replies hit the 800-token limit and fail the schema.
   - **Agent:** the pinned fuzzy quote matcher (`citations.quote_match_score`) spends minutes on a quote of about 1,900 characters. That produced the 3,146 s and 536 s episodes.
   - **Candidate fix for v1.0.1:** cap the quote length, or skip fuzzy matching beyond a length.
2. **Calculator refusals are frequent:** 394 of 660 calls (60 %).
   - The first failing check is mostly a provenance check: quote not found on the page (212) or value not at the quote (110). Then come the calculation form (30) and metric roles (20).
   - 67 agent episodes never got a calculation accepted. The refusal messages already tell the agent how to fix the call. Whether the strictness costs accuracy is open: wrong-arithmetic errors fell from 66 to 8–9 regardless.
3. **The agent makes more span errors on TAT-DQA** (58/56 vs 47) and more abstentions (33/31 vs 26). These are the main sources of its 16 questions broken in both replicates.

## Reporting gaps

- **TAT-DQA "official-style EM with scale"** is named as a secondary metric in the spec's scoring section, but neither the frozen notebook nor the D3 evaluation cell implements it. It is not reported. Adding it now would be post-hoc analysis code: possible as a labelled addition, not done here.
- **No scanned acceptance set was supplied,** so there is no scanned-document result.
- **FinanceBench accuracy needs the owner's blind labels.** The labelling procedure:
  1. Fill `label` (`correct` / `wrong` / `unsure`) in a copy of the queue saved as `experiments/runs/fin_eval/full_20261130T134107Z_6559626c/owner_labels.csv`.
  2. Rerun the evaluation cell offline: `VISUALDOC_FIN_MODE=offline VISUALDOC_FIN_EVAL_RUN=full_20261130T134107Z_6559626c`.
  3. Freeze the labelled tables beside this package. This package stays unchanged.

## Files

| Path | Content |
|---|---|
| `full_20261130T134107Z_6559626c/items.jsonl` | every episode's full record (answer, citations, trace, calculations, costs) |
| `full_…/settings.json` | the seeded block plan and the run's spec hash |
| `full_…/calls.jsonl` | the per-call API log rows of this run (attempts, agent calls, B1 answers) |
| `full_…/eval/` | the evaluation tables before labels (`episodes`, `summary_by_arm`, `paired_contrasts`, `failure_categories`, `totals`) |
| `full_…/owner_queue_unlabelled.csv` | 138 blind items (no arm) |
| `smoke_20261127T174613Z_a98eb358/` | the development smoke run and its evaluation |
| `cache/` | the B1 reply cache, and hashes of the zoom crops (the crops stay git-ignored) |
| `executed/` | notebook 11 as executed for the run and for the evaluation |
| `logs/` | the pipeline log, launcher scripts and nbconvert logs |
| `audit/audit_fin_eval.py`, `AUDIT.json` | independent audit, 31/31 |
| `PROVENANCE.json`, `SHA256SUMS` | identity and checksums |
