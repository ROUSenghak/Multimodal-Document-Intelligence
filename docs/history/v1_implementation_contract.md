# VisualDoc AI v1.0: implementation contract

The approved scope on November 27, 2026 followed the [data review](financial_application_assessment.md).
See the [encoder comparisons](../PROGRESS.md) and [deviations](../../experiments/specs/fin_eval_v1_deviations.md)
for changes between the initial design and the financial evaluation.

**Product:** a human-supervised assistant for financial documents.
- Input: one English PDF of at most 200 pages. It may be digital, legible scanned or mixed.
- Tasks:
  - retrieve evidence;
  - answer questions with citations, or abstain explicitly;
  - extract numerical operands;
  - do basic deterministic calculations.
- Every answer shows its pages, quotes, formula and execution trace.
- It does not make decisions. It is not an E11 experiment.

## 1. Reused unchanged

| Component | Module | Notes |
|---|---|---|
| B1 retrieve, read, verify | `pipeline.answer_question_b1` | **Default mode.** The five pinned modules are not edited: `tests/test_b1.py` checks their hashes |
| PDF validation, native text, Tesseract OCR below 30 words, 768-px rendering | `documents` | `extract_text` uses `page_text` exactly; the agent sees the same page images as B1 |
| BM25 | `retrieval.BM25Index` | Fallback for B1, and for `search_pages` when no query encoder is available |
| ColQwen2 MaxSim, page and query store | `retrieval.CachedVisualIndex`, `visual_index` | Index building gains a device option (below) |
| Reader `gpt-6-luna`, strict B1 schema, cost model | `answering` (`LUNA_PROFILE`, `B1_SCHEMA`, `parse_profiled_reply`) | The agent's `finish` uses B1's schema, plus a nullable `calculation_id` |
| Quote matching, numeric canonicalisation | `citations` (`quote_match_score`, `_canonical_numbers`, `check_citations`, `check_grounding`) | Reused for operand provenance |
| Budgets, reply cache, run log, cost ceilings, pool guard, web security model | `pipeline`, `app`, `web` | The agent runs under the same per-request and session ceilings |
| E10 loop design | `notebooks/10_agentic_reader.ipynb` | Warm start with B1's top 4, one tool per call, repeat and invalid-call handling, forced finish, byte-based prompt bound. Ported, not imported |

## 2. Changes

| Change | Where | Contract |
|---|---|---|
| Encoder device | `visual_index.ColQwen2Encoder`, `app` CLI `--device` | `auto` picks MPS if available, otherwise CPU. CUDA would need torch 2.14 and is refused by the identity check; that GPU is blocked (§3). The device is recorded in each index's metadata |
| Region zoom and text tools | new `src/visualdoc/tools.py` | See below |
| Calculator and metric registry | new `src/visualdoc/calculator.py` | See below |
| Bounded agent | new `src/visualdoc/agent.py` | See below |
| Agent mode, indexing jobs, traces | `app.py` (`B1App.ask_agent`, background indexing), `web.py` (mode selector, index button and progress, trace, operands, formula, zoom crops) | B1 stays the default; the agent is opt-in and labelled experimental |
| Financial evaluation | `notebooks/11_financial_evaluation.ipynb`, `experiments/specs/fin_eval_v1.json` | Samples frozen before any system output; paid modes gated |

### `zoom_region(page, box)`
- **Input.** `box` = [x0, y0, x1, y1], normalised to 0–1 on the page image the reader saw.
  - Each side must be at least 0.05 long.
  - The box is clamped to the page.
- **Rendering.** The crop is rendered **from the PDF**, not upscaled from the 768-px image. Its long side is at most 1,536 px, and the zoom factor at most 4× the page render.
- **Output.** A PNG, its pixel size, the effective dpi and its SHA-256.
- **Limits.** At most 4 per episode. Each zoom's image tokens count against the cost bound.

### `extract_text(page)`
- **Output.** The page text under the frozen policy:
  - the native text layer;
  - Tesseract OCR when the native layer has fewer than 30 words, labelled as possibly erroneous.
- It returns at most 6,000 characters, with a truncation note, and gives the source (native or OCR) and the word count.
- **Limits.** One page per call, at most 4 calls per episode.

### `calculate(operands, expression | metric)`
- **Operands.** At most 8. Each has:
  - `id`, `label`;
  - `value`, as printed;
  - `unit` (currency code, `shares`, `count`, `percent`, `ratio` or `days`);
  - `scale` (`units`, `thousands`, `millions` or `billions`);
  - `period`, `page` and `quote`.
- **Before any arithmetic**, each check must pass; otherwise the call is refused with its reasons:
  - **Provenance:**
    - the page has been seen in the episode (read, or zoomed);
    - the quote matches the page text (score ≥ 0.9);
    - the value occurs as a number in the page text (native or OCR).
    - Parenthesised negatives are accepted when the value is negative.
  - **Units and currencies:**
    - `+` and `−` need the same unit and currency;
    - mixed currencies are always refused;
    - a currency divided by the same currency gives a ratio.
  - **Scales:** each value is converted exactly with `Decimal`.
  - **Periods** (amended 2026-11-30, deviation D1 of `fin_eval_v1`):
    - a free expression over one period runs as is;
    - a free expression that mixes periods (e.g. an average of two year-end balances over a year's flow, as in days payable outstanding) runs only when every operand's period names its 4-digit year. Its result is flagged with each operand's period, so the user can check the alignment against the definition;
    - registry metrics declare their period roles (current, prior), which are enforced.
- **Expression mode.**
  - The expression is parsed by `ast` with a whitelist: `+ − × ÷`, unary minus, parentheses, operand ids and numeric literals (flagged).
  - Limits: at most 200 characters and depth 10.
  - There is no `eval`, no call, no attribute access, no power operator and no comparison.
  - Division by zero is refused.
  - The result is labelled "formula supplied by the model: definition not validated".
- **Metric mode.** A named registry entry fixes:
  - the formula;
  - the role and unit of each operand;
  - the period relation;
  - a short definition and convention, shown to the user (e.g. "ending balance, not average").
- **Output.**
  - status (`ok` or `refused`);
  - the result as a `Decimal` string, with its unit and scale;
  - the formula, with values substituted;
  - each check and its outcome;
  - a `calculation_id`.

### Agent
- **Tools:** `search_pages`, `read_pages`, `extract_text`, `zoom_region`, `calculate` and `finish`. The model chooses one tool per call (`tool_choice: required`, `parallel_tool_calls: false`).
- **Warm start:** B1's exact top 4 pages, as in E10.
- **State:**
  - pages seen, in order;
  - queries searched;
  - texts extracted;
  - zooms;
  - calculations, by id;
  - steps (the trace);
  - calls;
  - cost: upper bound and observed;
  - elapsed time.
- **Limits:**
  - 8 model calls; the 8th is a forced `finish`;
  - 12 distinct page images, the warm start included; 4 per read;
  - 4 zooms, 4 text extractions and 4 calculations;
  - 8 search results per query, and no repeated query;
  - a per-episode cost cap of $0.03, checked before every call with a byte-based bound that never undercounts (E10);
  - the app's per-request and session ceilings;
  - 300 s of wall-clock time, after which the next call forces `finish`.
- **Errors.** An invalid argument, unknown tool, repeated search, non-existent page or exhausted budget costs one step and is explained to the model.
- **`finish` is rejected, and the model may retry, if:**
  - it cites a page it has not seen;
  - its `calculation_id` is unknown or refused;
  - a numeric answer differs from the calculator result beyond the answer's own precision;
  - its cited pages omit an operand's page.
- **On the forced call,** the reply is kept and the error is shown.
- **Termination:**
  - a valid `finish`;
  - an invalid forced `finish` (an error result);
  - an API error, after which the trace is kept and the app falls back to B1, labelled, if the budget allows.
- **Offline:** a scripted placeholder reader runs the loop and is labelled **OFFLINE PLACEHOLDER**. Its output is never a result.

## 3. Dependencies and blockers

- **No new Python dependency.** The new code uses PyMuPDF, NumPy and the standard library. torch and transformers are used only for encoding, as now.
- **GPU blocked.**
  - The A100's driver (565) cannot run the pinned torch 2.15.0, which needs CUDA 13.
  - The CUDA 12 environment (`.venv-cu126`, torch 2.14.0) fails the encoder identity check by design.
  - **Deployment indexes on the CPU:** 8 cores (the cgroup quota), at the speed measured in `docs/PROGRESS.md`.
  - A GPU requires a newer driver or an approved new encoder condition.
  - **Measured 2026-11-27:**
    - CPU: about 115 s per page.
    - A100 MIG slice, torch 2.14: about 0.7 s per page, but its parity gate against E5 **failed**: top-4 set equal for 81/118 questions, recall@4 0.736 vs 0.726.
    - The opt-in condition `cuda-torch2.14` is implemented and recorded, and is not a validated substitute (`docs/PROGRESS.md`).
- **Paid API.** Live answers, agent runs and the evaluation need `OPENAI_API_KEY` and the owner's approval for each paid run.
- **Downloads.** The FinanceBench PDFs (≤ 0.71 GB) and the TAT-DQA dev and test documents (330 MB) need approval.
- **Scanned acceptance set.** Genuinely scanned financial pages require the owner: a print-and-scan of selected pages, or a public source of scanned filings with checked reuse terms.
- **Environment.** `OPENAI_BASE_URL` is empty on the Datalab, so the app uses the official endpoint, as notebook 10 did. One test fails permanently on x86 (bdf54dxa p.11 OCR); it is documented.

## 4. Acceptance criteria

**Offline:** these are verified by `pytest`.
1. **Unseen PDF, end to end.** Upload a PDF that is in no benchmark, index it with the real encoder on the CPU, retrieve evidence visually, run B1 and the agent (placeholder readers), and display the answer with pages, quotes and trace. This is done in the browser and through the JSON API.
2. **Calculator.** Correct on a table of cases, including exact `Decimal` results, scales, negatives, percentages and rounding. It refuses:
   - every forbidden construct;
   - unit and currency mismatches;
   - mixed periods in free expressions unless every operand's period names its year (deviation D1);
   - unseen pages, quotes not on the page and values not in the quote's page;
   - division by zero.
3. **Zoom.** The crop is rendered from the PDF, at a higher effective dpi than the page image, with the right region, size limits and clamping. Invalid boxes are refused.
4. **Agent.** Scripted-model tests cover:
   - each tool;
   - every limit and the forced finish;
   - every invalid-call path;
   - the `finish` validation rules;
   - the cost bound never below the (fake) billed cost;
   - API failure, followed by the B1 fallback;
   - the trace's completeness.
5. **Scanned pages.** `extract_text` returns OCR text, zoom works on image-only pages, and calculator provenance uses OCR text. This was originally tested on the [local sample letter](../../data/documents/README.md), and on a scanned financial page once the owner supplies one.
6. **Regressions.** The full `pytest` suite passes, except the documented x86 OCR test. The B1 module hashes and every frozen reference are unchanged.

**Paid:** each step needs approval before it runs.
7. **Live smoke.** 3 B1 and 3 agent questions on development documents. Every reply is schema-valid and every cost is within its bound.
8. **Financial evaluation** (§5): run once, reported whatever the result.

## 5. Evaluation plan

The protocol is frozen in `experiments/specs/fin_eval_v1.json` before any system output is computed.

- **Data:**
  - **FinanceBench open sample.** The 10 questions on the 6 MMLongBench-Doc pool 10-Ks are excluded, leaving 140 questions on 78 documents. Only questions whose document has at most 200 pages are eligible; the cap is applied after download, by page count only.
  - **TAT-DQA test.** A seeded sample, for operand extraction and arithmetic, with gold `derivation` and `scale`.
  - **Scanned acceptance set,** if the owner supplies it.
  - All samples are frozen from metadata, with seeds and hashes recorded.
- **Component checks** (development parts only):
  - the offline calculator tests above;
  - one small paid check: 3 agent episodes on development documents.
- **One bounded evaluation:** B1 vs agent in the same session, on the frozen samples. 2 agent replicates; B1 once, since its drift was measured in E8–E10.
- **Metrics:**
  - evidence recall of the pages seen;
  - answer accuracy, with the scorer frozen in the spec;
  - operand accuracy (value and scale, against TAT-DQA gold);
  - arithmetic correctness (calculator result vs a recomputation from the gold operands);
  - incorrect-answer and abstention rates;
  - fixed and broken questions vs B1;
  - citation validity and evidence correctness (cited ∩ annotated pages);
  - tool use, latency and cost.
- **Statistics:**
  - paired contrasts, with company-cluster bootstrap intervals for FinanceBench (10,000 draws) and document-cluster intervals for TAT-DQA;
  - sign-flip tests;
  - no verdict on underpowered contrasts: estimates and intervals are reported as they are.
- **Ceiling and stops:**
  - the budget ceiling is proposed with the frozen protocol;
  - the run stops at the ceiling, or after 3 consecutive API failures;
  - **no reruns because of results.**

**Do not confuse:**
- a valid citation with a correct answer;
- correct arithmetic with a correct financial interpretation;
- the calculator's `ok` with a correct metric definition.

## 6. Stop conditions for v1.0

- **v1.0 is done when** every item of the brief's definition of done holds.
- **If the agent does not beat B1** in the evaluation, it stays an optional experimental mode. The result is reported; there is no redesign cycle.
- **If the scanned set is unavailable,** scanned support is limited to what the tests show, and is declared as untested at scale.
- **Out of scope:** the deferred items of the brief (other OCR engines, layout models, table models, fine-tuning, multi-agent systems, multi-document questions) and any new model comparison.
