# fin_eval_v1: deviations from the frozen protocol

The protocol `experiments/specs/fin_eval_v1.json` was frozen on 2026-11-27 (commit `21774cc`, spec SHA-256 `b344772f…`). Each deviation below is recorded and committed **before any result it could affect**. The full run has not started at the time of writing. Every piece of evidence behind these deviations comes from the development smoke run. No test question, test answer or test output was read.

The smoke run is `experiments/runs/fin_eval/smoke_20261127T174613Z_a98eb358/`:
- 6 development questions: 3 FinanceBench on `AMAZON_2017_10K` and `COSTCO_2021_10K`, and 3 TAT-DQA dev;
- arms B1 and AGa;
- 26 calls, $0.042887 charged.

Its review is in `docs/PROGRESS.md` (2026-11-30).

## D1: the calculator accepts cross-period free expressions when every operand names its year (code)

- **Decided by** the owner on 2026-11-30, after the smoke review.
- **Evidence (development question `financebench_id_06655`, Amazon FY2017 DPO).**
  - The agent quoted all five operands correctly.
  - The question gives its own formula: 365 × average accounts payable / (cost of sales + change in inventory), which yields the reference answer 93.86.
  - The calculator refused all four attempts:
    - three were free expressions, refused by the rule "a free expression needs one common period";
    - the fourth used the registry metric `days_payable_outstanding`, whose convention (ending AP over cost of sales) cannot express the question's definition.
  - The agent ran out of calls and abstained.
- **The rule was blocking legitimate calculations.** A result cannot feed another calculation, so every definition that combines average balances with a period flow was impossible. Examples: DPO, DSO, inventory turnover and return on average assets.
- **Change** (`src/visualdoc/calculator.py`, check 4):
  - a free expression over one period runs as before;
  - a free expression that mixes periods runs only when every operand it uses has a period label containing a 4-digit year (e.g. `FY2017`, `2017-12-31`, `March 31, 2019`). Otherwise it is refused, and the reason names the operands with no year;
  - a successful cross-period result carries a flag that lists each operand's period, besides the existing "formula supplied by the model" flag.
- **Unchanged:**
  - every provenance check: page seen, quote on the page, value in the quote, value at the quote, and sign;
  - unit, currency and scale checks, and dimensional analysis;
  - the expression whitelist;
  - the registry and its period roles;
  - the agent prompt (`v1-agent-1`), tools, limits and every other module.
- **Code fingerprint** (`code_sha256["src/visualdoc/calculator.py"]`):
  - before: `8d72003d0fae016d98d5e4953d38108690afded142bcc654c037a27ce33c9706`;
  - after: `f51477a2fa76fb2d49b362a8f943f6b67e69e798e308913684da943bb90e8435`.

  The other ten application modules are byte-identical to the frozen fingerprints.
- **Tests** (`tests/test_calculator.py`): 11 more tests than before.
  - A regression test reproduces the smoke episode's operands exactly as sent and expects 93.86, including the period labels of calls 5 and 6.
  - A cross-year growth rate is computed.
  - A one-period expression carries no period flag.
  - Six period labels without a year are refused.
  - Cross-period expressions still fail every provenance, currency, unit and scale check, and an empty period is still refused.
  - The registry DPO keeps its ending-balance convention.
  - Full suite in `.venv`: 363 pass, plus 1 known x86 OCR failure (`bdf54dxa.pdf` p.11), unrelated.
- **Replay check.** Every `calculate` call of the smoke run was re-run against the real page text with the new code:
  - the three DPO attempts give 93.86;
  - the misquoted operands (block 3, call 3) and the wrong metric roles (block 2, call 7) are still refused;
  - the two calculations that already succeeded give identical results.

## D2: the session ceiling rises from $5.00 to $8.00 (budget)

- **Decided by** the owner on 2026-11-30.
- **Reason.** The ceiling is enforced on the **charged upper bound** of each call, not on the observed cost.
  - From the smoke's per-episode charges, the full run (108 FinanceBench + 300 TAT-DQA questions; B1, AGa, AGb) projects to about $4.0 charged.
  - With every FinanceBench agent episode at the smoke's maximum, it projects to $5.46.
  - The $5.00 ceiling could therefore stop the run partway, at the ceiling or at the 25 % projection check, and the protocol forbids a rerun.
  - The projected observed cost is about $1.1.
- **Unchanged:**
  - the per-episode cap ($0.03) and the per-request ceiling;
  - the stop rules: refuse the call that could cross the ceiling, stop after 3 consecutive API failures, and stop after 25 % of blocks if the projected spend exceeds the ceiling, now $8.00;
  - no rerun because of results.

## D3: the evaluation cell of notebook 11 is written (analysis code)

- **Status at the freeze.** The frozen spec defined the scorer S-F, the metrics and the statistics, and notebook 11 defined and tested their functions (§4–§5). The cell that applies them to a run was a stub.
- **What was written** (2026-11-30). The cell applies the frozen functions unchanged:
  - `score_numeric`, `score_tat` and `blind_item`;
  - `evidence_recall` and `evidence_correct`;
  - `operand_accuracy` and `recompute`;
  - `cluster_bootstrap`, `sign_flip_p` and `paired_contrast`.
- **What it adds:**
  - **The episode definition.** It is the answer the application shows. When the agent stopped on an API error, that is B1's labelled fallback answer. An episode with no answer (an API or schema error) is scored `error`, counted as not correct.
  - **The blind owner queue.** File `<run>/owner_queue.csv`: no arm, seeded order. It holds FinanceBench text references and several-number replies, as the frozen rule says. Labels are read from `<run>/owner_labels.csv`. Accuracy is reported as a point estimate (excluding unlabelled and `unsure` items), with lower and upper bounds.
  - **Descriptive failure categories,** not in the spec's metric list:
    - FinanceBench: `{wrong|abstained}_{evidence_not_seen|evidence_partly_seen|evidence_seen}`, from the annotated pages and the pages seen;
    - TAT-DQA: `wrong_span`, `wrong_multi-span`, `wrong_operands`, `wrong_interpretation` (operands match the gold derivation and the arithmetic recomputes, but the answer is wrong), `wrong_<type>_no_calculator` and `abstained`;
    - both: `api_or_schema_error` and `awaiting_owner_label`.

    They describe results; they decide nothing.
  - **Replicate agreement** (AGa = AGb), beside the spec's contrasts: AG mean − B1 (primary), AGa − B1 and AGb − B1, per dataset.
  - **Arithmetic correctness:** independent recomputation of each `ok` calculation's substituted formula, with unit words dropped and the result's scale applied.
- **Validation:** the development smoke run, plus synthetic records derived from it, written to a git-ignored run directory and then deleted. The synthetic records cover:
  - an AGb replicate;
  - an API error;
  - a B1 fallback;
  - a several-number reply sent to the owner queue, then labelled.

  The smoke scores equal an independent scratch scoring: B1 3/6 and AGa 4/6. Two bugs were found and fixed before the freeze:
  - a pivot that crossed items with clusters;
  - the owner queue dropping items once they were labelled.
- **Not changed:** the scorer, the samples, the block order, the arms and the statistics' seeds and draws.

## D4: FinanceBench blind labels assigned by Claude, not the owner (after the run)

- **Decided by** the owner on 2026-11-30, after the full run: "can you label them for me".
- **Change.** The frozen scoring rule names the owner as the blind labeller of the 138 queue items. Claude labelled them instead.
- **How the labels were made:**
  - a rubric was written before the queue was read, and its clarifications before any label;
  - the queue shows no arm, and the item-to-arm mapping was not opened while labelling;
  - seven disputed items were checked against the source filings;
  - every label has a one-line reason.
- **Unchanged:**
  - the scorer, the queue and its blind design;
  - the evaluation cell;
  - the statistics;
  - the frozen run package `experiments/frozen/fin_eval_v1/`.
- **Result:** 87 correct, 47 wrong, 4 unsure. The labelled tables and a sensitivity analysis on the bare-figure rule are in `experiments/frozen/fin_eval_v1_labels/`.
- **Limitation.** The labeller also built the system. The owner may review or replace any label; the tables are then recomputed by the same cell.

## Environment note (not a deviation)

The Datalab removes kernels registered outside the persistent volume when the service restarts. The run kernel `visualdoc-cu126` (`.venv-cu126`, torch 2.14.0+cu126, the approved encoder condition) is re-registered before the full run, with `PYTHONPATH=src`. Its Python environment is unchanged.
