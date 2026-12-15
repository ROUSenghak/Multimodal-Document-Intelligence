# Financial document intelligence: assessment and implementation proposal

**Status:** proposal, not approved. Nothing in it has been built, downloaded at scale or paid for.
**Written:** 2026-11-27, after E10 and the S-v2 labels (commit `78296de`).
**Scope of the request:** move VisualDoc AI from general document QA to a financial document application (annual reports, 10-Ks, financial statements; digital, scanned and mixed PDFs), with QA, evidence retrieval, structured extraction, deterministic calculation and bounded agentic workflows.

Every number below comes from a frozen package, from the public metadata of a dataset, or is marked as an estimate. Section 0 gives the conclusions. The other sections hold the evidence behind them.

---

## 0. Conclusions

1. **The pivot is feasible, but the project's evidence does not show that B1 is good at finance.** Financial reports were B1's **weakest** held-out document type. B1 answered 0.338 of 77 questions, against 0.427 overall. On these reports, visual retrieval's advantage over OCR + BM25 almost disappears: +0.026, against +0.119 overall. These are descriptive subgroup figures from the frozen final evaluation, on 9 documents.
2. **E10's agent gained nothing on the two development 10-Ks.** It scored 11/31 in both replicates, the same as B1s, with 2 fixed and 2 broken questions in each. This is despite evidence recall of the pages seen rising from 0.548 to 0.73. All of E10's +8 net questions came from non-financial documents.
3. **The financial bottleneck is not mainly retrieval.** It is choosing the right line items, following the metric's definition and computing correctly. Of B1's 20 wrong answers on those 31 questions:
   - 11 were abstentions where the evidence was missing;
   - 9 were wrong values read from pages that held at least part of the evidence: 5 used the wrong definition of a line item (what counts as "debt" or "equity"), 3 had a scale, sign or ratio error, and 1 gave an incomplete list.

   When the agent found the missing pages, it turned 10 of the 11 abstentions into answers, but only 2 of them were correct. The other 8 were **confidently wrong numbers**, mostly ratios computed under a different convention (average or ending balances, which items count as debt).
4. **So the work must target calculation and metric definitions, not more search.** Concretely:
   - the reader names its operands, with a page and a quote for each;
   - Python does the arithmetic;
   - a small, explicit metric registry fixes the conventions;
   - wrong numbers are treated as worse than abstentions.

   E7 is a warning here: its calculator, bundled with three other changes, helped only one question, and 14 of 19 requested calculations were malformed. The calculator must therefore be tested alone, on its own data.
5. **B1 stays the validated baseline, unchanged.** The financial system is **B1-F**: B1 plus financial intake (longer documents, printed page labels, scanned-page profiling). Its retrieval and reading are byte-for-byte B1's. Each addition (calculation contract, escalation agent, extraction) is a separate, pre-registered decision. Each is dropped if it fails its rule. E10's frozen `regression` verdict means an agent cannot be the default without new evidence.
6. **Data.**
   - FinanceBench's open sample (150 questions) is the right long-document benchmark, but it **overlaps the consumed MMLongBench-Doc test pool**. All 8 MMLongBench-Doc 10-Ks are FinanceBench documents. 10 FinanceBench questions sit on 6 pool documents, and one of them is a near-verbatim copy of a pool question. These must be excluded, which leaves 140 questions on 78 documents from 31 companies.
   - TAT-DQA (CC BY 4.0) is right for reading and arithmetic, not for retrieval: its documents have at most 3 pages.
   - Neither benchmark gives a trustworthy set of genuinely scanned financial documents. That set has to be built (§3).
7. **The statistical power is low, and this must be said up front.** A held-out FinanceBench split of about 100 questions gives intervals of roughly ±0.10. The final evaluation can confirm large effects and estimate accuracy. It cannot rank small improvements. This is a reason to stop experimenting early, not to collect more favourable samples.
8. **Cost.**
   - API: about **$3–5** in total, with a **$10** ceiling proposed.
   - Compute: A100 indexing of about 10,000–15,000 pages, a few hours (estimate; measured in Stage 0).
   - Effort: about **25–30 developer-days**, plus **10–15 owner hours** of annotation and blind labelling, within a **6-week time box**.

**Recommendation:** go ahead with the pivot, but as an application project with a fixed end:
- one baseline measurement;
- at most two component decisions (calculation, then escalation);
- one scanned-document validation;
- engineering;
- one frozen financial evaluation.

If neither component passes its rule, ship B1-F with traces and the documented limits. Do not open a new research cycle.

---

## 1. What carries over to the financial domain

### 1.1 Components

| Component | Status for finance | Evidence and caveat |
|---|---|---|
| Five pinned B1 modules (`documents`, `retrieval`, `answering`, `citations`, `pipeline`) | **Reuse unchanged** | They define B1; parity tests protect them. Financial behaviour is added around them, never inside |
| Page images at 768 px, image-only reading (E1, E3) | Reuse; **check on dense tables** | Validated on mixed documents. 10-K statements are dense, small-font tables. Whether 768 px is enough there is unknown. The held-out Table subgroup is 0.367, below the overall 0.427. Stage 0 records reading errors attributable to legibility; changing the resolution is *not* planned (it would be a new model comparison) |
| ColQwen2 retrieval, BM25 fallback (E5, E6, final C2) | Reuse | Confirmed overall, but only +0.026 on held-out financial reports. On text-dense 10-Ks, BM25 is nearly as good, so a BM25 fallback when no GPU index exists costs little *for finance*. That is a useful operating fact, not a reason to compare retrievers again |
| Reader `gpt-6-luna`, contract b1, strict schema, abstention (E8) | Reuse | No other reader is compared. The alias is unpinnable: record the served model per call, as now |
| Citation check, quote and numeric grounding (`citations.py`) | Reuse, with a **new role** | E8 found grounding a poor correctness signal *for answers*. For **operands** (a number quoted from a page), numeric grounding is a direct check that the number exists on that page. That is a different and more appropriate use |
| `Budget`, cost guards, reply caches, run log (`pipeline`, `app`) | Reuse | Become the execution trace of the workflows |
| Visual index store, encoder identity checks (`visual_index`) | Reuse with **one change** | The identity check pins torch 2.15.0, which cannot use the Datalab GPU (driver 565). A financial index needs a *declared* second encoder condition (torch 2.14 + CUDA, x86 renders), recorded in every index (§6) |
| CLI and local web page (`app`, `web`) | Reuse, extend | Page cap 200 → about 400; trace and calculation display; financial guards |
| Notebook-first experiments, specs, frozen packages, audits | Reuse as is | The financial track follows the same protocol |
| `parsing.py`, `archive/` | Not used | Historical |

### 1.2 Findings

| Finding | Applies? | How it shapes the proposal |
|---|---|---|
| Visual retrieval beats OCR + BM25 (E5/E6, final C2) | **Weakly** for finance (+0.026 held out, descriptive) | Keep ColQwen2 as default for continuity and for scanned or chart pages; don't sell it as the financial advantage |
| Image only ≥ image + text (E3) | Probably | Not re-tested. The calculation contract reads images and asks for quotes, so no text is added to the prompt |
| Extract-then-answer regressed (E7) | **Yes: the central warning** | Don't decompose reading into per-page fact extraction. Calculation happens *after* a single B1-style read, over operands the reader names, and is tested alone |
| One read of top 4; no adaptive deepening (E9; C3 small held-out gain) | Yes | No deeper fixed reading. A1's held-out gain cannot be adopted (pool rule) |
| Agentic search finds missing evidence, but breaks easy questions (E10) | Partly | Its mechanism worked on 10-Ks (recall +0.18), but answers did not improve, and abstentions became wrong numbers. Escalation runs only when B1-F abstains or lacks an operand. The final answer is read in B1's mode, and B1-F's reply is kept as a fallback |
| The agent's own call-1 stop is a better router than E9's U3 (E10, exploratory) | Yes | Route on the reader's own signal (abstention or missing operand), not on retrieval scores |
| Session drift: 4–7 flips between identical runs | Yes | Two replicates for every paid arm; same-session controls |
| Accuracy falls with evidence spread: 54 % (1 page) → 13 % (4+ pages) | **Strongly**: ratios need 2–4 statements | Multi-operand questions are where calculation and escalation should help, and where failure is most likely |
| Answer-format scoring artefacts (E10 mmlb-1025) | **Strongly**: units, scales, signs, percentages | A financial scorer that normalises scale and percentage forms, pre-registered before any run (§5.3) |

---

## 2. Financial datasets: access, annotations, licences, cost, overlap

| Dataset | What it tests | Size and access (checked 2026-11-27) | Licence | Fit |
|---|---|---|---|---|
| **FinanceBench**, open sample (Patronus AI) | Long-document QA on real filings: retrieval, extraction, calculation, some judgement | 150 questions; 84 documents, 32 companies; 50 each of metrics-generated, domain-relevant and novel-generated; 112 on 10-Ks, 15 on 10-Qs, 14 on earnings releases, 9 on 8-Ks. Evidence: text, full-page text and a **zero-indexed** page number. 115 questions have 1 evidence item, 31 have 2, 4 have 3. PDFs in the GitHub repo: 368 files, 0.71 GB, all born-digital company filings. The full 10,231-question set is commercial and available under licence only | HF card: **CC BY-NC 4.0**. The GitHub repo has no LICENSE file. The PDFs are third-party company documents | **Primary long-document benchmark**, after excluding the overlap |
| **TAT-DQA** (NExT++) | Reading and arithmetic over tables and text, with scale | 16,558 questions on 2,758 documents (3,067 pages). Documents are at most 3 pages; about 85 % are one page. Annotations: `answer_type` (span, spans, arithmetic, counting), `derivation` (e.g. `200,657-50,565`), `scale` (thousand to percent), and OCR blocks with boxes. Test gold is published (`tatdqa_dataset_test_gold.json`). Zips: train 1.17 GB, dev 156 MB, test 174 MB. Pages are born-digital or image-based with commercial OCR; the proportion is not stated | **CC BY 4.0** | **Reading and calculation only**. Its gold derivations test operand selection and arithmetic directly. It cannot test retrieval |
| MMLongBench-Doc financial reports | Long-document QA | 11 documents, 117 questions. **2 are development** (AMAZON_2017_10K, COSTCO_2021_10K: 31 answerable questions, with frozen B1s and agent replies); **9 are in the consumed test pool** | CC BY-NC 4.0 (as recorded in the README) | Development only: the 31 questions, at $0 since their replies are frozen. The 9 pool documents must never be used to tune |
| DocFinQA | FinQA questions (7,437) with full-filing context | Distributed as long text; PDF availability not verified | Paper CC BY-NC-SA; dataset licence not verified | **Not now**: text context does not exercise the visual path |
| FinMMDocR (AAAI 2026) | Bilingual multimodal financial numerical reasoning | 1,200 questions, 837 documents averaging 50.8 pages. English part re-annotated from DocMath-Eval CompLong; Chinese from research reports | Not verified | Future: a second long-document check once the licence and access are confirmed |
| FinRAGBench-V | Financial visual RAG with visual citations | 51,219 English and 60,780 Chinese pages; QA size not verified | Paper CC BY 4.0; dataset not verified | Future |
| Kleister-Charity | Key-field extraction (income, spending, date, name) from UK charity annual reports | 2,788 reports, 61,643 pages; splits 1,729 / 440 / 609; test gold hidden. PDFs via git-annex, 12 GB in all, 2.23 GB for dev-0 + test-A. OCR provided, so many documents are scans | **No licence found** | Candidate for **genuinely scanned extraction**, only if the licence is confirmed in writing |

### 2.1 Overlap with MMLongBench-Doc (checked, metadata only)

- The MMLongBench-Doc paper states that its documents include ones from DUDE, SlideVQA, ChartQA and **FinanceBench**, and that 184 of its questions were derived from those datasets.
- **All 8 MMLongBench-Doc 10-Ks are FinanceBench documents.** Two are development documents; six are pool documents: 3M_2018, ACTIVISIONBLIZZARD_2019, ADOBE_2015, BESTBUY_2023, NETFLIX_2015 and NIKE_2021.
- FinanceBench's open sample has **13 questions on these 8 documents**: 3 on development documents and 10 on pool documents.
- A string-similarity check against the MMLongBench-Doc questions of the same document, printing scores only:
  - one pool-document question is near-verbatim (0.99);
  - two others are close paraphrases (0.73 and 0.74).
  - This check is recorded in `experiments/test_pool_ledger.md`.
- **Rule proposed.**
  - Exclude the 10 questions on the 6 pool documents entirely.
  - The 3 questions on AMAZON_2017 and COSTCO_2021 may be used for development.
  - The five pool companies that have *other* filings in the sample (3M, Adobe, Best Buy, Netflix, Nike) go to the development split, never the test split.
  - That leaves **140 questions, 78 documents, 31 companies**.
- TAT-DQA documents are short anonymised excerpts. A page could, in principle, come from a pool company's report, but no pool question can be reused, and TAT-DQA is not used for retrieval. The risk is negligible and is noted.

### 2.2 Splits (frozen before any system output is computed)

| Split | Content | Use |
|---|---|---|
| Fin-dev | The 31 MMLongBench-Doc 10-K questions (frozen replies); FinanceBench questions of a seeded company-level draw of about 30 % (plus the five pool-linked companies), about 40–45 questions; TAT-DQA dev, seeded sample of 300 | All development, prompts, registry, thresholds |
| Fin-test | The remaining FinanceBench companies, about 95–100 questions; TAT-DQA test, seeded sample of 500 with published gold; the scanned test set (§3) | **Once**, in the final financial evaluation |

The split is by company, seeded, and committed with its hash before any PDF is read. After the final evaluation, Fin-test becomes a used pool with its own ledger, as MMLongBench-Doc did.

### 2.3 Download and compute footprint

- **Downloads:**
  - FinanceBench: the PDFs of the 78 documents. Their size is unknown until listed; the whole folder is 0.71 GB.
  - TAT-DQA: dev + test, about 330 MB.
  - Kleister: dev-0 + test-A, 2.23 GB, only if the licence is cleared.
  - The Datalab has 77 GB free.
- **Index storage:** the final pool index used about 1.0 GB for 5,554 pages (about 180 KB per page). 10,000–15,000 pages of filings would need about 2–3 GB.

---

## 3. Validating digital and genuinely scanned documents

B1 reads page images, and ColQwen2 retrieves from images. So, in principle, a scan affects B1 less than an OCR pipeline. OCR still matters in three places:
- the BM25 fallback;
- quote and numeric grounding;
- the operand check of the calculation contract.

Validation must measure the visual path *and* those checks. It must also use genuine scans, not synthetic noise.

| Evidence | What it isolates | How |
|---|---|---|
| **A. Born-digital** | Baseline | FinanceBench (all born-digital), TAT-DQA digital pages |
| **B. TAT-DQA image-based pages** | Real image-only financial pages with gold answers, at no annotation cost | At Stage 0, profile every page with the app's own rule (fewer than 30 native words means OCR). Report digital and image-based subsets separately. If the image-based subset of the test sample has fewer than 50 questions, say so; don't enlarge it by hand-picking |
| **C. Paired print-and-scan** | The scan effect alone, the same questions on the same pages | A seeded draw of 12 Fin-test FinanceBench questions whose evidence is 1–2 pages: print the evidence pages, scan them at 200–300 dpi on an office scanner and splice them back into the PDF. This creates a genuine **mixed** document. Compare digital and scanned versions of the same questions. About 2 owner hours |
| **D. Real scanned filings** | Real-world conditions: skew, stamps, low contrast, older typography | 12–15 genuinely scanned financial statements, drawn by a pre-registered random rule from a public source. Candidates: UK Companies House paper-filed accounts, or Kleister-Charity if its licence is confirmed. The owner writes 3–4 questions per document before any system run, and other annotators are welcome: totals, one ratio, one "not answerable". About 45–60 questions; 6–8 owner hours. Check the source's reuse terms first. These documents can contain personal data (signatures, names): keep them local and never commit them |
| E. Synthetic degradation | — | Allowed only as a smoke test of the code path. **Never** reported as scanned validation |

**Acceptance for scanned support** (pre-registered):
- In paired set C, accuracy falls by at most 0.10 from digital to scanned.
- Citation validity stays ≥ 0.99.
- Operand numeric grounding on scanned pages is reported, and any drop is explained.
- In set D, accuracy is reported with its interval, and no failure mode appears that set A lacks (e.g. systematic scale errors from OCR).

If these fail, the application labels scanned documents as **reduced reliability** and turns off the calculation contract for pages with OCR text below a confidence threshold. That threshold is fixed on dev, not on test.

---

## 4. Minimal architecture

```
PDF ─► intake (new, outside the pinned modules)
         • validate, SHA-256, page count ≤ ~400 (config)
         • per page: born-digital / scanned (native words < 30) → document = digital | scanned | mixed
         • printed page labels (PyMuPDF get_label) beside physical numbers
         • visual index on the A100 (declared condition F-env), else BM25 with the reason shown
   │
   ▼
B1-F core = B1, byte for byte: ColQwen2 top 4 → one gpt-6-luna read, contract b1
   │
   ├─ if the answer needs no calculation ──────────────────────────► verify (B1 citation + grounding)
   │
   ├─ Stage-1 candidate: contract f1 = b1 + optional `calculation`
   │      {metric_id | expression, operands[{name, value, unit, scale, period, page, quote}]}
   │      Python: Decimal arithmetic over the named operands (AST whitelist, no eval)
   │      checks: each operand's number is grounded on its page; units and scales agree;
   │              the metric registry's definition is shown with the result
   │
   └─ Stage-2 candidate: bounded escalation, only when the read abstains or an operand is missing
          search_pages(query) / read_pages(≤4) / finish   (E10 tools, ≤ 6 calls, ≤ 12 pages, cost-checked)
          final answer read in B1 mode over the pages chosen; the B1-F reply is kept if escalation fails
   │
   ▼
result: answer | computed value with formula, operands, pages, quotes | "Not answerable"
        + execution trace (steps, pages seen, calls, cost, served model, checks)

Extraction workflow (deterministic orchestration, not an agent):
  fixed queries for the three primary statements → read each statement's pages with a fixed field schema
  → table of {field, value, scale, period, page, quote} → accounting-identity checks
    (assets = liabilities + equity; cash flow sections sum to the change in cash)
```

**Why this is minimal.**
- One model.
- No new retriever, no OCR-text-in-prompt and no planner.
- The only loop is E10's, run only when the reader itself signals that it is missing evidence.
- Everything else is deterministic Python, so it can be unit-tested exhaustively.
- "Agentic" here means bounded tool use with a visible trace. It does not mean an open-ended planner.

**What it takes from E10.**
- Keep `search_pages` returning numbers only.
- Warm-start from B1's top 4.
- Route on the model's own stopping signal.
- Read the final answer in B1's mode, to remove the "different reading" breaks (mmlb-0201, mmlb-1014).
- Keep the B1 reply as a fallback.
- Treat "Not answerable → wrong number" as a cost: the finance-specific failure seen in §0.3.

**Metric registry.** About 20 definitions, each with formula, components and convention:
- ROA, ROE, margins, current ratio, debt/EBITDA, DPO, effective tax rate, growth;
- the convention states, for example, ending or average balances, and which line items count as debt.

The definitions are written from standard textbook conventions, *not* fitted to FinanceBench references. When a question names a metric, the reader must use the registry's definition, and the app shows it. A reference that uses another convention is scored wrong (strict), and the error analysis counts it as `convention` rather than hiding it.

---

## 5. Supported tasks, operating conditions, acceptance criteria, limits

### 5.1 Supported tasks (v1)

| Task | Example | Output |
|---|---|---|
| Fact lookup | "Total liabilities, FY2021, in millions?" | Value with scale, page, quote |
| Deterministic calculation from reported figures | "Debt-to-EBITDA, FY2017?" | Value, formula and convention, operands with page and quote |
| Evidence retrieval | "Where is the effective tax rate reconciliation?" | Ranked pages with thumbnails |
| Structured extraction of primary-statement fields | 12 fields: revenue, operating income, net income, total assets, total liabilities, equity, cash, operating cash flow, capex, long-term debt, shares outstanding, diluted EPS | Table with page, quote, period, scale and identity checks |
| Short narrative lookup | "What does the company say drives its results?" | Answer with quote (B1 as is) |

**Not supported in v1:**
- opinions and judgements ("is this company capital-intensive?" can be answered only as evidence plus the figures, with no verdict);
- forecasts and investment advice;
- multi-document or multi-company comparison;
- XBRL;
- non-English documents (OCR is English only);
- handwriting;
- documents over the page cap;
- password-protected PDFs.

### 5.2 Operating conditions

- One PDF per question, up to about 400 pages.
- English.
- Digital, scanned or mixed.
- Visual index on the A100 (condition F-env), or BM25 with the reason shown.
- `gpt-6-luna` with a per-request and session ceiling.
- Local use: the web page binds to 127.0.0.1.

### 5.3 Acceptance criteria

**Functional.** These must all pass; they are tested in `pytest`:
- Calculator: 100 % correct on a unit-test table, including Decimal rounding, scale conversion, sign and percentage forms. It refuses non-whitelisted expressions.
- Every computed answer shows formula, operands, pages and quotes. Every number shown in the result is either quoted from a cited page or computed from such numbers.
- Citation validity ≥ 0.99, schema validity 1.00 and no unbounded loop: hard caps are enforced, and a test proves the forced finish.
- A complete trace is stored for every answer.
- Ingest-to-first-answer and indexing time are *measured and documented* for a 200-page 10-K on the A100.
- The page-label map is correct on 3 annotated 10-Ks.

**Quality.** Each rule is pre-registered and decided on Fin-dev only:
- **Stage 1 (calculation contract vs B1-F):**
  - adopt if gain ≥ +0.05 on Fin-dev numerical questions;
  - broken ≤ fixed / 2 in both replicates;
  - the wrong-answer rate on unanswerable and abstained questions does not rise.
- **Stage 2 (escalation vs the Stage-1 winner):**
  - the same rule, plus p90 cost ≤ $0.01 and p90 latency ≤ 30 s;
  - **B1-F must not lose more than 2 questions it answered correctly**, which is E10's failure mode.
- **Scanned support:** §3.
- **Extraction:**
  - field-level exact match after scale normalisation, on 10 dev and 10 test filings annotated by the owner;
  - identity checks raise no false alarm on correct extractions.

**Final financial evaluation** (Fin-test, once). This is estimation, not a target to hit:
- accuracy of the shipped configuration with a company-cluster interval;
- the contrast with B1-F in the same session;
- the wrong-answer rate, the correct-abstention rate and the scanned results.

**Product claim gate.** Fixed before the run, not tuned:
- If answerable accuracy is below 0.40, the application is presented as an **evidence finder with assisted answers**: pages, quotes and computed values to be checked by the user. It is not presented as an autonomous QA system.
- At or above 0.40, it may be called a QA assistant, still with the documented limits.

### 5.4 Limitations to state from day one

- **Small test sets.** About 100 long-document questions on 20-odd companies, so intervals are about ±0.10.
- **Benchmark conventions.** FinanceBench references follow their own metric conventions; a strict scorer counts convention differences as wrong.
- **Licences.** FinanceBench and MMLongBench-Doc are CC BY-NC 4.0. Results are non-commercial research evidence; commercial use needs the licensed FinanceBench or other data.
- **The reader.** It is an unpinnable alias, and session drift of 4–7 flips per 100 questions is normal.
- **Development reuse.** The 31 MMLongBench-Doc 10-K questions are already development data used by E6–E10.
- **Scanned evidence.** Scanned results rest on 12 paired and about 50 real questions: indicative, not conclusive.
- **A new environment.** F-env (x86 renders, CUDA encoder) is a new condition. B1's frozen numbers are not re-derived in it; B1-F is re-measured.

### 5.5 Future work (not in this plan)

- FinMMDocR or FinRAGBench-V as a second long-document benchmark, once licences are confirmed.
- Multi-document comparison across periods or peers.
- XBRL cross-checks for US filers.
- French reports (OCR model and annotation).
- A `zoom` tool for dense tables, if Stage 0 shows legibility errors.
- The licensed FinanceBench set for commercial validation.

---

## 6. Implementation changes and roadmap

### 6.1 Changes

These need explicit owner approval under `AGENTS.md`, because they extend the application beyond its approved modules.

| Change | Where | Notes |
|---|---|---|
| Financial data notebooks and experiments | `notebooks/11_financial_baseline.ipynb` (data, splits, scorer S-F, B1-F baseline, scanned profiling); `12_financial_components.ipynb` (Stage 1, Stage 2); `13_financial_final.ipynb` (scanned validation, final evaluation) | Notebook-first, with specs in `experiments/specs/`, frozen packages and audits as before |
| Financial scorer S-F | notebook 11, then frozen | Scale and percentage normalisation; numeric match at the reference's precision (or 1 % relative tolerance, fixed in the spec); blind owner labels for text answers. S-v1 stays for MMLongBench-Doc |
| `src/visualdoc/finance.py` (new) | contract f1 parser, Decimal calculator (AST whitelist), metric registry, unit and scale normaliser, identity checks | Pure Python, exhaustively unit-tested |
| `src/visualdoc/agent.py` (new, Stage 2 only if adopted) | E10's loop, ported from notebook 10, with the routing and fallback rules | Only if Stage 2 passes |
| `app.py` | `MAX_PDF_PAGES` configurable (default 400); page labels; scanned profile in the result; routes to f1 / escalation; extraction command | The pinned modules stay untouched; `test_b1` keeps passing |
| `visual_index.py` | A second declared encoder identity (F-env: torch 2.14.0+cu126, CUDA, x86 renders), stored in each index. The E5 identity is unchanged and still the default for MMLongBench-Doc work | A GPU index is never mixed with E5 or M1 indices |
| `web.py` | Show formula, operands, convention and trace; scanned-reliability label; extraction table | Same security model |
| Guards | Refuse Fin-test documents in the app during development, as with the MMLongBench-Doc pool | By SHA-256, since the PDFs are downloaded |
| Docs | `docs/financial_application.md`, PROGRESS entries, ledger for Fin-test | — |

### 6.2 Roadmap with stopping criteria

| Stage | Work | Cost | Decision and stop rule |
|---|---|---|---|
| **0. Data and baseline** (week 1–2) | Download FinanceBench PDFs (78 docs) and TAT-DQA dev+test; exclude overlap; freeze splits; measure page counts and A100 indexing speed; profile scanned pages; write S-F; **run B1-F (B1 unchanged) on Fin-dev**, 2 replicates; error taxonomy (retrieval / definition / arithmetic / scale / format) | about $0.4 | **Gate.** If retrieval misses cause most Fin-dev errors *and* definitions or arithmetic cause few, skip Stage 1 and go straight to Stage 2. If indexing a 200-page filing takes more than 30 min on the A100, use BM25 for long filings and document it |
| **1. Calculation contract** (week 2–3) | f1 contract + calculator + registry; Fin-dev (FinanceBench + MMLongBench 10-K numeric questions) and TAT-DQA dev; 2 replicates vs B1-F | about $1 | Adopt by the §5.3 rule. At most **one** revision, pre-registered before its rerun. If it still fails, the calculator ships only as a *display* of user-checkable arithmetic, not as the answer path |
| **2. Escalation** (week 3–4) | E10 loop with routing, B1-mode final read, fallback; Fin-dev, 2 replicates | about $0.5 | Adopt by the §5.3 rule. At most one revision. If it fails, no agent: the app offers "search more pages" as a **manual** user action that shows the trace |
| **3. Scanned validation** (week 4) | Build sets C and D (owner); run the shipped configuration on dev-labelled parts; fix the OCR-confidence threshold on dev | about $0.3 | §3 acceptance. If it fails, apply the reduced-reliability label; no further scanned work in this plan |
| **4. Application** (week 4–5) | `finance.py`, app/web integration, extraction workflow, tests, docs | $0 (offline tests; 3 live smoke calls with approval) | All functional criteria pass |
| **5. Final financial evaluation** (week 6) | Spec frozen first; one session on Fin-test (FinanceBench test, TAT-DQA test sample, scanned test parts); arms: B1-F and the shipped configuration; audit; freeze | about $1–2 | Report only. **No tuning afterwards.** Product claim gate (§5.3) |

**Global stop rules:**
- The time box is 6 weeks, and the API ceiling is $10 cumulative.
- No stage is reopened after its package is frozen.
- No new model, retriever or resolution comparisons.
- No sample is enlarged, replaced or filtered after a system output on it has been seen.
- If the time box ends early, skip to Stage 5 with whatever has passed.

---

## 7. Compute, API cost and effort

### 7.1 Compute

| Item | Estimate | Basis |
|---|---|---|
| Pages to index | 10,000–15,000 | 78 FinanceBench filings (MMLongBench-Doc's financial reports average about 190 pages; 10-Qs and earnings releases are shorter); scanned sets are small. **Measure in Stage 0** |
| A100 indexing | A few hours in total (*unmeasured*; expected well under 1 s per page) | M1 GPU: 9.5 s per page (final pool). CPU encoding of pages was never measured on the Datalab; with an 8-core quota, CPU indexing would likely take days, so the GPU is needed |
| Query encoding | 1.6 s per question on CPU (E10) | Fine for interactive use |
| Storage | about 2–3 GB of embeddings plus about 1 GB of PDFs and zips | 77 GB free |
| Constraints | The A100 is shared; pause the service when idle. The storage gateway blocks PDF uploads from outside, so download inside the Datalab. `OPENAI_BASE_URL` is empty, so use the existing fallback. Never re-run notebooks 00/04 without protecting the M1 renders | `docs/ssp_cloud.md`, memory |

### 7.2 API cost

List price, based on observed costs: B1 is about $0.0004 per question and the E10 agent about $0.0017.

| Stage | Calls (approx.) | Estimate |
|---|---:|---:|
| 0 baseline (Fin-dev about 45 + TAT-DQA 300, × 2) | 700 | $0.35 |
| 1 calculation contract (about 370 questions × 2 arms × 2) | 1,500 | $0.9 |
| 2 escalation (about 75 questions × 2, about 3 calls each) | 450 | $0.5 |
| 3 scanned (about 75 questions × 2 conditions) | 150 | $0.1 |
| 5 final (about 100 + 500 + 60 questions × 2 arms) | 1,400 | $1–2 |
| Smokes and contingency | — | $1 |
| **Total** | | **$3–5** (ceiling $10) |

Application use after delivery: about $0.0005 per simple question and about $0.002–0.004 when escalation or calculation runs.

### 7.3 Effort

| Work | Developer-days | Owner hours |
|---|---:|---:|
| Stage 0: data, splits, scorer, baseline, taxonomy | 5–6 | 2 (taxonomy review) |
| Stage 1: contract, calculator, registry, tests, experiment | 4–5 | 1–2 (blind labels) |
| Stage 2: port E10 loop, routing, experiment | 3–4 | 1–2 |
| Stage 3: sets C and D, run | 2 | 8–10 (scanning, questions) |
| Stage 4: application, extraction, UI, tests, docs | 7–8 | 1 (extraction annotations: 20 filings × 12 fields, about 3 h if included) |
| Stage 5: spec, run, audit, write-up | 3 | 2 |
| **Total** | **24–28** | **15–20** |

---

## 8. Decisions needed from the owner

1. Approve the pivot as a 6-week, $10 application project with the stop rules in §6.2.
2. Approve the application extensions in §6.1 (`AGENTS.md` requires it).
3. Approve the Stage-0 downloads: FinanceBench PDFs for 78 documents and TAT-DQA dev+test, about 0.5–1 GB.
4. Approve F-env, the CUDA encoder as a declared new condition, for financial indices.
5. Choose the source for real scanned documents (Companies House accounts, or Kleister-Charity if its licence can be confirmed), and commit the owner time for sets C and D.
6. Accept the product claim gate (0.40) and the strict treatment of metric-convention differences.

## Sources

- Frozen packages: `experiments/frozen/final/tables/evaluation_summary.json` (subgroups); `experiments/frozen/e10/tables/evaluation_per_question.csv` and `full_*/items.jsonl` (financial subset, §0); `experiments/frozen/e7/README.md`.
- FinanceBench: https://github.com/patronus-ai/financebench (data files read 2026-11-27); https://huggingface.co/datasets/PatronusAI/financebench; arXiv 2311.11944.
- TAT-DQA: https://nextplusplus.github.io/TAT-DQA/; https://huggingface.co/datasets/next-tat/TAT-DQA.
- MMLongBench-Doc sources: https://arxiv.org/html/2407.01523.
- DocFinQA: https://arxiv.org/abs/2401.06915.
- FinMMDocR: https://arxiv.org/html/2512.24903v1.
- FinRAGBench-V: https://arxiv.org/abs/2505.17471.
- Kleister-Charity: https://github.com/applicaai/kleister-charity.
