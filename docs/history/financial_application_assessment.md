# Financial evaluation data

This historical review records the dataset and overlap analysis that informed
the [v1.0 contract](v1_implementation_contract.md). Proposed splits and costs
were estimates. The [financial evaluation record](../../experiments/frozen/fin_eval_v1/README.md)
documents the actual sample and execution.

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

## Sources

- Frozen packages: `experiments/frozen/final/tables/evaluation_summary.json` (subgroups); `experiments/frozen/e10/tables/evaluation_per_question.csv` and `full_*/items.jsonl` (financial subset, §0); `experiments/frozen/e7/README.md`.
- FinanceBench: https://github.com/patronus-ai/financebench (data files read 2026-11-27); https://huggingface.co/datasets/PatronusAI/financebench; arXiv 2311.11944.
- TAT-DQA: https://nextplusplus.github.io/TAT-DQA/; https://huggingface.co/datasets/next-tat/TAT-DQA.
- MMLongBench-Doc sources: https://arxiv.org/html/2407.01523.
- DocFinQA: https://arxiv.org/abs/2401.06915.
- FinMMDocR: https://arxiv.org/html/2512.24903v1.
- FinRAGBench-V: https://arxiv.org/abs/2505.17471.
- Kleister-Charity: https://github.com/applicaai/kleister-charity.
