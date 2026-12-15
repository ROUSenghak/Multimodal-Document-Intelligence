# Evidence for the B1 design

These excerpts record the November 25, 2026 assessment after E7. They retain
the original development results, literature comparison and population analysis.
The [validated baseline](validated_baseline_b1.md) describes the subsequent decision.

## 1. Development results

### 1.1 What has been measured [our result]

| Exp. | Question | Population | Result | Retained |
|---|---|---|---|---|
| E0 | Text vs images × retrieved vs oracle | dev6: 6 docs, 57 q (40 answerable) | A 7/40, B 7/40, C 9/40, D 11/38; BM25 Recall@5 0.689 | Images not better on retrieved pages |
| E1 | 512 vs 768 px (oracle pages) | 37 q | 10/37 → 16/37, 6 fixed / 0 broken | 768 px *for GPT-4o-mini* |
| E2 | Qwen3-VL-8B vs GPT-4o-mini | 37 q | 15/37 vs 16/37 (4 / 5) | GPT-4o-mini (tie within noise) |
| E3 | Text vs image vs both | 37 q | T 13, I 17, IT 16 | Images only |
| E4 | Application end to end | 57 q | APP 11/40; ORACLE 17/37 | Page selection costs accuracy |
| E5 | ColQwen2 vs BM25 (evidence) | held-out 14 docs, 101 q | Recall after guard 0.526 → 0.721 | `visual_improves_evidence` |
| E6 | ColQwen2 vs BM25 (answers) | 118 q (102 answerable) | 25/102 → **38/102**, 13 / 0, CI [0.074, 0.193] | `adopt_visual_retrieval` |
| E7 | Extract-then-answer | same 118 (now development) | V0 38, X4 31, X8 29 | Regression; keep one-shot |

Total API spend across E0–E7: about $13 at list price.

## 2. Strengths, weaknesses, technical debt

### 2.1 Strengths (retain)
- **Experimental integrity of a high standard for a master's project:**
  - specs frozen and committed before any call;
  - request fingerprints, append-only logs, run-scoped caches and budget ceilings;
  - same-session counterbalanced pairs;
  - document-cluster bootstrap plus exact sign-flip tests;
  - independent audits and SHA256SUMS;
  - honest negative results (E2, E3, E7).
- **A causal decomposition, not only leaderboard numbers:** oracle vs retrieved pages (E0, E4), evidence vs answers (E5 → E6), and a manual error audit.
- **A small application layer** whose constants are pinned to the frozen runs by parity tests.
- **Cost discipline:** about $13 for seven experiments.

### 2.2 Weaknesses
1. **Small, reused development data.**
   - E1–E4 were tuned in-sample on 6 documents. The 14 held-out documents of E5/E6 became development data in E7, and E8 would use them again.
   - Selection bias accumulates; the only remedy is fresh documents (section 6.4).
2. **Model-specific constraints were treated as architecture:** the 4-page cap, 768 px and the cost guard all encode GPT-4o-mini's billing.
3. **Abstention is weak.** V answers 9 of 16 unanswerable questions, 8 of them false-premise variants. The scorer counts every abstention on an answerable question as wrong, so abstention never pays off.
4. **Scoring noise is the same size as the effects being tested.**
   - In frozen E6 V, 3 of 38 "correct" answers receive only partial ANLS credit.
   - The audit adds 2 correct-but-verbose answers scored 0 and 2 debatable references.
   - That is about 7 of 102 questions against a 0.05 (5-question) decision threshold.
5. **Single-annotator labels** (E6 error audit) with no agreement measure.

## 3. Methodology: literature, our evidence, open questions

| Pipeline choice | External evidence | Our evidence | Status |
|---|---|---|---|
| Visual late-interaction retrieval (ColPali/ColQwen2, MaxSim) | ColPali (ICLR 2025), VisRAG (ICLR 2025), M3DocRAG: large gains over OCR + BM25 on visually rich pages [established] | E5 recall +0.195; E6 accuracy +0.127, 0 broken [our result] | **Retain as primary.** |
| Lexical retrieval stays competitive on text-dense pages | General IR experience; RRF (Cormack et al., SIGIR 2009) is the standard simple fusion [established] | Born-digital report-type documents: recall after guard A 0.542 / V 0.628 / H 0.620; on the 10-Ks H 0.573 ≥ V 0.548 [diagnostic, 50 q, 5 docs] | **Hypothesis:** hybrid ≥ visual in scope. Test offline (free) before any decision. |
| One-shot reading of page images | MMLongBench-Doc itself; SimpleDoc's per-page-notes baseline is weak (40.45 vs 59.55, summary-level read) | E7: extract-then-answer regresses (−0.069; CI below 0) [our result] | **Retain; do not retest.** The mechanism (textualisation loses layout and visual properties) is not reader-specific. |
| Images only (no OCR text) to the reader | DocLens gains from + OCR on Gemini/Claude | E3: no gain on GPT-4o-mini [our result] | **Retain for the reader.** Use text where it is verifiable: retrieval and grounding checks. |
| Fixed top-k evidence | Gains come mostly from evidence localisation (DocLens, SimpleDoc ablations); distractor sensitivity ("lost in the middle", Liu et al., TACL 2024) [established for text LLMs] | Top-8 completes evidence for only 6 of 33 evidence-failure questions (E6 audit); E7 X8 did not help *under extraction* | **Open for the new reader:** k is a factor in E8, with a small expected ceiling (≤ +6/102). |
| Abstention via sufficiency | Sufficient Context (Joren et al., ICLR 2025): models answer instead of abstaining when context is insufficient; guided abstention trades coverage for precision; selective prediction (Geifman & El-Yaniv, NeurIPS 2017) [established] | V answers 9/16 unanswerable; E7 raised false abstentions [our result] | Measure with selective-risk metrics in the baseline; intervene only in the agentic phase. |
| Cluster-aware inference | Clustered standard errors for question clusters (Miller, "Adding Error Bars to Evals", arXiv 2411.00640); cluster bootstrap (Field & Welsh, JRSS-B 2007); paired testing in NLP (Dror et al., ACL 2018) [established] | Implemented since E5 [our result] | **Retain.** |
| Citation and attribution evaluation | ALCE (Gao et al., EMNLP 2023): citation precision and recall; AIS (Rashkin et al., 2023) [established] | Only form validity exists [gap] | Add page-level precision and recall plus deterministic quote verification. |

The literature table in `data/processed/mmlongbench_doc/e7/post_run_analysis/literature_review.md` remains the detailed reference. I did not re-read those papers for this assessment.

---

## 4. Scope and dataset feasibility

### 4.1 Is the scope precise?

The proposed scope separates three questions.

| Contract | Proposed definition | How it is checked |
|---|---|---|
| **Input** | One English PDF, not encrypted, ≤ 200 pages (configurable). *Born-digital*: a text layer with ≥ 30 native words on ≥ 80 % of pages. Image-only pages are handled best effort (OCR + visual retrieval) and flagged in the output, not claimed. | Mechanical, from PyMuPDF, at ingestion |
| **Question** | Answerable from this document alone: factual lookup, numeric extraction, comparison, simple aggregation (sum, difference, ratio, % change over a few values). Evidence on ≤ 3 pages. | In evaluation: the benchmark's evidence-page count. Not checkable at runtime. |
| **Output** | A typed answer (number + unit, string, or list), or `Not answerable` with a reason; cited pages; a verbatim support span per cited page | Schema validation, citation validity, quote verification |

Out of scope, as you proposed: handwriting, cross-document questions, external knowledge, document-wide synthesis (≥ 4 evidence pages), and complex diagram reasoning.

### 4.2 Is it statistically viable on MMLongBench-Doc? [diagnostic]

**The documents already used (20 documents, 175 questions):**

| | Documents | Answerable questions | Comment |
|---|---:|---:|---|
| Report-type genres (Financial report; Research report / Introduction; Administration/Industry file) | 9 | 75 | 3 of the 9 are image-only or scanned: earlybird and germanwings are SlideShare decks with 100 % OCR pages; `3276a5b9…` has 16/16 OCR pages |
| **Of those, born-digital** | **6** | **57** | PG_2020 (dev6), plus AMAZON and COSTCO 10-Ks, `e639029d…`, `11-21-16…` and `efd88e41…` (held-out). **The two 10-Ks hold 31 of the 50 held-out questions.** |
| Unanswerable, born-digital report-type | — | 3 (held-out) | Abstention cannot be estimated in scope |

**E6 V on the held-out 14 documents, by subgroup (102 answerable):**

| Subgroup | n | V correct | BM25 (A) correct |
|---|---:|---:|---:|
| Born-digital report-type (in scope) | 50 | 21 (0.42) | 16 |
| All other documents | 52 | 17 (0.33) | 9 |
| By genre: report-type vs other | 57 / 45 | 0.42 / 0.31 | — |
| Single-page evidence | 55 | 30 (0.55) | 20 |
| 2–3 evidence pages | 40 | 7 (0.18) | 4 |
| 4+ evidence pages | 6 | 0 | 0 |
| Table evidence (in scope) | 27 | 8 (0.30) | 7 |
| Float answers (in scope) | 27 | 10 (0.37) | 8 |

**Errors in scope (29 E6 V errors on born-digital report-type documents):**
- Evidence errors: 18. Retrieval miss 9 (all in the 10-Ks), partial evidence 8, context guard 1.
- Reader errors: 8. Calculation 3, semantic or distractor 2, list 1, multi-page aggregation 1, perception 1.
- Scoring or annotation: 3.

**Outside the scope,** perception and counting/spatial errors dominate the reader errors (10 of 17). **The scope moves the bottleneck from visual reading to retrieval in long, text-dense financial documents, and to numerical aggregation.**

**Untouched pool, document-level frame only:**

| Benchmark type | Documents | Questions |
|---|---:|---:|
| Research report / Introduction | 29 | 242 |
| Financial report | **9** | 86 |
| Administration/Industry file | 8 | 66 |
| *Report-type subtotal* | *46* | *394* |
| Other types (academic paper, guidebook, tutorial, brochure) | 69 | 522 |
| **All** | **115** | **916** (705 answerable) |

The born-digital share of the 46 is unknown; the dev data show that "Research report / Introduction" includes image-only slide decks. A plausible in-scope frame is 30–35 documents and about 220–280 questions [hypothesis].

**Power [planning]**, paired comparison, 20 % discordant pairs, cluster bootstrap:

| Evaluation population | ≈ Answerable q | 95 % CI half-width of Δ | Power to show Δ = +0.05 (lower bound > 0) | Power for Δ = +0.10 |
|---|---:|---:|---:|---:|
| E6 development set (14 docs) | 102 | ±0.07–0.09 | 19–27 % | 55–77 % |
| In-scope pool, if split 1/3 dev, 2/3 test (~22 docs) | 160 | ±0.07 | 33 % | 82 % |
| In-scope pool, all (~33 docs) | 220 | ±0.06 | 40 % | 91 % |
| Whole pool (~100 docs) | 680 | ±0.03 | 81 % | ≈100 % |

### 4.3 Recommendation on scope
- **Keep the product scope** (4.1). Do not narrow it further; widen the input contract only to say what is handled best effort.
- **Do not use it as the filter for configuration comparisons.** It leaves too few documents (financial: 9), and genre filtering raises the reported accuracy by about 0.1.
  - Primary population for comparisons: all questions of the evaluation documents, with no question-level filter. A user cannot know a question's evidence count in advance.
  - The pre-registered **key subgroup** is *born-digital report-type documents*. It carries the product claim and is reported with its own interval and a "no harm" requirement.
  - Other strata: evidence span (0, 1, 2–3, 4+), evidence source, answer format (numeric vs other), born-digital vs image-only.
- **Keep academic papers in the evaluation.** E6 V scores 1/12 on them; excluding them would be exactly the accuracy-driven narrowing you want to avoid.
- **Optional:** if a credible *financial* claim matters, add the FinanceBench open sample (150 questions on public-company filings, evidence included, non-commercial licence) as an external secondary benchmark after B1 is frozen. Published context: GPT-4-Turbo with retrieval answered incorrectly or refused 81 % of FinanceBench questions. Its documents are long (often > 100 pages), so indexing needs a GPU.
- **Keep MMLongBench-Doc as the primary benchmark**: there is no compelling reason to change, and the revision and document-level separation are preserved.

---

## Sources (read 2026-11-25)

- OpenAI deprecations: <https://developers.openai.com/api/docs/deprecations>
- OpenAI `gpt-6-luna`: <https://developers.openai.com/api/docs/models/gpt-6-luna>; `gpt-5.6-luna`: <https://developers.openai.com/api/docs/models/gpt-5.6-luna>; `gpt-5-mini`: <https://developers.openai.com/api/docs/models/gpt-5-mini>
- OpenAI pricing: <https://developers.openai.com/api/docs/pricing>
- OpenAI images and vision (token accounting): <https://developers.openai.com/api/docs/guides/images-vision>
- OpenAI Structured Outputs: <https://developers.openai.com/api/docs/guides/structured-outputs>
- FinanceBench: Islam et al., 2023, <https://arxiv.org/abs/2311.11944>; Patronus documentation, <https://docs.patronus.ai/docs/research_and_differentiators/financebench>
- Onyxia (the platform behind SSP Cloud): <https://github.com/inseefrlab/onyxia-web>
- Statistics and evaluation (not re-read today):
  - Miller 2024, arXiv 2411.00640;
  - Field & Welsh 2007, JRSS-B;
  - Dror et al. 2018, ACL;
  - Geifman & El-Yaniv 2017, NeurIPS;
  - Gao et al. 2023 (ALCE), EMNLP;
  - Cormack et al. 2009, SIGIR;
  - Liu et al. 2024, TACL.
- Visual RAG and agentic literature: `data/processed/mmlongbench_doc/e7/post_run_analysis/literature_review.md`.
