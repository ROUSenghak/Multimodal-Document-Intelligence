# Evaluation

Three different evaluations support VisualDoc. They use different documents, questions and scoring rules, so their percentages should not be compared with each other.

## 1. Does visual search give better answers?

**Setup.** MMLongBench-Doc, a public benchmark of long documents of many types. 674 answerable questions on 110 documents never used in development, run once under a protocol fixed in advance. Same reader, same prompt, four pages each. Only the search method changes. An answer counts as correct when its score under the local S-v1 implementation is above zero, so a partly right list counts: 39 of the 288 and 31 of the 208 below.

| Search method | Correct | Accuracy |
|---|---:|---:|
| Keyword search (BM25 over text and OCR) | 208 / 674 | 30.9% |
| Visual search (ColQwen2) | 288 / 674 | 42.7% |

The difference is **+11.9 points** (95% interval +8.8 to +15.0): 103 answers fixed, 23 broken.

What this does not say:

- **It is not a result about financial reports.** On the 77 questions from financial reports the gain was 2.6 points (26 against 24 correct), too small to conclude anything.
- **Most errors remain.** More than half of the questions are still answered wrongly.
- **Abstention got worse.** On 198 further questions with no answer in the document, the system correctly declined 120 times with visual search and 140 times with keyword search.

Accuracy fell as the number of annotated evidence pages increased.

| Pages needed | Correct | Accuracy |
|---|---:|---:|
| 1 | 209 / 384 | 54% |
| 2 or 3 | 69 / 220 | 31% |
| 4 or more | 8 / 62 | 13% |

Eight questions have no annotated pages and are left out of this table. Source: [experiments/frozen/final](../experiments/frozen/final/README.md), [notebook 09](../notebooks/09_final_evaluation.ipynb).

## 2. Is Deep analysis better on financial reports?

**Setup.** 60 questions on five public company filings not used before. Both modes used visual search on a GPU.

| | Quick answer | Deep analysis |
|---|---:|---:|
| Correct | 29 / 60 | 42 / 60 |
| Median time | 1.79 s | 5.13 s |
| Slowest 5% take at least | 2.5 s | 17.0 s |

Deep analysis fixed 13 answers and broke none: +21.7 points (95% interval +11.7 to +33.3, over questions). Both declined the 5 unanswerable questions.

What this does not say:

- **Question authorship.** Claude generated the questions within the project. They had no independent human review.
- **Sixty questions on five filings is a small sample.** The interval above treats questions as independent, which questions on the same filing are not.
- **13 of the 60 Deep analysis answers were wrong.** The rest of the misses were abstentions. A person still has to check the cited page.
- This was version 1.1.0. Version 1.3.1, which the demo runs, was not re-evaluated on it.

Source: [notebook 13](../notebooks/13_acceptance_evaluation.ipynb), [performance §7](performance.md).

## 3. Public financial benchmarks

Version 1.0 with visual search. The agent ran twice.

| Benchmark | Quick answer | Deep analysis | Note |
|---|---:|---:|---|
| TAT-DQA, 300 questions on short report extracts | 46.7% | 57.7% and 60.0% | Finding the page is easy here. |
| FinanceBench, 108 questions on full filings | 34.3% | 52.3% and 56.2% | **Wrong** answers also rose, from 22% to 32% and 31%, because the agent abstained less. |

For FinanceBench, 138 free-text answers were judged by Claude, without knowing which system gave them; 4 stayed undecided. Source: [experiments/frozen/fin_eval_v1_labels](../experiments/frozen/fin_eval_v1_labels/README.md), [notebook 11](../notebooks/11_financial_evaluation.ipynb).

## Experiments that did not work

Extract-then-answer, a different open model, combining images with OCR text, and adaptive reading depth did not bring the required gain in development. On the held-out benchmark, adaptive depth did gain a little: +2.1 points (95% interval +0.7 to +3.6; 19 fixed, 5 broken). That is below the 5 points required in advance, and it was not adopted. The other numbers are in [methodology](methodology.md#why-one-model-call-by-default).

## Limitations

**Of the system**

- It handles one English PDF at a time, up to 50 MB and 200 pages.
- It fails most often when evidence is spread over several pages, or when neighbouring columns show different years.
- It can be wrong with a valid citation, and the checks were unreliable predictors of correctness in development. The checks and their limits are listed in [architecture](architecture.md#what-the-checks-guarantee-and-what-they-do-not).
- It declined only 120 of 198 unanswerable benchmark questions (61%). "I couldn't find this" is useful when it appears, not guaranteed to appear.
- On a laptop it uses keyword search, which is not the configuration measured in sections 2 and 3.
- The conversation layer is tested with scripted cases and live rehearsals, not benchmarked.

**Of the evidence**

- The held-out benchmark has been used and cannot serve to tune the system again.
- The hosted reader model has no dated version. The stored replies define the results; a new run could differ.
- Scores come from a local re-implementation of the benchmark's rules and are not leaderboard numbers.

The [research report](research_report.md) has the complete list, including every deviation from protocol.
