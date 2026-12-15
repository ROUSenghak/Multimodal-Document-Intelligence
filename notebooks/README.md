# Notebooks

The experiments, in the order they were done. Each notebook opens with a short table: question, data, result and what it means. If you only read three, read **09** (the main result), **13** (the two modes on unseen filings) and **06** (an idea that failed).

| | Notebook | Question | Outcome |
|---|---|---|---|
| | **From text to images** | | |
| 00 | [Document processing](00_document_processing.ipynb) | Can every page become reliable text and an image? | 120 of 195 pages needed OCR |
| 01 | [Retrieval](01_retrieval.ipynb) | How often does keyword search find the right pages? | 69% of evidence pages in the top 5 |
| 02 | [Question answering](02_question_answering.ipynb) | How are questions sent to a model as text, images or both? | Requests rebuilt, stored replies replayed |
| 03 | [Evaluation](03_evaluation.ipynb) | Text or images? Which resolution and model? | Images at 768 pixels |
| | **Finding better pages** | | |
| 04 | [Visual retrieval](04_visual_retrieval.ipynb) | Does searching page images find more evidence? | Yes: 0.53 to 0.72 |
| 05 | [Visual retrieval, answers](05_visual_retrieval_answering.ipynb) | Does that give better answers? | Yes: 25 to 38 of 102 |
| 06 | [Extract, then answer](06_extract_then_answer.ipynb) | Extract facts first, then reason over them? | No: 31, against 38 |
| 07 | [Baseline](07_baseline_consolidation.ipynb) | Which search, scorer and reader form the baseline? | Baseline B1 fixed |
| 08 | [Adaptive reading](08_adaptive_evidence.ipynb) | Read more pages when search looks uncertain? | No meaningful gain |
| 09 | [Final evaluation](09_final_evaluation.ipynb) | Does visual search win on new documents? | Yes: 42.7%, against 30.9% |
| | **From baseline to application** | | |
| 10 | [Agent](10_agentic_reader.ipynb) | Can an agent that searches again do better? | More correct, but it broke right answers: optional mode only |
| 11 | [Financial benchmarks](11_financial_evaluation.ipynb) | How do both modes do on financial questions? | The agent leads, with more wrong answers on FinanceBench |
| 12 | [Performance](12_performance_profiling.ipynb) | Can it be faster with the same answers? | 3.3 s to 1.7 s per quick answer |
| 13 | [Unseen filings](13_acceptance_evaluation.ipynb) | How do both modes do on new filings? | Quick 29/60, Deep 42/60 |
| 14 | [Fiscal years](14_fiscal_periods.ipynb) | Why does it pick the wrong year? | Partly fixed |
| 15 | [Consolidation](15_consolidation.ipynb) | Faster opening, fewer refused calculations? | First adopted, second not evaluated |
| 16 | [Rehearsal](16_consolidation_evaluation.ipynb) | Would the next version hold up? | **No result:** scripted dry run |

## Reading and running them

The saved outputs are the record of each run, so reading needs nothing installed. To run one, install `requirements.txt` and follow [reproduction](../docs/reproducibility.md). Default modes make no paid calls. Some rebuild intermediate files or run local computations. Run them in order: each one reads files written by earlier ones. Some steps need downloads, a GPU, or cached files that are not in Git.

Documents used during development, dataset by dataset, are listed in the [research report](../docs/research_report.md#3-data).
