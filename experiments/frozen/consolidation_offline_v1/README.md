# consolidation_offline_v1: offline evidence for v1.3.1 (P5, P6) and the v1.4.0 candidate (C7), 2026-12-02

No model call. Analysed in notebook 15.
- `ingest_bench.py`, `ingest.jsonl`: ingestion benchmark on the 11 fiscal_dev filings. Each measurement runs in a fresh process (cold sequential, cold with 4 workers, reopen, extract_pages reference).
- `calculator_dev_cases_v1.json`, `calculator_dev_results_v1.json`: 6,174 constructed operand cases (fiscal_dev verified cells, TAT-DQA dev facts); v1.3.0 vs v1.4.0; the counts of the held-out fin_eval_v1 refusal diagnosis.
- `retrieval_diagnostic_v1.json`: ColQwen2 vs BM25 vs RRF ranks of the verified page for the 66 fiscal_dev questions (stored embeddings; recomputed top 4 equal to B1's recorded pages, 66/66).
