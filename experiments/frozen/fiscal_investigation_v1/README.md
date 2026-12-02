# fiscal_investigation_v1: evidence for the fiscal-period root cause (development filings only, no model call)

| File | Content |
|---|---|
| `offline_investigation_v1.json` | Per development filing: naming convention, OCR pages, opening time, pages and first sentence of the extracted fiscal definitions; false-extraction scan on 20 MMLongBench-Doc development documents and 274 TAT-DQA dev documents (0 and 0) |
| `garbled_calibration_v1.json` | Unreadable-text detector on 2,591 non-test pages: Five Below 78/80 flagged, every other page at most 0.013 |
| `retrieval_probe_v1.json`, `retrieval_probe.py` | Ranks of the income statement and the defining page for 18 fiscal-year questions on 6 filings (GPU, ColQwen2 condition cuda-torch2.14); the probe used the prototype extractor `fiscal_key_prototype.py` |
| `build_questions.py`, `build_spec.py` | How the 66 fiscal_dev_v1 questions and golds were built and verified against the page text, and how the spec was written |

Produced by notebook 14 and the scripts above on 2026-12-02. The acceptance set was not used.
