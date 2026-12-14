# fiscal_dev_v1: recorded discrepancies (written 2026-12-02, after the run; the approved spec is unchanged)

## X1. C6 threshold: the spec's prose says 5 %, the evaluated code uses 2 %

- `fiscal_dev_v1.json` → `conditions.C6` reads "a page with > 5 % rare characters is read by OCR".
- The code that was approved and run is pinned by hash in the same spec (`versions.candidate.code_sha256`,
  `src/visualdoc/documents.py` = `a43fefa5…`). It sets `GARBLED_MIN_RATIO = 0.02`. This value has been 0.02 since
  the first commit that introduced it (`6b898cf`); 0.05 never appeared in the code. `run_provenance.json` records
  the same hash. The results in `experiments/frozen/fiscal_dev_v1` are therefore results for **2 %**.
- `app_v1.3.0.json` and `docs/performance.md` §9 state 2 %. The 5 % in the spec is a drafting error in its prose.

**What 5 % would have done** (computed 2026-12-02 on the 11 development filings, non-space characters ≥ 200):

| Filing | Pages scored | > 2 % | > 5 % |
|---|---|---|---|
| Five Below (unreadable text layer) | 80 | 78 | 20 |
| The other 10 filings | 1,004 | 0 | 0 |

The garbled Five Below pages range from 0.025 to 0.212; the highest clean page is 0.0127 (Kohl's). A 5 % rule
would have left 58 of 78 unreadable pages with their garbled text, so it would not have implemented C6's purpose.

**Consequence.** None for the recorded results, which used the hash-pinned 2 % code. The narrow margin (0.0127
against 0.02, one positive filing) is reported as a limitation of C6 and is not tuned further on this set.
