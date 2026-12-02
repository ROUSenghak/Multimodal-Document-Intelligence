# Consolidation handoff · 2026-12-02

Started from a clean consolidation/v1.4 at 440bf38. Both Onyxia environments, the local filings and the previous runs were present. The checkpoint includes the consolidation spec and Notebook 16. Notebook 15 froze the ingestion comparison, retrieval diagnostic and calculator development cases. The earlier evaluation log ends at a missing worker directory. Its process status cannot establish completion. An ignored Phase 6 JSON already records offline integration checks, including invalid uploads, OCR, document switching and a mocked client.

**Release decision.** Use v1.3.1 (7cd1d0f). It retains the adopted filing-specific fiscal definitions and garbled-layer OCR, adding text caching and bounded OCR workers. The branch also contains v1.4.0's relaxed row quote matching. End-to-end evidence for adopting that change is outstanding.

**Protocol incident.** The original consolidation spec bundles protected financial evaluation items with public configuration. During recovery one agent's tool output displayed part of the U questions and labels. A second agent read the combined file with truncated output. No item content is reproduced here. No paid calls were made, no exposed items may be used for engineering or tuning, and this set can no longer be described as fully blind to this team. Have an independent owner adjudicate its use before any paid evaluation. The previously frozen MMLongBench-Doc final benchmark is a different dataset.

| Work | Acceptance evidence | Progress |
|---|---|---|
| Notebook 16 | Fresh-kernel dry run, complete uniquely paired events, valid worker lifecycle, zero paid calls, development-only inputs | In progress |
| Application | Selected version served, independent PDF, OCR, fallback and visual retrieval, Streamlit interactions and failure paths | In progress |
| Science | Frozen provenance, thresholds, negative results, selection and uncertainty | In progress |
| Delivery | Reproducible launcher, scenario guide, architecture, full test result and Git checkpoint | In progress |

## Interim checks

- All 17 numbered notebooks pass nbformat validation. Prior saved execution exists for 00–15. Frozen historical evaluations, including the M1-only indexing condition, were preserved. All 29 frozen-package manifests verified.
- Both environments report healthy package dependencies. The full CUDA-environment suite recorded 490 passes and two historical parity failures in 211.92 s. The development PDF OCR digest differs from the frozen Mac output; the installed CUDA build of torch is 2.14, while the E5 test requires 2.15. Neither reference was relaxed.
- Chromium exercised upload, local OCR, a real index build and retrieval across the demo scenarios. The historical model replay uses the pre-existing fiscal development record for Mattel cell 30, with its source table. No live reader or paid API was used in finalization.
