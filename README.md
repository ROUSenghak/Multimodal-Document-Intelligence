# VisualDoc AI

Ask a question about a single PDF and inspect the pages behind the answer. The Streamlit application supports a one-pass visual reader (B1) and a bounded agent that can look for additional evidence and check calculations. The demonstration uses **v1.3.1**. The consolidation branch also carries a v1.4.0 calculator candidate for an outstanding paired evaluation.

## Run the demonstration

The same launcher runs in two modes. GPU mode runs on the prepared Onyxia instance with `.venv-cu126` and visual retrieval. Local mode runs on an Apple-silicon Mac with `.venv`: no GPU, no model download, keyword retrieval, and the API reader for live answers. [Mac setup, with exact commands](docs/local_mac.md)

```bash
VISUALDOC_LIVE=0 scripts/run_demo.sh
```

Open the URL printed by the launcher. Choose a sample filing or upload a PDF (up to 50 MiB and 200 pages). The offline reader returns labelled placeholders. Document processing, page retrieval and the evidence viewer run locally. For an actual previously recorded model answer, walk through the Mattel example. For a live answer, the application sends selected evidence to the configured model provider and requires a separately authorized API key and spend budget. [Demonstration guide](docs/application.md) · [Recorded calculation](docs/demo_replay.md)

![Offline demo showing the uploaded filing, retrieved pages and PDF viewer](docs/demo_offline.png)

## Setup

Use the existing Python 3.12 environments on Onyxia. The GPU demo uses `.venv-cu126` with torch 2.14.0+cu126, transformers 5.23.0, PyMuPDF, the repository's English OCR data and Streamlit. Visual indexing also needs the local pinned ColQwen2 v1.0 weights. A missing or incompatible visual index falls back to keyword retrieval. The historical CPU environment and the Apple M1 research condition are documented separately. [Installation and checkpoint preparation](docs/ssp_cloud.md) · [Environment and data reproduction](docs/reproducibility.md)

To check the installation and run the test suite with the UI dependencies:

```bash
.venv-cu126/bin/python -m pip check
env -u OPENAI_API_KEY VISUALDOC_LIVE=0 HF_HUB_OFFLINE=1 PYTHONPATH=src .venv-cu126/bin/python -m pytest -q
```

## What the experiments support

| Evidence | Finding | Consequence |
|---|---|---|
| Frozen MMLongBench-Doc final comparison | Visual B1 exceeded keyword T1 by 11.9 percentage points on the paired primary comparison (S-v1). B1 answered 288/674 answerable clean items correctly. | Use visual retrieval when available. Page selection and answer errors remain material. |
| Independent financial acceptance, five filings and 60 questions | v1.1.0 B1 scored 29/60 and the agent 42/60. Median latency was 1.79 and 5.13 seconds respectively. | Offer both workflows. The agent costs more and the small filing sample limits generalization. |
| Fiscal-period development, 15 at-risk items | Filing-specific context improved agent accuracy from 6/15 to 11/15. On 51 controls it moved from 46 to 45 correct. | Supply the filing's definition when available. A verified number can still come from the wrong year. |
| Consolidation, 11 development filings | Bounded parallel OCR and persistent page text retained the reference text. The new row matcher accepted 889 additional valid constructed operands. | Ship v1.3.1 for ingestion. Keep C7 experimental pending end-to-end evidence. |

The notebooks preserve negative results, scoring rules, costs and uncertainty. Citation validity checks page membership. Inspect the cited evidence to establish whether it actually supports the answer. [Scientific report](docs/research_report.md) · [Method and architecture](docs/architecture.md) · [Performance](docs/performance.md)

## Repository and evaluation

`src/visualdoc/` contains the application. `notebooks/00` through `16` record the experiments in order. Specifications are under `experiments/specs/`, checksum-protected results under `experiments/frozen/`, and local execution artifacts under `experiments/runs/`. The consolidation spec contains protected items. Use the documented development-only dry route. Frozen historical evaluations and live API calls are unnecessary for a demo. [Evaluation procedure](docs/reproducibility.md) · [Current validation and handoff](FINALIZATION.md) · [Data and software notices](THIRD_PARTY_NOTICES.md)
