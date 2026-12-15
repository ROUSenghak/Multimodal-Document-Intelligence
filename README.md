# VisualDoc AI

Ask questions about a financial report and check every answer against the page it came from. VisualDoc reads the pages as images, so tables, charts and scanned pages keep their layout. Each answer cites its pages; a click opens the page with the supporting quote highlighted. When the pages it read do not contain the answer, it says so.

![VisualDoc with Mattel's Q4 2024 earnings release open: document list, conversation with suggested questions, and the page viewer](docs/demo_offline.png)

**Start here:** [project brief](docs/project_brief.md) (half a page) · [demo guide and script](docs/demo.md) · [demo video build](docs/demo_video.md) · [research report](docs/research_report.md)

## What it does

- **Quick answer** retrieves the four most relevant pages and has a vision-language model read their images once. This is the evaluated baseline, B1.
- **Deep analysis** is a bounded agent. It searches, reads more pages, zooms into regions and hands figures to a deterministic calculator, so the model never does the arithmetic.
- **Conversation.** Follow-up questions such as "and how did that compare with 2023?" are rewritten into a standalone question before search. Answers are worded in plain language, and a reply is withheld, in favour of the verified answer, when rule checks find a figure absent from the evidence, no page citation, or a verified figure dropped, negated, or given another sign, year or financial measure. Segment, basis and an unstated direction are not checked. *This layer is new and product-facing; it is tested, not benchmarked.*
- **Evidence first.** Citations are checked against the pages read, and quotes against the page text. The viewer highlights quotes that can be located. Optional technical details show retrieval scores, tool traces, model identity and cost for each answer.

## Run it

On an Apple-silicon Mac (8 GB is enough), with Python 3.12, from a clone outside iCloud Drive. [Full Mac setup](docs/local_mac.md)

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -c requirements/lock-2026-11-26.txt -e ".[llm,dev]" -r requirements/local.txt
VISUALDOC_LIVE=0 scripts/run_demo.sh      # offline: documents, search and viewer; no answers
```

Open <http://127.0.0.1:8501>. For answers, export an OpenAI API key and start live mode. The key is read from the environment only. The server enforces a spend ceiling (`VISUALDOC_SESSION_CEILING_USD`, default USD 1.00).

```bash
export OPENAI_API_KEY="$(security find-generic-password -a "$USER" -s visualdoc-openai -w)"
VISUALDOC_LIVE=1 scripts/run_demo.sh
```

The sample filings are fetched by one documented command. Otherwise, upload any PDF up to 50 MB and 200 pages. On a laptop, pages are found by keyword search (BM25). Visual retrieval with ColQwen2, the configuration that was evaluated, needs the GPU environment ([Onyxia setup](docs/ssp_cloud.md)) or an optional 6 GB install. The launcher always serves the selected backend, v1.3.1 (commit `7cd1d0f`), with the current interface on top.

## What the experiments support

| Evidence | Finding | Consequence |
|---|---|---|
| MMLongBench-Doc, 674 held-out questions, frozen protocol | Visual retrieval beat keyword retrieval by 11.9 points with the same reader (103 answers fixed, 23 broken). B1's accuracy was 42.7%. | Read page images found by a visual retriever. Retrieval remains the main limit. |
| Negative results in development | Extract-then-answer lost 7 points. A stronger open model, adding OCR text, and adaptive page counts did not help. | Kept the one-pass reader. |
| Five independent filings, 60 questions | B1 29/60, agent 42/60 (13 fixed, 0 broken). Median latency 1.79 s and 5.13 s. | Offer both. The agent is slower, and the question set is small and was drafted inside the project by an AI model. |
| Fiscal-period development, 15 at-risk items | Giving the reader the filing's own fiscal-year definition took the agent from 6/15 to 11/15; the 51 control questions moved from 46/51 to 45/51 for the agent. | Supply the definition when the filing has one. A cited number can still come from the wrong year. |

The notebooks keep negative results, scoring rules, costs and uncertainty. A citation check confirms page membership, not correctness: read the cited evidence. [Method and architecture](docs/architecture.md) · [Performance](docs/performance.md)

## Repository

`src/visualdoc/` holds the application: the evaluated pipeline modules, the agent and calculator, `conversation.py` (follow-ups and replies) and `streamlit_app.py` (the interface). `notebooks/00`–`16` record the experiments in order. Specifications are in `experiments/specs/`, checksum-protected results in `experiments/frozen/`, and local runs in `experiments/runs/`. Run the tests offline with `env -u OPENAI_API_KEY VISUALDOC_LIVE=0 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q`. [Reproduction](docs/reproducibility.md) · [Validation and handoff](FINALIZATION.md) · [Data and software notices](THIRD_PARTY_NOTICES.md)
